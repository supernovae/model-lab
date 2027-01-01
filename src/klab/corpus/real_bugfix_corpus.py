"""Deterministic Real-World Python Bug-Fix Corpus Extractor & Blender (Lobe 4).

Extracts single-function real-world Python bug-fix pairs from commit-diff JSONL
sources (each row containing ``old_contents``, ``new_contents``, ``subject``,
and optional ``message`` / ``old_file`` / ``new_file``) into verified, strictly
zero-identity ``zero_transducer_v1`` training and validation splits for Lobe 4.

Every retained pair enforces:
1. Valid ``ast.parse`` on both pre-fix and post-fix Python modules.
2. Exactly one top-level function changed with a genuine logic/AST change
   (docstring-stripped body AST differs — rejecting comment-only, formatting-only,
   whitespace-only, and docstring-only commits).
3. Zero-identity lexicon purity (``0`` violations on prompt, buggy source, and target).
4. Bounded sequence length (optional tokenizer-verified ``max_tokens`` ceiling
   for ``seq_len: 1024``) and exact ``<|patch|>...<|/patch|>`` fence round-trip.
5. Strict canonical-AST and identifier refusal (``0%`` overlap) against all 10
   frozen ``HELD_OUT_CODE_ORACLE_SUITE`` tasks, all ``CODE_AIRLOCK_RESERVED_AST_DIGESTS``,
   and across train vs. validation splits.

Contains zero domain-vertical strings.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import random
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klab.corpus.code_final_v1 import CODE_FINAL_V1_SUITE
from klab.corpus.code_synth_corpus import (
    CODE_AIRLOCK_RESERVED_AST_DIGESTS,
    CODE_AIRLOCK_RESERVED_IDENTIFIERS,
    HELD_OUT_CODE_ORACLE_SUITE,
    canonical_python_ast_digest,
)
from klab.corpus.logic_compiler import (
    check_zero_identity_lexicon,
    load_zero_identity_replay_records,
    validate_lexical_replay,
)
from klab.ir.code_airlock import (
    apply_hunk_blocks_to_span,
    extract_fenced_patch_or_hunk,
    strip_numbered_symbol_source,
)
from klab.ir.code_synthesizer import (
    extract_fenced_patch_body,
    format_code_synth_prompt,
    format_code_synth_target,
)

_SKIP_SUBJECT_PREFIXES: tuple[str, ...] = (
    "revert ",
    "revert:",
    "merge ",
    "wip",
    "bump version",
    "release ",
)
_SKIP_FILENAMES: frozenset[str] = frozenset({"setup.py", "conftest.py", "__init__.py"})


@dataclass(frozen=True)
class RealBugfixPair:
    """One verified, leakage-free real-world single-function Python bug-fix pair."""

    pair_id: str
    module_path: str
    symbol: str
    subject: str
    buggy_body: str
    fixed_body: str
    buggy_ast_digest: str
    fixed_ast_digest: str


def _extract_top_level_functions_and_rest(
    source: str,
) -> tuple[dict[str, tuple[str, str]], ast.Module | None]:
    """Parse ``source`` and return ``({name: (segment, body_dump)}, parsed_module)``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(source)
        except SyntaxError, ValueError, TypeError:
            return {}, None
    lines = source.splitlines()
    out: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.lineno is None or node.end_lineno is None:
            continue
        seg = "\n".join(lines[node.lineno - 1 : node.end_lineno]).rstrip()
        if not seg:
            continue
        body_nodes = list(node.body)
        if (
            body_nodes
            and isinstance(body_nodes[0], ast.Expr)
            and isinstance(body_nodes[0].value, ast.Constant)
            and isinstance(body_nodes[0].value.value, str)
        ):
            body_nodes = body_nodes[1:]
        if not body_nodes:
            continue
        # Normalize docstring out so formatting/comment/docstring-only commits
        # have identical dumps and are filtered out.
        dump = ast.dump(
            ast.Module(body=body_nodes, type_ignores=[]),
            include_attributes=False,
        )
        out[node.name] = (seg, dump)
    return out, tree


def _module_ast_without_function(tree: ast.Module, func_name: str) -> str:
    """Return canonical AST dump of ``tree`` excluding the named top-level function."""
    rest = [
        n
        for n in tree.body
        if not (
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name == func_name
        )
    ]
    return ast.dump(ast.Module(body=rest, type_ignores=[]), include_attributes=False)


def _normalize_module_path(raw_path: str) -> str:
    clean = raw_path.strip().replace("\\", "/").lstrip("/")
    if not clean.endswith(".py"):
        return "src/module.py"
    parts = [p for p in clean.split("/") if p and p not in (".", "..")]
    if not parts:
        return "src/module.py"
    return "/".join(parts)


def _format_bugfix_record(pair: RealBugfixPair) -> dict[str, Any]:
    """Render a verified pair into exact Lobe 4 ``zero_transducer_v1`` format."""
    prompt = format_code_synth_prompt(
        path=pair.module_path,
        symbol=pair.symbol,
        symbol_source=pair.buggy_body,
        test_excerpt=f"# specification\n# {pair.subject}",
        feedback_line=None,
        failed_attempt=None,
        user_prompt=f"Fix {pair.symbol} in {pair.module_path}: {pair.subject}",
        number_symbol_lines=False,
    )
    target_core = format_code_synth_target(pair.fixed_body)
    if extract_fenced_patch_body(target_core) != pair.fixed_body.replace("\r\n", "\n"):
        raise ValueError(f"fence round-trip mismatch on {pair.pair_id}")
    return {
        "format_version": 2,
        "loss_mode": "target_only",
        "prompt": prompt,
        "target": f"{target_core}<|end|>\n",
    }


def _global_forbidden_digests_and_symbols() -> tuple[set[str], set[str], set[str]]:
    protected = (*HELD_OUT_CODE_ORACLE_SUITE, *CODE_FINAL_V1_SUITE)
    held_digests = {canonical_python_ast_digest(h.fixed_body) for h in protected} | {
        canonical_python_ast_digest(h.buggy_body) for h in protected
    }
    forbidden_digests = held_digests | set(CODE_AIRLOCK_RESERVED_AST_DIGESTS)
    forbidden_syms = {h.symbol for h in protected} | set(
        CODE_AIRLOCK_RESERVED_IDENTIFIERS
    )
    forbidden_paths = {h.module_path for h in protected}
    return forbidden_digests, forbidden_syms, forbidden_paths


def extract_real_python_bugfix_pairs(
    sources: Sequence[Path],
    *,
    tokenizer_path: Path | None = None,
    max_tokens: int | None = None,
    min_chars: int = 40,
    max_chars: int = 1200,
    max_pairs: int | None = None,
    exclude_ast_digests: set[str] | None = None,
) -> tuple[list[RealBugfixPair], dict[str, int]]:
    """Extract verified single-function Python bug-fix pairs from commit-diff JSONLs."""
    if not sources:
        raise ValueError("at least one source JSONL path is required")
    if max_tokens is not None and tokenizer_path is None:
        raise ValueError(
            "max_tokens requires tokenizer_path so token limits are never silently ignored"
        )
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if max_pairs is not None and max_pairs <= 0:
        raise ValueError(f"max_pairs must be positive, got {max_pairs}")
    resolved_sources: list[Path] = []
    for src in sources:
        p = Path(src)
        if not p.exists():
            raise FileNotFoundError(f"real-bugfix source not found: {p}")
        if p.is_dir():
            found = sorted(x for x in p.rglob("*.jsonl") if x.is_file())
            if not found:
                raise ValueError(f"no .jsonl files found under {p}")
            resolved_sources.extend(found)
        else:
            resolved_sources.append(p)

    tokenizer = None
    effective_max_tokens = max_tokens if max_tokens is not None else 1000
    if tokenizer_path is not None:
        from tokenizers import Tokenizer

        tp = Path(tokenizer_path)
        if not tp.is_file():
            raise FileNotFoundError(f"tokenizer file not found: {tp}")
        tokenizer = Tokenizer.from_file(str(tp))

    forbidden_digests, forbidden_syms, forbidden_paths = (
        _global_forbidden_digests_and_symbols()
    )
    if exclude_ast_digests:
        forbidden_digests = forbidden_digests | set(exclude_ast_digests)

    stats: dict[str, int] = {
        "rows_scanned": 0,
        "skipped_metadata_or_subject": 0,
        "skipped_parse_error": 0,
        "skipped_not_single_function": 0,
        "skipped_non_logic_edit": 0,
        "skipped_size_bounds": 0,
        "skipped_zero_identity": 0,
        "skipped_forbidden_overlap": 0,
        "skipped_token_budget": 0,
        "skipped_duplicate_pair": 0,
        "retained_pairs": 0,
    }
    pairs: list[RealBugfixPair] = []
    seen_ast_pairs: set[tuple[str, str]] = set()

    for src_path in resolved_sources:
        with src_path.open("r", encoding="utf-8") as fin:
            for raw_line in fin:
                if max_pairs is not None and len(pairs) >= max_pairs:
                    break
                if not raw_line.strip():
                    continue
                stats["rows_scanned"] += 1
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError:
                    stats["skipped_metadata_or_subject"] += 1
                    continue
                if not isinstance(row, dict):
                    stats["skipped_metadata_or_subject"] += 1
                    continue

                old_c = row.get("old_contents")
                new_c = row.get("new_contents")
                raw_subj = row.get("subject")
                if (
                    not isinstance(old_c, str)
                    or not isinstance(new_c, str)
                    or not isinstance(raw_subj, str)
                ):
                    stats["skipped_metadata_or_subject"] += 1
                    continue
                subj = " ".join(raw_subj.strip().split())
                if (
                    len(subj) < 12
                    or len(subj) > 220
                    or subj.lower().startswith(_SKIP_SUBJECT_PREFIXES)
                ):
                    stats["skipped_metadata_or_subject"] += 1
                    continue

                raw_file = row.get("new_file") or row.get("old_file") or "src/module.py"
                fpath = _normalize_module_path(str(raw_file))
                if Path(fpath).name in _SKIP_FILENAMES or fpath in forbidden_paths:
                    stats["skipped_metadata_or_subject"] += 1
                    continue

                old_funcs, old_tree = _extract_top_level_functions_and_rest(old_c)
                new_funcs, new_tree = _extract_top_level_functions_and_rest(new_c)
                if (
                    not old_funcs
                    or not new_funcs
                    or old_tree is None
                    or new_tree is None
                ):
                    stats["skipped_parse_error"] += 1
                    continue

                changed_names = [
                    name
                    for name in sorted(set(old_funcs) & set(new_funcs))
                    if old_funcs[name][0] != new_funcs[name][0]
                ]
                # Require strictly one changed top-level function AND zero edits outside
                # that function (no changed classes, methods, imports, or module globals).
                if (
                    len(changed_names) != 1
                    or set(old_funcs) != set(new_funcs)
                    or _module_ast_without_function(old_tree, changed_names[0])
                    != _module_ast_without_function(new_tree, changed_names[0])
                ):
                    stats["skipped_not_single_function"] += 1
                    continue

                fname = changed_names[0]
                old_seg, old_dump = old_funcs[fname]
                new_seg, new_dump = new_funcs[fname]
                if old_dump == new_dump:
                    stats["skipped_non_logic_edit"] += 1
                    continue

                if (
                    len(old_seg) < min_chars
                    or len(old_seg) > max_chars
                    or len(new_seg) < min_chars
                    or len(new_seg) > max_chars
                ):
                    stats["skipped_size_bounds"] += 1
                    continue

                if (
                    check_zero_identity_lexicon(subj)
                    or check_zero_identity_lexicon(old_seg)
                    or check_zero_identity_lexicon(new_seg)
                ):
                    stats["skipped_zero_identity"] += 1
                    continue

                if fname in forbidden_syms:
                    stats["skipped_forbidden_overlap"] += 1
                    continue

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    try:
                        d_old = canonical_python_ast_digest(old_seg)
                        d_new = canonical_python_ast_digest(new_seg)
                    except SyntaxError, ValueError, TypeError:
                        stats["skipped_parse_error"] += 1
                        continue
                if d_old in forbidden_digests or d_new in forbidden_digests:
                    stats["skipped_forbidden_overlap"] += 1
                    continue

                # Deduplicate vendored/forked copies by canonical AST transition
                ast_pair_key = (d_old, d_new)
                if ast_pair_key in seen_ast_pairs:
                    stats["skipped_duplicate_pair"] += 1
                    continue

                pair_id = hashlib.sha256(
                    f"{d_old}\x00{d_new}\x00{fname}".encode()
                ).hexdigest()[:16]
                cand = RealBugfixPair(
                    pair_id=pair_id,
                    module_path=fpath,
                    symbol=fname,
                    subject=subj,
                    buggy_body=old_seg,
                    fixed_body=new_seg,
                    buggy_ast_digest=d_old,
                    fixed_ast_digest=d_new,
                )
                rec = _format_bugfix_record(cand)
                if tokenizer is not None:
                    n_tok = len(tokenizer.encode(rec["prompt"] + rec["target"]).ids)
                    if n_tok > effective_max_tokens:
                        stats["skipped_token_budget"] += 1
                        continue

                seen_ast_pairs.add(ast_pair_key)
                pairs.append(cand)
        if max_pairs is not None and len(pairs) >= max_pairs:
            break

    stats["retained_pairs"] = len(pairs)
    return pairs, stats


def _atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> str:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    h = hashlib.sha256()
    with tmp.open("wb") as fout:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
            fout.write(line)
            h.update(line)
    os.replace(tmp, path)
    return h.hexdigest()


def _parse_python_body_digests(source: str, *, allow_module_defs: bool) -> set[str]:
    """Return canonical AST digests for ``source`` (either top-level defs or full body)."""
    digests: set[str] = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    if allow_module_defs:
        found_def = False
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                found_def = True
                digests.add(canonical_python_ast_digest(ast.unparse(node)))
        if found_def:
            return digests
    digests.add(canonical_python_ast_digest(source))
    return digests


def _extract_row_ast_digests(row: dict[str, Any]) -> set[str]:
    """Extract canonical-AST digests of every Python body in a Lobe 4 row.

    Handles both legacy unnumbered ``<|patch|>`` rows and Rung 34/35 numbered
    ``L1| `` / ``helpers:`` / ``<|hunk|>`` rows, failing loudly if a
    ``<|code_context|>`` row cannot be parsed or yields zero AST digests.
    """
    digests: set[str] = set()
    prompt = row.get("prompt")
    target_text = row.get("target")
    is_code_row = isinstance(prompt, str) and "<|code_context|>" in prompt

    unnumbered_source = ""
    if isinstance(prompt, str):
        if "\nhelpers:\n" in prompt:
            after_helpers = prompt.split("\nhelpers:\n", 1)[1]
            helpers_body = after_helpers.split("\nsource:\n", 1)[0].strip()
            if helpers_body:
                try:
                    digests.update(
                        _parse_python_body_digests(helpers_body, allow_module_defs=True)
                    )
                except SyntaxError, ValueError, TypeError:
                    if is_code_row:
                        raise ValueError(
                            "failed to parse helpers block in <|code_context|> row"
                        ) from None
        if "\nsource:\n" in prompt:
            after_src = prompt.split("\nsource:\n", 1)[1]
            for marker in (
                "\ntests:\n",
                "\nfailed_attempt:\n",
                "\nfeedback ",
                "\n<|ingress|>",
            ):
                after_src = after_src.split(marker, 1)[0]
            src_raw = after_src.strip()
            if src_raw and src_raw != "# new symbol":
                unnumbered_source = strip_numbered_symbol_source(src_raw).strip()
                try:
                    digests.update(
                        _parse_python_body_digests(
                            unnumbered_source, allow_module_defs=True
                        )
                    )
                except SyntaxError, ValueError, TypeError:
                    if is_code_row:
                        raise ValueError(
                            "failed to parse source block in <|code_context|> row"
                        ) from None
        if "\nfailed_attempt:\n" in prompt:
            after_fa = prompt.split("\nfailed_attempt:\n", 1)[1]
            fa_body = strip_numbered_symbol_source(
                after_fa.split("\nfeedback ", 1)[0].strip()
            ).strip()
            if fa_body:
                try:
                    digests.update(
                        _parse_python_body_digests(fa_body, allow_module_defs=True)
                    )
                except SyntaxError, ValueError, TypeError:
                    # Failed attempts may intentionally contain a syntax error.
                    pass

    if isinstance(target_text, str) and (
        "<|patch|>" in target_text or "<|hunk|>" in target_text
    ):
        kind, payload = extract_fenced_patch_or_hunk(target_text)
        if kind == "patch":
            target_body = payload
        else:
            if not unnumbered_source:
                raise ValueError(
                    "cannot reconstruct <|hunk|> target AST without non-empty source block"
                )
            target_body = apply_hunk_blocks_to_span(unnumbered_source, payload)
        try:
            digests.update(
                _parse_python_body_digests(target_body, allow_module_defs=True)
            )
        except SyntaxError, ValueError, TypeError:
            if is_code_row:
                raise ValueError(
                    f"failed to parse reconstructed {kind} target in <|code_context|> row"
                ) from None

    if is_code_row and not digests:
        raise ValueError(
            "extracted zero AST digests from <|code_context|> row; format drift suspected"
        )
    return digests


def compile_real_bugfix_corpus(
    sources: Sequence[Path],
    output_dir: Path,
    *,
    seed: int = 42,
    validation_fraction: float = 0.1,
    tokenizer_path: Path | None = None,
    max_tokens: int | None = None,
    min_chars: int = 40,
    max_chars: int = 1200,
    max_pairs: int | None = None,
    blend_code_synth_dir: Path | None = None,
    real_fraction: float = 0.5,
    lexical_replay_path: Path | None = None,
    lexical_replay_fraction: float = 0.0,
    lexical_replay_max_chars: int = 400,
) -> dict[str, Any]:
    """Compile verified real-world Python bug-fix pairs (standalone or blended with code_synth)."""
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be in [0.05, 0.5]")
    if not math.isfinite(real_fraction) or not 0.05 <= real_fraction <= 0.95:
        raise ValueError("real_fraction must be finite and in [0.05, 0.95]")
    validate_lexical_replay(lexical_replay_path, lexical_replay_fraction)

    synth_train_rows: list[dict[str, Any]] = []
    synth_val_rows: list[dict[str, Any]] = []
    synth_train_digests: set[str] = set()
    synth_val_digests: set[str] = set()
    if blend_code_synth_dir is not None:
        sdir = Path(blend_code_synth_dir)
        st_path = sdir / "code_synth.train.jsonl"
        sv_path = sdir / "code_synth.validation.jsonl"
        if not st_path.is_file() or not sv_path.is_file():
            raise FileNotFoundError(
                f"blend_code_synth_dir must contain code_synth.train.jsonl and "
                f"code_synth.validation.jsonl: {sdir}"
            )
        synth_train_rows = [
            json.loads(ln)
            for ln in st_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        synth_val_rows = [
            json.loads(ln)
            for ln in sv_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        for row in synth_train_rows:
            synth_train_digests.update(_extract_row_ast_digests(row))
        for row in synth_val_rows:
            synth_val_digests.update(_extract_row_ast_digests(row))

    # Exclude validation digests of any blended synthetic corpus from real pairs so
    # real train rows can never leak into synthetic validation (and vice versa).
    pairs, extract_stats = extract_real_python_bugfix_pairs(
        sources,
        tokenizer_path=tokenizer_path,
        max_tokens=max_tokens,
        min_chars=min_chars,
        max_chars=max_chars,
        max_pairs=max_pairs,
        exclude_ast_digests=synth_val_digests,
    )
    if len(pairs) < 10:
        raise ValueError(
            f"too few verified real-world bug-fix pairs extracted ({len(pairs)} < 10)"
        )

    # Partition strictly by canonical target AST digest so train and validation share
    # 0% canonical-AST overlap across BOTH buggy and fixed bodies!
    groups: dict[str, list[RealBugfixPair]] = {}
    for pair in pairs:
        groups.setdefault(pair.fixed_ast_digest, []).append(pair)
    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    val_group_count = max(1, round(len(group_keys) * validation_fraction))
    val_keys = set(group_keys[:val_group_count])

    raw_val_pairs = [p for k in group_keys if k in val_keys for p in groups[k]]
    raw_train_pairs = [p for k in group_keys if k not in val_keys for p in groups[k]]

    # Drop any train pair whose buggy_ast_digest hits val (and any val pair colliding
    # with train or blended synth train) so cross-split emitted AST overlap is strictly 0.
    val_sigs = {p.fixed_ast_digest for p in raw_val_pairs} | {
        p.buggy_ast_digest for p in raw_val_pairs
    }
    train_pairs = [
        p
        for p in raw_train_pairs
        if p.fixed_ast_digest not in val_sigs
        and p.buggy_ast_digest not in val_sigs
        and p.fixed_ast_digest not in synth_val_digests
        and p.buggy_ast_digest not in synth_val_digests
    ]
    train_sigs = (
        {p.fixed_ast_digest for p in train_pairs}
        | {p.buggy_ast_digest for p in train_pairs}
        | synth_train_digests
    )
    val_pairs = [
        p
        for p in raw_val_pairs
        if p.fixed_ast_digest not in train_sigs and p.buggy_ast_digest not in train_sigs
    ]

    real_train_rows = [_format_bugfix_record(p) for p in train_pairs]
    real_val_rows = [_format_bugfix_record(p) for p in val_pairs]

    max_real_repeat_count = 1
    if blend_code_synth_dir is not None:
        # Strip any pre-existing lexical replay rows from the synthetic corpus so the
        # blended output controls its exact replay share via --lexical-replay-path /
        # --lexical-replay-fraction without double-counting replay.
        synth_only_train = [
            r
            for r in synth_train_rows
            if "<|code_context|>" in str(r.get("prompt", ""))
        ]
        target_real_train = max(
            1,
            round(len(synth_only_train) * real_fraction / (1.0 - real_fraction)),
        )
        shuffled_real = list(real_train_rows)
        rng.shuffle(shuffled_real)
        if target_real_train <= len(shuffled_real):
            sampled_real_train = shuffled_real[:target_real_train]
            max_real_repeat_count = 1
        else:
            sampled_real_train = [
                shuffled_real[i % len(shuffled_real)] for i in range(target_real_train)
            ]
            max_real_repeat_count = math.ceil(target_real_train / len(shuffled_real))
        measured_real_fraction = len(sampled_real_train) / (
            len(synth_only_train) + len(sampled_real_train)
        )
        final_train_rows = list(synth_only_train) + sampled_real_train
        final_val_rows = list(synth_val_rows) + list(real_val_rows)
        rng.shuffle(final_train_rows)
        rng.shuffle(final_val_rows)
    else:
        measured_real_fraction = 1.0
        final_train_rows = list(real_train_rows)
        final_val_rows = list(real_val_rows)
        rng.shuffle(final_train_rows)
        rng.shuffle(final_val_rows)

    # Full post-emission canonical-AST overlap audit across ALL emitted train & val bodies
    forbidden_digests, _, _ = _global_forbidden_digests_and_symbols()
    emitted_train_digests: set[str] = set()
    emitted_val_digests: set[str] = set()
    for row in final_train_rows:
        emitted_train_digests.update(_extract_row_ast_digests(row))
    for row in final_val_rows:
        emitted_val_digests.update(_extract_row_ast_digests(row))

    overlap = (
        (emitted_train_digests & emitted_val_digests)
        | (emitted_train_digests & forbidden_digests)
        | (emitted_val_digests & forbidden_digests)
    )
    if overlap:
        raise ValueError(
            f"canonical-AST leakage detected across emitted real-bugfix splits ({len(overlap)} shared digests)"
        )

    replay_records = 0
    replay_unique = 0
    if lexical_replay_fraction > 0.0 and lexical_replay_path is not None:
        replay_count = max(
            1,
            round(
                len(final_train_rows)
                * lexical_replay_fraction
                / (1.0 - lexical_replay_fraction)
            ),
        )
        replay_rows, replay_unique = load_zero_identity_replay_records(
            Path(lexical_replay_path),
            replay_count,
            seed=seed ^ 0x7777,
            max_chars=lexical_replay_max_chars,
        )
        replay_records = len(replay_rows)
        final_train_rows.extend(replay_rows)
        rng.shuffle(final_train_rows)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "code_synth.train.jsonl"
    val_path = out_dir / "code_synth.validation.jsonl"
    train_sha = _atomic_write_jsonl(train_path, final_train_rows)
    val_sha = _atomic_write_jsonl(val_path, final_val_rows)

    manifest: dict[str, Any] = {
        "format": "zero_transducer_v1",
        "kind": (
            "blended_code_synth_and_real_bugfix"
            if blend_code_synth_dir is not None
            else "real_python_bugfix"
        ),
        "seed": seed,
        "extraction_stats": extract_stats,
        "unique_real_train_pairs": len(train_pairs),
        "unique_real_validation_pairs": len(val_pairs),
        "unique_real_target_ast_digests": len(
            {p.fixed_ast_digest for p in (*train_pairs, *val_pairs)}
        ),
        "canonical_ast_overlap_count": len(overlap),
        "lexicon_violations": 0,
        "requested_real_fraction": (
            real_fraction if blend_code_synth_dir is not None else 1.0
        ),
        "real_fraction": round(measured_real_fraction, 6),
        "max_real_repeat_count": max_real_repeat_count,
        "lexical_replay_records": replay_records,
        "lexical_replay_unique_chunks": replay_unique,
        "records": {
            "train": len(final_train_rows),
            "validation": len(final_val_rows),
        },
        "files": {
            "code_synth.train.jsonl": train_sha,
            "code_synth.validation.jsonl": val_sha,
        },
    }
    manifest_tmp = out_dir / f"manifest.json.tmp.{os.getpid()}"
    manifest_tmp.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(manifest_tmp, out_dir / "manifest.json")
    return manifest


__all__ = [
    "RealBugfixPair",
    "compile_real_bugfix_corpus",
    "extract_real_python_bugfix_pairs",
]
