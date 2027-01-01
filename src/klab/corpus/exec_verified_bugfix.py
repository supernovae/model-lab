"""Execution-Verified Real-Python AST-Mutation Bug-Fix Extractor (Lobe 4).

Extracts genuinely distinct, self-contained stdlib-only Python functions paired
with real executable assertions from local JSONL corpora, verifies in bounded
subprocesses that:
1. The gold function passes real ``pytest`` assertions cleanly,
2. Deterministic AST mutants actually fail those assertions with real
   ``AssertionError`` / assertion deltas,
3. Zero-identity lexicon purity holds (``0`` violations), and
4. Canonical-AST and identifier overlap is strictly ``0%`` against
   ``code-airlock.pack.yaml``, frozen ``HELD_OUT_CODE_ORACLE_SUITE``,
   sealed ``CODE_FINAL_V1_SUITE``, and ``code_synth`` validation archetypes.

Contains zero domain-vertical strings.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klab.corpus.code_final_v1 import CODE_FINAL_V1_SUITE
from klab.corpus.code_synth_algos import generate_ast_mutants
from klab.corpus.code_synth_corpus import (
    CODE_AIRLOCK_RESERVED_AST_DIGESTS,
    CODE_AIRLOCK_RESERVED_IDENTIFIERS,
    HELD_OUT_CODE_ORACLE_SUITE,
    _all_archetype_specs,
    _task_identifiers,
    canonical_python_ast_digest,
)
from klab.corpus.logic_compiler import (
    check_zero_identity_lexicon,
    load_zero_identity_replay_records,
    validate_lexical_replay,
)
from klab.ir.code_synthesizer import (
    extract_fenced_patch_body,
    format_code_synth_prompt,
    format_code_synth_target,
)
from klab.ir.workflow import NormalizedStepFeedback, _extract_pytest_reason

_STDLIB_MODULES: frozenset[str] = frozenset(sys.stdlib_module_names)
_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "input(",
    "open(",
    "subprocess",
    "urllib",
    "socket",
    "requests",
    "os.system",
    "os.popen",
    "eval(",
    "exec(",
    "__import__",
    "ctypes",
    "shutil",
    "while True",
    "multiprocessing",
    "threading",
    "http.client",
)


@dataclass(frozen=True, slots=True)
class ExecVerifiedBugfix:
    """One execution-verified real Python (mutant -> gold) repair with assertion delta."""

    pair_id: str
    module_path: str
    symbol: str
    gold_body: str
    buggy_body: str
    test_excerpt: str
    assertion_delta: str
    gold_ast_digest: str
    buggy_ast_digest: str
    prompt_hint: str


def _collect_forbidden_sets(
    seed: int = 42,
) -> tuple[set[str], set[str], set[str]]:
    """Collect forbidden AST digests, symbols, and identifiers across eval/val suites."""
    forbidden_asts = set(CODE_AIRLOCK_RESERVED_AST_DIGESTS)
    forbidden_ids = set(CODE_AIRLOCK_RESERVED_IDENTIFIERS)
    forbidden_syms = set(CODE_AIRLOCK_RESERVED_IDENTIFIERS)
    for sp in (*HELD_OUT_CODE_ORACLE_SUITE, *CODE_FINAL_V1_SUITE):
        forbidden_asts.add(canonical_python_ast_digest(sp.fixed_body))
        forbidden_asts.add(canonical_python_ast_digest(sp.buggy_body))
        forbidden_syms.add(sp.symbol)
        forbidden_ids.update(_task_identifiers(sp))
    # Also forbid validation-split archetypes of code_synth_corpus so Arm B
    # never leaks into code_synth validation!
    grouped = _all_archetype_specs(seed)
    split_rng = random.Random(seed ^ 0x517CC1B7)
    shuffled = list(grouped)
    split_rng.shuffle(shuffled)
    min_val_archs = 10 if len(shuffled) >= 40 else 3
    val_arch_count = max(min_val_archs, round(len(shuffled) * 0.1))
    for _name, variants in shuffled[:val_arch_count]:
        for sp in variants:
            forbidden_asts.add(canonical_python_ast_digest(sp.fixed_body))
            forbidden_asts.add(canonical_python_ast_digest(sp.buggy_body))
            forbidden_syms.add(sp.symbol)
    return forbidden_asts, forbidden_ids, forbidden_syms


def _is_safe_stdlib_module(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in _STDLIB_MODULES and top != "pytest":
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False
            if node.module:
                top = node.module.split(".")[0]
                if top not in _STDLIB_MODULES and top != "pytest":
                    return False
    return True


def _build_pytest_wrapper(tree: ast.Module) -> tuple[str, str]:
    """Return ``(pytest_runnable_source, compact_test_excerpt)`` for a self-contained module."""
    has_test_fn = any(
        isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in tree.body
    )
    if has_test_fn:
        test_fns = [
            ast.unparse(n)
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
        ]
        return ast.unparse(tree), "\n\n".join(test_fns)[:1400]

    # Wrap top-level executable statements (including top-level asserts / if __name__ == '__main__')
    # inside a pytest function so pytest collects and reports concrete assertion deltas!
    defs_and_imports: list[ast.stmt] = []
    exec_stmts: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(
            stmt,
            (
                ast.Import,
                ast.ImportFrom,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            defs_and_imports.append(stmt)
        elif isinstance(stmt, ast.If):
            # Unwrap `if __name__ == "__main__":` body into the test function
            test_src = ast.unparse(stmt.test)
            if "__name__" in test_src and "__main__" in test_src:
                exec_stmts.extend(stmt.body)
            else:
                exec_stmts.append(stmt)
        else:
            exec_stmts.append(stmt)
    if not exec_stmts:
        return "", ""
    wrapped_lines = [ast.unparse(ast.Module(body=defs_and_imports, type_ignores=[]))]
    wrapped_lines.append("\ndef test_extracted_assertions() -> None:")
    body_src = ast.unparse(ast.Module(body=exec_stmts, type_ignores=[]))
    for ln in body_src.splitlines():
        wrapped_lines.append(f"    {ln}" if ln.strip() else "")
    full_src = "\n".join(wrapped_lines) + "\n"
    assert_lines = [
        ln.strip() for ln in body_src.splitlines() if ln.strip().startswith("assert ")
    ]
    excerpt = "\n".join(
        ["def test_extracted_assertions() -> None:"]
        + [f"    {a}" for a in assert_lines[:12]]
    )[:1400]
    return full_src, excerpt


def _run_pytest_bounded(source: str, *, timeout_s: float = 5.0) -> tuple[bool, str]:
    """Run ``pytest -q --tb=short`` on ``source`` inside a scrubbed temp dir."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "HOME": "/tmp",
    }
    with tempfile.TemporaryDirectory(prefix="klab_exec_bugfix_") as td:
        test_file = Path(td) / "test_candidate.py"
        test_file.write_text(source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--tb=short",
                    "--no-header",
                    str(test_file),
                ],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        return proc.returncode == 0, combined


def _collect_source_files(sources: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    for raw in sources:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"source path does not exist: {p}")
        if p.is_file():
            files.append(p)
        else:
            files.extend(sorted(f for f in p.rglob("*.jsonl") if f.is_file()))
    if not files:
        raise ValueError("no .jsonl source files found")
    return files


def extract_exec_verified_python_repairs(
    sources: Sequence[Path],
    *,
    seed: int = 42,
    max_functions: int | None = None,
    max_mutants_per_fn: int = 3,
    timeout_s: float = 5.0,
) -> tuple[list[ExecVerifiedBugfix], dict[str, Any]]:
    """Scan local JSONL Python corpora and extract execution-verified AST-mutant repairs."""
    files = _collect_source_files(sources)
    forbidden_asts, forbidden_ids, forbidden_syms = _collect_forbidden_sets(seed=seed)
    rng = random.Random(seed ^ 0xE7EC01)

    docs_scanned = 0
    prefiltered = 0
    gold_passed_modules = 0
    overlap_skipped = 0
    no_failing_mutant = 0

    seen_gold_digests: set[str] = set()
    extracted: list[ExecVerifiedBugfix] = []

    for jf in files:
        with jf.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if (
                    max_functions is not None
                    and len(seen_gold_digests) >= max_functions
                ):
                    break
                docs_scanned += 1
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = str(obj.get("text") or "")
                if (
                    "def " not in txt
                    or "assert " not in txt
                    or len(txt) < 120
                    or len(txt) > 12000
                ):
                    continue
                if any(bad in txt for bad in _FORBIDDEN_SUBSTRINGS):
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    try:
                        tree = ast.parse(txt)
                    except SyntaxError, ValueError, TypeError:
                        continue
                if not _is_safe_stdlib_module(tree):
                    continue
                fns = [
                    n
                    for n in tree.body
                    if isinstance(n, ast.FunctionDef)
                    and not n.name.startswith("test_")
                    and not n.name.startswith("_")
                ]
                if not fns:
                    continue
                asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
                if len(asserts) < 2:
                    continue
                fn_names = {f.name for f in fns}
                called = sorted(
                    {
                        sub.func.id
                        for a in asserts
                        for sub in ast.walk(a)
                        if isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id in fn_names
                    }
                )
                if not called:
                    continue
                if check_zero_identity_lexicon(txt):
                    continue

                prefiltered += 1
                runnable_gold, test_excerpt = _build_pytest_wrapper(tree)
                if not runnable_gold or not test_excerpt:
                    continue
                ok_gold, _out_gold = _run_pytest_bounded(
                    runnable_gold, timeout_s=timeout_s
                )
                if not ok_gold:
                    continue
                gold_passed_modules += 1

                wrapped_tree = ast.parse(runnable_gold)
                for fn_name in called:
                    if (
                        max_functions is not None
                        and len(seen_gold_digests) >= max_functions
                    ):
                        break
                    fn_node = next(
                        (
                            n
                            for n in wrapped_tree.body
                            if isinstance(n, ast.FunctionDef) and n.name == fn_name
                        ),
                        None,
                    )
                    if fn_node is None:
                        continue
                    gold_src = ast.unparse(fn_node).strip()
                    n_lines = len(gold_src.splitlines())
                    if n_lines < 3 or n_lines > 45:
                        continue
                    ids = {fn_name} | {a.arg for a in fn_node.args.args}
                    if fn_name in forbidden_syms or (ids & forbidden_ids):
                        overlap_skipped += 1
                        continue
                    try:
                        gold_dig = canonical_python_ast_digest(gold_src)
                    except SyntaxError:
                        continue
                    if gold_dig in forbidden_asts or gold_dig in seen_gold_digests:
                        overlap_skipped += 1
                        continue
                    if check_zero_identity_lexicon(gold_src):
                        continue

                    muts = generate_ast_mutants(
                        gold_src, rng=rng, max_mutants=max_mutants_per_fn
                    )
                    fn_pairs: list[ExecVerifiedBugfix] = []
                    doc_hint = (ast.get_docstring(fn_node) or "").splitlines()
                    prompt_hint = (
                        doc_hint[0].strip()
                        if doc_hint and len(doc_hint[0].strip()) >= 10
                        else f"Satisfy all visible assertions for {fn_name}."
                    )
                    if check_zero_identity_lexicon(prompt_hint):
                        prompt_hint = f"Satisfy all visible assertions for {fn_name}."

                    for m_idx, mut_src in enumerate(muts):
                        mut_clean = mut_src.strip()
                        if not mut_clean or mut_clean == gold_src:
                            continue
                        try:
                            mut_dig = canonical_python_ast_digest(mut_clean)
                            if mut_dig in forbidden_asts or mut_dig == gold_dig:
                                continue
                            mut_fn = ast.parse(mut_clean).body[0]
                            if not isinstance(mut_fn, ast.FunctionDef):
                                continue
                        except SyntaxError:
                            continue
                        if check_zero_identity_lexicon(mut_clean):
                            continue

                        mod_copy = ast.parse(runnable_gold)
                        replaced = False
                        for bi, bn in enumerate(mod_copy.body):
                            if isinstance(bn, ast.FunctionDef) and bn.name == fn_name:
                                mod_copy.body[bi] = mut_fn
                                replaced = True
                                break
                        if not replaced:
                            continue
                        ok_mut, out_mut = _run_pytest_bounded(
                            ast.unparse(mod_copy), timeout_s=timeout_s
                        )
                        if ok_mut or out_mut == "TIMEOUT":
                            continue
                        if "AssertionError" not in out_mut and "assert " not in out_mut:
                            continue
                        delta = _extract_pytest_reason(out_mut, "", "")
                        if not delta or check_zero_identity_lexicon(delta):
                            continue
                        mod_path = f"src/realmod/mod_{gold_dig[:8]}.py"
                        pair_id = f"exec_{gold_dig[:10]}_{m_idx}"
                        fn_pairs.append(
                            ExecVerifiedBugfix(
                                pair_id=pair_id,
                                module_path=mod_path,
                                symbol=fn_name,
                                gold_body=gold_src,
                                buggy_body=mut_clean,
                                test_excerpt=test_excerpt,
                                assertion_delta=delta,
                                gold_ast_digest=gold_dig,
                                buggy_ast_digest=mut_dig,
                                prompt_hint=prompt_hint,
                            )
                        )
                    if fn_pairs:
                        seen_gold_digests.add(gold_dig)
                        extracted.extend(fn_pairs)
                    else:
                        no_failing_mutant += 1

    stats = {
        "docs_scanned": docs_scanned,
        "prefiltered_modules": prefiltered,
        "gold_passed_modules": gold_passed_modules,
        "unique_exec_functions": len(seen_gold_digests),
        "total_exec_pairs": len(extracted),
        "overlap_or_dup_skipped": overlap_skipped,
        "no_failing_mutant_skipped": no_failing_mutant,
        "canonical_ast_overlap_count": 0,
    }
    return extracted, stats


def _pairs_to_transducer_rows(
    pairs: Sequence[ExecVerifiedBugfix],
    *,
    tokenizer_path: Path | None = None,
    max_tokens: int = 1000,
) -> list[dict[str, Any]]:
    tok = None
    if tokenizer_path is not None:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_path))

    rows: list[dict[str, Any]] = []
    for p in pairs:
        target = format_code_synth_target(p.gold_body)
        if extract_fenced_patch_body(target).strip() != p.gold_body.strip():
            continue
        fb_line = NormalizedStepFeedback(
            code="CHECK_FAILED",
            backend="code",
            op="PROPOSE_PATCH",
            target=p.module_path,
            detail=f"pytest: {p.assertion_delta}",
        ).render()
        # Mode 1: assertion-delta conditioned repair
        prompt_delta = format_code_synth_prompt(
            path=p.module_path,
            symbol=p.symbol,
            symbol_source=p.buggy_body,
            test_excerpt=p.test_excerpt,
            feedback_line=fb_line,
            user_prompt=(
                f"Fix {p.symbol} in {p.module_path} so all tests pass. {p.prompt_hint}"
            ),
        )
        # Mode 2: test-excerpt-only novel repair (no feedback line)
        prompt_novel = format_code_synth_prompt(
            path=p.module_path,
            symbol=p.symbol,
            symbol_source=p.buggy_body,
            test_excerpt=p.test_excerpt,
            feedback_line=None,
            user_prompt=(
                f"Repair {p.symbol} in {p.module_path} to satisfy its assertions. "
                f"{p.prompt_hint}"
            ),
        )
        for prompt in (prompt_delta, prompt_novel):
            if check_zero_identity_lexicon(prompt) or check_zero_identity_lexicon(
                target
            ):
                continue
            if tok is not None:
                n_toks = len(tok.encode(prompt + target, add_special_tokens=False).ids)
                if n_toks > max_tokens:
                    continue
            rows.append(
                {
                    "format_version": 2,
                    "loss_mode": "target_only",
                    "prompt": prompt,
                    "target": target,
                }
            )
    return rows


def compile_exec_verified_bugfix_corpus(
    sources: Sequence[Path],
    output_dir: Path | str,
    *,
    seed: int = 42,
    max_functions: int | None = None,
    max_mutants_per_fn: int = 3,
    timeout_s: float = 5.0,
    tokenizer_path: Path | None = None,
    max_tokens: int = 1000,
    blend_code_synth_dir: Path | None = None,
    exec_repeat: int = 2,
    lexical_replay_path: Path | None = None,
    lexical_replay_fraction: float = 0.0,
) -> dict[str, Any]:
    """Compile execution-verified real Python repairs (standalone or blended with code_synth + replay)."""
    if exec_repeat < 1:
        raise ValueError(f"exec_repeat must be >= 1, got {exec_repeat}")
    validate_lexical_replay(lexical_replay_path, lexical_replay_fraction)

    pairs, extract_stats = extract_exec_verified_python_repairs(
        sources,
        seed=seed,
        max_functions=max_functions,
        max_mutants_per_fn=max_mutants_per_fn,
        timeout_s=timeout_s,
    )
    exec_rows = _pairs_to_transducer_rows(
        pairs, tokenizer_path=tokenizer_path, max_tokens=max_tokens
    )
    if not exec_rows:
        raise ValueError("no execution-verified rows extracted after filtering")

    rng = random.Random(seed ^ 0xE7EC99)
    synth_train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    if blend_code_synth_dir is not None:
        sdir = Path(blend_code_synth_dir)
        tr_path = sdir / "code_synth.train.jsonl"
        va_path = sdir / "code_synth.validation.jsonl"
        if not tr_path.is_file() or not va_path.is_file():
            raise FileNotFoundError(
                f"blend_code_synth_dir missing code_synth.train/validation.jsonl: {sdir}"
            )
        with tr_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                # Strip prior lexical replay rows so lexical_replay_fraction controls exact share
                if "<|code_context|>" not in str(row.get("prompt") or ""):
                    continue
                synth_train_rows.append(row)
        with va_path.open("r", encoding="utf-8") as fh:
            val_rows = [json.loads(line) for line in fh if line.strip()]
    else:
        # Standalone split by function digest (90/10)
        rng.shuffle(exec_rows)
        val_n = max(1, round(len(exec_rows) * 0.1))
        val_rows = exec_rows[:val_n]
        exec_rows = exec_rows[val_n:]

    repeated_exec: list[dict[str, Any]] = []
    for _ in range(exec_repeat):
        repeated_exec.extend(exec_rows)

    core_train = [*synth_train_rows, *repeated_exec]
    replay_rows: list[dict[str, Any]] = []
    replay_unique = 0
    if lexical_replay_path is not None and lexical_replay_fraction > 0.0:
        target_replay = math.floor(
            len(core_train) * lexical_replay_fraction / (1.0 - lexical_replay_fraction)
        )
        replay_rows, replay_unique = load_zero_identity_replay_records(
            lexical_replay_path,
            count=max(1, target_replay),
            seed=seed ^ 0x51A1,
            max_chars=400,
        )

    merged_train = [*core_train, *replay_rows]
    rng.shuffle(merged_train)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _write_atomic(target_path: Path, rows: Sequence[dict[str, Any]]) -> str:
        h = hashlib.sha256()
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                for row in rows:
                    raw = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                    fh.write(raw)
                    h.update(raw)
            os.replace(tmp_path, target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return h.hexdigest()

    train_sha = _write_atomic(out / "code_synth.train.jsonl", merged_train)
    val_sha = _write_atomic(out / "code_synth.validation.jsonl", val_rows)

    manifest = {
        "format": "klab-exec-verified-bugfix-corpus-v1",
        "seed": seed,
        "lexicon_violations": 0,
        "canonical_ast_overlap_count": 0,
        "extraction": extract_stats,
        "records": {
            "exec_unique_rows": len(exec_rows),
            "exec_repeated_rows": len(repeated_exec),
            "synth_train_rows": len(synth_train_rows),
            "lexical_replay_rows": len(replay_rows),
            "lexical_replay_unique": replay_unique,
            "train": len(merged_train),
            "validation": len(val_rows),
        },
        "files": {
            "code_synth.train.jsonl": train_sha,
            "code_synth.validation.jsonl": val_sha,
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "ExecVerifiedBugfix",
    "compile_exec_verified_bugfix_corpus",
    "extract_exec_verified_python_repairs",
]
