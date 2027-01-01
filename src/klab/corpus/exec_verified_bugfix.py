"""Execution-Verified Real-Python AST-Mutation Bug-Fix Extractor (Lobe 4).

Extracts genuinely distinct, self-contained stdlib-only Python functions paired
with real executable assertions (``test_*`` functions, ``unittest.TestCase``
methods, inline ``assert`` blocks, or docstring ``doctest`` examples) from local
JSONL corpora, verifies in bounded subprocesses that:
1. The gold function passes real ``pytest`` assertions cleanly,
2. Deterministic AST mutants actually fail those assertions with real
   ``AssertionError`` / assertion deltas,
3. Zero-identity lexicon purity holds (``0`` violations), and
4. Canonical-AST and identifier overlap is strictly ``0%`` against
   ``code-airlock.pack.yaml``, frozen ``HELD_OUT_CODE_ORACLE_SUITE``,
   ``CODE_FINAL_V1_SUITE``, and ``code_synth`` validation archetypes.

Supports emitting targeted ``<|hunk|>...<|/hunk|>`` edits alongside whole-body
``<|patch|>...<|/patch|>`` targets (verified round-trip through
``apply_hunk_blocks_to_span``) and optional parallel CPU verification.

Contains zero domain-vertical strings.
"""

from __future__ import annotations

import ast
import doctest
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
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
from klab.ir.ast import ExecutionError
from klab.ir.code_airlock import (
    apply_hunk_blocks_to_span,
    build_line_range_hunk_payload,
    build_localized_line_range_hunk_payload,
    build_minimal_hunk_payload,
    classify_python_defect_class,
    extract_fenced_patch_body,
    extract_fenced_patch_or_hunk,
    parse_hunk_operations,
)
from klab.ir.code_synthesizer import (
    format_code_synth_hunk_target,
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
    "pathlib",
    "tempfile",
    "sqlite3",
    "pickle",
    "asyncio.run",
)
_DOCTEST_PARSER = doctest.DocTestParser()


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
    check_kind: str = "assert"
    hunk_count: int = 1


def save_exec_verified_pairs_jsonl(
    path: Path | str, pairs: Sequence[ExecVerifiedBugfix]
) -> str:
    """Atomically serialize verified ``ExecVerifiedBugfix`` records to JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            for p in pairs:
                rec = {
                    "pair_id": p.pair_id,
                    "module_path": p.module_path,
                    "symbol": p.symbol,
                    "gold_body": p.gold_body,
                    "buggy_body": p.buggy_body,
                    "test_excerpt": p.test_excerpt,
                    "assertion_delta": p.assertion_delta,
                    "gold_ast_digest": p.gold_ast_digest,
                    "buggy_ast_digest": p.buggy_ast_digest,
                    "prompt_hint": p.prompt_hint,
                    "check_kind": p.check_kind,
                    "hunk_count": int(p.hunk_count),
                }
                raw = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
                fh.write(raw)
                h.update(raw)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return h.hexdigest()


def load_exec_verified_pairs_jsonl(path: Path | str) -> list[ExecVerifiedBugfix]:
    """Load verified ``ExecVerifiedBugfix`` records from JSONL."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"exec-verified pairs JSONL not found: {src}")
    out: list[ExecVerifiedBugfix] = []
    for raw_line in src.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        obj = json.loads(raw_line)
        out.append(
            ExecVerifiedBugfix(
                pair_id=str(obj["pair_id"]),
                module_path=str(obj["module_path"]),
                symbol=str(obj["symbol"]),
                gold_body=str(obj["gold_body"]),
                buggy_body=str(obj["buggy_body"]),
                test_excerpt=str(obj["test_excerpt"]),
                assertion_delta=str(obj["assertion_delta"]),
                gold_ast_digest=str(obj["gold_ast_digest"]),
                buggy_ast_digest=str(obj["buggy_ast_digest"]),
                prompt_hint=str(obj["prompt_hint"]),
                check_kind=str(obj.get("check_kind", "assert")),
                hunk_count=int(obj.get("hunk_count", 1)),
            )
        )
    return out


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


def _is_unittest_class(node: ast.ClassDef) -> bool:
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id == "TestCase":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "TestCase":
            return True
    return False


def _extract_doctest_targets(
    fns: Sequence[ast.FunctionDef], fn_names: set[str]
) -> tuple[list[str], list[str], set[str]]:
    """Identify functions whose docstrings contain runnable native ``doctest`` examples.

    Preserves native Python ``doctest`` output semantics (expected output is pure
    text checked by :class:`doctest.OutputChecker`, never parsed/evaluated as a
    Python expression). Returns ``(target_fn_names, raw_example_lines, called_syms)``.
    """
    target_fns: list[str] = []
    excerpt_lines: list[str] = []
    called_syms: set[str] = set()
    for fn in fns:
        doc = ast.get_docstring(fn)
        if not doc or ">>>" not in doc:
            continue
        try:
            examples = _DOCTEST_PARSER.get_examples(doc)
        except ValueError:
            continue
        fn_examples: list[str] = []
        fn_called: set[str] = set()
        for ex in examples:
            src = ex.source.strip()
            want = ex.want.strip()
            if (
                not src
                or not want
                or "\n" in src
                or "Traceback" in want
                or "print(" in src
                or len(src) > 160
                or len(want) > 160
            ):
                continue
            try:
                src_expr = ast.parse(src, mode="eval")
            except SyntaxError, ValueError, TypeError:
                continue
            direct_calls = {
                sub.func.id
                for sub in ast.walk(src_expr)
                if isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in fn_names
            }
            if not direct_calls:
                continue
            fn_called.update(direct_calls)
            fn_examples.append(f">>> {src}\n{want}")
        if fn_examples and fn_called:
            target_fns.append(fn.name)
            called_syms.update(fn_called)
            excerpt_lines.extend(fn_examples)
    return list(dict.fromkeys(target_fns)), excerpt_lines[:12], called_syms


def _is_main_guard_if(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.If):
        return False
    test_src = ast.unparse(stmt.test)
    return "__name__" in test_src and "__main__" in test_src


def _build_pytest_wrapper(
    tree: ast.Module, fns: Sequence[ast.FunctionDef], fn_names: set[str]
) -> tuple[str, str, list[str], str]:
    """Return ``(pytest_runnable_source, test_excerpt, called_fn_names, check_kind)``."""
    # 1. Native pytest test_* functions
    test_fns = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    ]
    if test_fns:
        called = sorted(
            {
                sub.func.id
                for tf in test_fns
                for sub in ast.walk(tf)
                if isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in fn_names
            }
        )
        if called:
            cleaned_body = [s for s in tree.body if not _is_main_guard_if(s)]
            runnable = ast.unparse(ast.Module(body=cleaned_body, type_ignores=[]))
            excerpt = "\n\n".join(ast.unparse(tf) for tf in test_fns)[:1400]
            return runnable, excerpt, called, "pytest_fn"

    # 2. Native unittest.TestCase subclasses
    ut_classes = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef)
        and _is_unittest_class(n)
        and any(
            isinstance(m, ast.FunctionDef) and m.name.startswith("test_")
            for m in n.body
        )
    ]
    if ut_classes:
        called = sorted(
            {
                sub.func.id
                for cls in ut_classes
                for sub in ast.walk(cls)
                if isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id in fn_names
            }
        )
        if called:
            cleaned_body = [s for s in tree.body if not _is_main_guard_if(s)]
            runnable = ast.unparse(ast.Module(body=cleaned_body, type_ignores=[]))
            excerpt = "\n\n".join(ast.unparse(cls) for cls in ut_classes)[:1400]
            return runnable, excerpt, called, "unittest"

    # 3. Top-level / __main__ inline assert statements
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
        elif _is_main_guard_if(stmt):
            assert isinstance(stmt, ast.If)
            exec_stmts.extend(stmt.body)
        else:
            exec_stmts.append(stmt)

    if exec_stmts:
        exec_mod = ast.Module(body=exec_stmts, type_ignores=[])
        asserts = [n for n in ast.walk(exec_mod) if isinstance(n, ast.Assert)]
        if asserts:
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
            if called:
                wrapped_lines = [
                    ast.unparse(ast.Module(body=defs_and_imports, type_ignores=[]))
                ]
                wrapped_lines.append("\ndef test_extracted_assertions() -> None:")
                body_src = ast.unparse(exec_mod)
                for ln in body_src.splitlines():
                    wrapped_lines.append(f"    {ln}" if ln.strip() else "")
                full_src = "\n".join(wrapped_lines) + "\n"
                assert_lines = [
                    ln.strip()
                    for ln in body_src.splitlines()
                    if ln.strip().startswith("assert ")
                ]
                excerpt = "\n".join(
                    ["def test_extracted_assertions() -> None:"]
                    + [f"    {a}" for a in assert_lines[:12]]
                )[:1400]
                return full_src, excerpt, called, "assert"

    # 4. Native Python doctest examples executed via stdlib doctest.DocTestRunner
    # (preserving exact doctest text comparison & directive flags — never eval'ing want)
    dt_fns, dt_excerpt_lines, dt_called = _extract_doctest_targets(fns, fn_names)
    if dt_fns and dt_called:
        wrapped_lines = [
            ast.unparse(ast.Module(body=defs_and_imports, type_ignores=[])),
            "",
            "def test_extracted_doctests() -> None:",
            "    import doctest",
            "    import io",
            "    import sys",
            "    _mod = sys.modules[__name__]",
            "    _finder = doctest.DocTestFinder()",
            "    _buf = io.StringIO()",
            "    _runner = doctest.DocTestRunner()",
            "    _failures = 0",
            "    _examples = 0",
            f"    for _fn_name in {tuple(dt_fns)!r}:",
            "        for _dt in _finder.find(getattr(_mod, _fn_name), name=_fn_name, globs=_mod.__dict__):",
            "            _res = _runner.run(_dt, out=_buf.write)",
            "            _examples += _res.attempted",
            "            _failures += _res.failed",
            "    assert _examples > 0, 'no doctest examples executed'",
            "    assert _failures == 0, _buf.getvalue().strip()",
        ]
        full_src = "\n".join(wrapped_lines) + "\n"
        excerpt = "\n".join(["# doctest examples:"] + dt_excerpt_lines[:12])[:1400]
        return full_src, excerpt, sorted(dt_called), "doctest"

    return "", "", [], ""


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


def _verify_candidate_module(
    task: tuple[
        int,
        str,
        str,
        list[str],
        str,
        int,
        int,
        float,
        int,
        int,
        bool,
        frozenset[str],
        frozenset[str],
        frozenset[str],
    ],
) -> tuple[int, bool, list[ExecVerifiedBugfix], int, int]:
    """Worker entrypoint: verify gold pytest pass and failing AST mutants for one module."""
    (
        cand_idx,
        runnable_gold,
        test_excerpt,
        called,
        check_kind,
        cand_seed,
        max_mutants_per_fn,
        timeout_s,
        min_lines,
        max_lines,
        include_multi_hunk,
        forbidden_asts,
        forbidden_ids,
        forbidden_syms,
    ) = task
    ok_gold, _out_gold = _run_pytest_bounded(runnable_gold, timeout_s=timeout_s)
    if not ok_gold:
        return cand_idx, False, [], 0, 0

    try:
        wrapped_tree = ast.parse(runnable_gold)
    except SyntaxError:
        return cand_idx, True, [], 0, 0

    rng = random.Random(cand_seed)
    pairs_out: list[ExecVerifiedBugfix] = []
    overlap_skipped = 0
    no_failing_mutant = 0

    for fn_name in called:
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
        if n_lines < min_lines or n_lines > max_lines:
            continue
        ids = {fn_name} | {a.arg for a in fn_node.args.args}
        if fn_name in forbidden_syms or (ids & forbidden_ids):
            overlap_skipped += 1
            continue
        try:
            gold_dig = canonical_python_ast_digest(gold_src)
        except SyntaxError:
            continue
        if gold_dig in forbidden_asts:
            overlap_skipped += 1
            continue
        if check_zero_identity_lexicon(gold_src):
            continue

        muts = generate_ast_mutants(gold_src, rng=rng, max_mutants=max_mutants_per_fn)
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
            if (
                "AssertionError" not in out_mut
                and "assert " not in out_mut
                and "FAILED" not in out_mut
            ):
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
                    check_kind=check_kind,
                    hunk_count=1,
                )
            )
        # Synthesize up to 1 verified 2-site / multi-hunk failing mutant on longer functions
        # (>= 15 lines) so Lobe 4 balances multi-hunk edits alongside single-site repairs.
        if include_multi_hunk and n_lines >= 15 and fn_pairs:
            seen_mut_digs = {p.buggy_ast_digest for p in fn_pairs}
            added_multi = False
            for base_pair in fn_pairs[:2]:
                if added_multi:
                    break
                second_muts = generate_ast_mutants(
                    base_pair.buggy_body, rng=rng, max_mutants=4
                )
                for m2_idx, m2_raw in enumerate(second_muts):
                    m2_clean = m2_raw.strip()
                    if not m2_clean or m2_clean in (gold_src, base_pair.buggy_body):
                        continue
                    try:
                        m2_dig = canonical_python_ast_digest(m2_clean)
                        if (
                            m2_dig in forbidden_asts
                            or m2_dig == gold_dig
                            or m2_dig in seen_mut_digs
                        ):
                            continue
                        m2_fn = ast.parse(m2_clean).body[0]
                        if not isinstance(m2_fn, ast.FunctionDef):
                            continue
                        hunk_raw = build_line_range_hunk_payload(m2_clean, gold_src)
                        _mode, ops = parse_hunk_operations(hunk_raw)
                        if len(ops) < 2:
                            continue
                    except SyntaxError, ValueError, TypeError, ExecutionError:
                        continue
                    if check_zero_identity_lexicon(m2_clean):
                        continue
                    mod_copy2 = ast.parse(runnable_gold)
                    replaced2 = False
                    for bi, bn in enumerate(mod_copy2.body):
                        if isinstance(bn, ast.FunctionDef) and bn.name == fn_name:
                            mod_copy2.body[bi] = m2_fn
                            replaced2 = True
                            break
                    if not replaced2:
                        continue
                    ok_m2, out_m2 = _run_pytest_bounded(
                        ast.unparse(mod_copy2), timeout_s=timeout_s
                    )
                    if ok_m2 or out_m2 == "TIMEOUT":
                        continue
                    if (
                        "AssertionError" not in out_m2
                        and "assert " not in out_m2
                        and "FAILED" not in out_m2
                    ):
                        continue
                    delta2 = _extract_pytest_reason(out_m2, "", "")
                    if not delta2 or check_zero_identity_lexicon(delta2):
                        continue
                    fn_pairs.append(
                        ExecVerifiedBugfix(
                            pair_id=f"exec_{gold_dig[:10]}_mh{m2_idx}",
                            module_path=base_pair.module_path,
                            symbol=fn_name,
                            gold_body=gold_src,
                            buggy_body=m2_clean,
                            test_excerpt=test_excerpt,
                            assertion_delta=delta2,
                            gold_ast_digest=gold_dig,
                            buggy_ast_digest=m2_dig,
                            prompt_hint=prompt_hint,
                            check_kind=check_kind,
                            hunk_count=len(ops),
                        )
                    )
                    seen_mut_digs.add(m2_dig)
                    added_multi = True
                    break
        if fn_pairs:
            pairs_out.extend(fn_pairs)
        else:
            no_failing_mutant += 1

    return cand_idx, True, pairs_out, overlap_skipped, no_failing_mutant


def extract_exec_verified_python_repairs(
    sources: Sequence[Path],
    *,
    seed: int = 42,
    max_functions: int | None = None,
    max_mutants_per_fn: int = 3,
    timeout_s: float = 5.0,
    min_lines: int = 3,
    max_lines: int = 65,
    workers: int = 1,
    include_multi_hunk: bool = True,
) -> tuple[list[ExecVerifiedBugfix], dict[str, Any]]:
    """Scan local JSONL Python corpora and extract execution-verified AST-mutant repairs."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if min_lines < 2 or max_lines < min_lines:
        raise ValueError(
            f"invalid line bounds: min_lines={min_lines}, max_lines={max_lines}"
        )

    files = _collect_source_files(sources)
    forbidden_asts, forbidden_ids, forbidden_syms = _collect_forbidden_sets(seed=seed)
    frozen_asts = frozenset(forbidden_asts)
    frozen_ids = frozenset(forbidden_ids)
    frozen_syms = frozenset(forbidden_syms)

    docs_scanned = 0
    prefiltered = 0
    gold_passed_modules = 0
    overlap_skipped = 0
    no_failing_mutant = 0
    check_kind_counts: Counter[str] = Counter()
    line_bucket_counts: Counter[str] = Counter()

    seen_gold_digests: set[str] = set()
    extracted: list[ExecVerifiedBugfix] = []

    batch_size = max(16, workers * 8)
    pending: list[
        tuple[
            int,
            str,
            str,
            list[str],
            str,
            int,
            int,
            float,
            int,
            int,
            bool,
            frozenset[str],
            frozenset[str],
            frozenset[str],
        ]
    ] = []

    def _flush_batch(executor: ThreadPoolExecutor | None) -> None:
        nonlocal gold_passed_modules, overlap_skipped, no_failing_mutant
        if not pending:
            return
        if executor is not None:
            results = list(executor.map(_verify_candidate_module, pending))
        else:
            results = [_verify_candidate_module(t) for t in pending]
        results.sort(key=lambda r: r[0])
        for _idx, gold_ok, mod_pairs, ov_skip, no_mut in results:
            if gold_ok:
                gold_passed_modules += 1
            overlap_skipped += ov_skip
            no_failing_mutant += no_mut
            by_dig: dict[str, list[ExecVerifiedBugfix]] = {}
            for p in mod_pairs:
                by_dig.setdefault(p.gold_ast_digest, []).append(p)
            for dig, fn_pairs in by_dig.items():
                if (
                    max_functions is not None
                    and len(seen_gold_digests) >= max_functions
                ):
                    break
                if dig in seen_gold_digests:
                    overlap_skipped += 1
                    continue
                seen_gold_digests.add(dig)
                extracted.extend(fn_pairs)
                check_kind_counts[fn_pairs[0].check_kind] += 1
                n_ln = len(fn_pairs[0].gold_body.splitlines())
                bucket = "3_14" if n_ln < 15 else ("15_30" if n_ln <= 30 else "31_65")
                line_bucket_counts[bucket] += 1
        pending.clear()

    executor: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    )
    try:
        for jf in files:
            if max_functions is not None and len(seen_gold_digests) >= max_functions:
                break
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
                    if "def " not in txt or len(txt) < 120 or len(txt) > 24000:
                        continue
                    if (
                        "assert " not in txt
                        and "def test_" not in txt
                        and "TestCase" not in txt
                        and ">>> " not in txt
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
                    fn_names = {f.name for f in fns}
                    runnable_gold, test_excerpt, called, check_kind = (
                        _build_pytest_wrapper(tree, fns, fn_names)
                    )
                    if not runnable_gold or not test_excerpt or not called:
                        continue
                    if check_zero_identity_lexicon(txt):
                        continue

                    prefiltered += 1
                    cand_seed = (seed ^ 0xE7EC01) + prefiltered * 131
                    pending.append(
                        (
                            prefiltered,
                            runnable_gold,
                            test_excerpt,
                            called,
                            check_kind,
                            cand_seed,
                            max_mutants_per_fn,
                            timeout_s,
                            min_lines,
                            max_lines,
                            bool(include_multi_hunk),
                            frozen_asts,
                            frozen_ids,
                            frozen_syms,
                        )
                    )
                    if len(pending) >= batch_size:
                        _flush_batch(executor)
        _flush_batch(executor)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    stats = {
        "docs_scanned": docs_scanned,
        "prefiltered_modules": prefiltered,
        "gold_passed_modules": gold_passed_modules,
        "unique_exec_functions": len(seen_gold_digests),
        "total_exec_pairs": len(extracted),
        "multi_hunk_pairs": sum(1 for p in extracted if p.hunk_count >= 2),
        "overlap_or_dup_skipped": overlap_skipped,
        "no_failing_mutant_skipped": no_failing_mutant,
        "check_kind_counts": dict(sorted(check_kind_counts.items())),
        "function_line_buckets": dict(sorted(line_bucket_counts.items())),
        "canonical_ast_overlap_count": 0,
    }
    return extracted, stats


def _pairs_to_transducer_rows(
    pairs: Sequence[ExecVerifiedBugfix],
    *,
    tokenizer_path: Path | None = None,
    max_tokens: int = 1000,
    hunk_fraction: float = 0.0,
    hunk_style: str = "line",
    localize_hunks: bool = False,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    tok = None
    if tokenizer_path is not None:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tokenizer_path))

    use_numbered_lines = hunk_style == "line"
    rng = random.Random(seed ^ 0x4C4B01)
    fmt_counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    row_digests: list[str] = []
    for p in pairs:
        fb_line = NormalizedStepFeedback(
            code="CHECK_FAILED",
            backend="code",
            op="PROPOSE_PATCH",
            target=p.module_path,
            detail=f"pytest: {p.assertion_delta}",
        ).render()
        prompt_delta = format_code_synth_prompt(
            path=p.module_path,
            symbol=p.symbol,
            symbol_source=p.buggy_body,
            test_excerpt=p.test_excerpt,
            feedback_line=fb_line,
            user_prompt=(
                f"Fix {p.symbol} in {p.module_path} so all tests pass. {p.prompt_hint}"
            ),
            number_symbol_lines=use_numbered_lines,
        )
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
            number_symbol_lines=use_numbered_lines,
        )
        for prompt in (prompt_delta, prompt_novel):
            use_hunk = hunk_fraction > 0.0 and rng.random() < hunk_fraction
            if use_hunk:
                if hunk_style == "line":
                    if localize_hunks:
                        hunk_inner = build_localized_line_range_hunk_payload(
                            p.buggy_body,
                            p.gold_body,
                            symbol=p.symbol,
                            defect_class=classify_python_defect_class(
                                p.buggy_body, p.gold_body
                            ),
                        )
                    else:
                        hunk_inner = build_line_range_hunk_payload(
                            p.buggy_body, p.gold_body
                        )
                else:
                    hunk_inner = build_minimal_hunk_payload(
                        p.buggy_body, p.gold_body, context_lines=1
                    )
                target_core = format_code_synth_hunk_target(hunk_inner)
                kind_rt, parsed_hunk = extract_fenced_patch_or_hunk(target_core)
                if kind_rt != "hunk":
                    continue
                applied_rt = apply_hunk_blocks_to_span(p.buggy_body, parsed_hunk)
                if applied_rt.rstrip("\n") != p.gold_body.replace("\r\n", "\n").rstrip(
                    "\n"
                ):
                    continue
                target = f"{target_core}<|end|>\n"
                fmt_key = "hunk"
            else:
                target_core = format_code_synth_target(p.gold_body)
                if (
                    extract_fenced_patch_body(target_core).strip()
                    != p.gold_body.strip()
                ):
                    continue
                target = f"{target_core}<|end|>\n"
                fmt_key = "patch"

            if check_zero_identity_lexicon(prompt) or check_zero_identity_lexicon(
                target
            ):
                continue
            if tok is not None:
                n_toks = len(tok.encode(prompt + target, add_special_tokens=False).ids)
                if n_toks > max_tokens:
                    continue
            fmt_counts[fmt_key] += 1
            rows.append(
                {
                    "format_version": 2,
                    "loss_mode": "target_only",
                    "prompt": prompt,
                    "target": target,
                }
            )
            row_digests.append(p.gold_ast_digest)
    return rows, dict(sorted(fmt_counts.items())), row_digests


def compile_exec_verified_bugfix_corpus(
    sources: Sequence[Path],
    output_dir: Path | str,
    *,
    seed: int = 42,
    max_functions: int | None = None,
    max_mutants_per_fn: int = 3,
    timeout_s: float = 5.0,
    min_lines: int = 3,
    max_lines: int = 65,
    workers: int = 1,
    include_multi_hunk: bool = True,
    tokenizer_path: Path | None = None,
    max_tokens: int = 1000,
    hunk_fraction: float = 0.0,
    hunk_style: str = "line",
    localize_hunks: bool = False,
    blend_code_synth_dir: Path | None = None,
    exec_repeat: int = 2,
    lexical_replay_path: Path | None = None,
    lexical_replay_fraction: float = 0.0,
    export_pairs_path: Path | None = None,
) -> dict[str, Any]:
    """Compile execution-verified real Python repairs (standalone or blended with code_synth + replay)."""
    if exec_repeat < 1:
        raise ValueError(f"exec_repeat must be >= 1, got {exec_repeat}")
    if (
        isinstance(hunk_fraction, bool)
        or not isinstance(hunk_fraction, (int, float))
        or not math.isfinite(float(hunk_fraction))
        or not (0.0 <= float(hunk_fraction) <= 1.0)
    ):
        raise ValueError(
            f"hunk_fraction must be a finite number in [0.0, 1.0], got {hunk_fraction!r}"
        )
    if hunk_style not in ("line", "old"):
        raise ValueError(f"hunk_style must be 'line' or 'old', got {hunk_style!r}")
    validate_lexical_replay(lexical_replay_path, lexical_replay_fraction)

    pairs, extract_stats = extract_exec_verified_python_repairs(
        sources,
        seed=seed,
        max_functions=max_functions,
        max_mutants_per_fn=max_mutants_per_fn,
        timeout_s=timeout_s,
        min_lines=min_lines,
        max_lines=max_lines,
        workers=workers,
        include_multi_hunk=include_multi_hunk,
    )
    exported_pairs_sha: str | None = None
    if export_pairs_path is not None:
        exported_pairs_sha = save_exec_verified_pairs_jsonl(export_pairs_path, pairs)
    exec_rows, exec_fmt_counts, exec_row_digests = _pairs_to_transducer_rows(
        pairs,
        tokenizer_path=tokenizer_path,
        max_tokens=max_tokens,
        hunk_fraction=float(hunk_fraction),
        hunk_style=hunk_style,
        localize_hunks=localize_hunks,
        seed=seed,
    )
    if not exec_rows:
        raise ValueError("no execution-verified rows extracted after filtering")

    rng = random.Random(seed ^ 0xE7EC99)
    synth_train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    split_ast_overlap = 0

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
                if "<|code_context|>" not in str(row.get("prompt") or ""):
                    continue
                synth_train_rows.append(row)
        with va_path.open("r", encoding="utf-8") as fh:
            val_rows = [json.loads(line) for line in fh if line.strip()]
    else:
        # Group rows strictly by gold canonical AST digest so multiple mutants of the
        # same function never straddle train and validation splits.
        groups: dict[str, list[dict[str, Any]]] = {}
        for row, dig in zip(exec_rows, exec_row_digests, strict=True):
            groups.setdefault(dig, []).append(row)
        group_keys = list(groups.keys())
        rng.shuffle(group_keys)
        if len(group_keys) <= 1:
            val_keys: list[str] = []
            train_keys = group_keys
        else:
            val_group_n = max(1, min(len(group_keys) - 1, round(len(group_keys) * 0.1)))
            val_keys = group_keys[:val_group_n]
            train_keys = group_keys[val_group_n:]
        val_rows = [r for k in val_keys for r in groups[k]]
        exec_rows = [r for k in train_keys for r in groups[k]]
        rng.shuffle(val_rows)
        rng.shuffle(exec_rows)
        split_ast_overlap = len(set(train_keys) & set(val_keys))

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
        "hunk_fraction": float(hunk_fraction),
        "hunk_style": hunk_style,
        "localize_hunks": bool(localize_hunks),
        "include_multi_hunk": bool(include_multi_hunk),
        "exec_target_format_counts": exec_fmt_counts,
        "lexicon_violations": 0,
        "canonical_ast_overlap_count": split_ast_overlap,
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
            **(
                {"exported_exec_pairs.jsonl": exported_pairs_sha}
                if exported_pairs_sha is not None
                else {}
            ),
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
    "load_exec_verified_pairs_jsonl",
    "save_exec_verified_pairs_jsonl",
]
