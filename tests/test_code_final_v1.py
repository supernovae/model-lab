"""Unit and anti-leakage tests for the strictly SEALED 30-task ``code_final_v1`` suite.

These tests verify structural validity, buggy baseline failure, gold fix pass
(syntax + isolated Ruff + visible tests + fail-closed hidden oracles), pinned
manifest digest, 0% canonical-AST & identifier overlap, structural near-duplicate
separation against all 377 procedural train/val specs, and 0/30 retention inside
the real-world bug-fix corpus extractor. Zero neural evaluation is performed here.
"""

from __future__ import annotations

import ast
import difflib
import json
import tempfile
from collections import Counter
from pathlib import Path

import pytest

from klab.corpus.code_final_v1 import (
    CODE_FINAL_V1_CATEGORIES,
    CODE_FINAL_V1_MANIFEST_SHA256,
    CODE_FINAL_V1_SEALED,
    CODE_FINAL_V1_SUITE,
    code_final_v1_manifest,
)
from klab.corpus.code_synth_corpus import (
    CODE_AIRLOCK_RESERVED_AST_DIGESTS,
    CODE_AIRLOCK_RESERVED_IDENTIFIERS,
    HELD_OUT_CODE_ORACLE_SUITE,
    _all_archetype_specs,
    canonical_python_ast_digest,
)
from klab.corpus.real_bugfix_corpus import extract_real_python_bugfix_pairs
from klab.ir.code_airlock import (
    CodeAirlockBackend,
    is_bwrap_sandbox_available,
    materialize_seed_git_repo,
    verify_patch_with_hidden_oracles,
)

# On Linux hosts with bubblewrap, every fixture runs inside the real bwrap sandbox.
# On CI containers without bwrap, trusted fixtures opt in explicitly while dedicated
# sandbox tests still verify fail-closed SANDBOX_UNAVAILABLE.
_ALLOW_UNSANDBOXED = not is_bwrap_sandbox_available()


def _render_module(prefix: str, body: str) -> str:
    return (
        f"{prefix.rstrip()}\n\n\n{body.strip()}\n"
        if prefix.strip()
        else f"{body.strip()}\n"
    )


def _ast_edge_multiset(src: str) -> Counter[tuple[str, str]]:
    """Collect parent->child AST node-type edges (docstring stripped) for near-duplicate checks."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:]
    edges: list[tuple[str, str]] = []
    for parent in ast.walk(tree):
        pname = type(parent).__name__
        for child in ast.iter_child_nodes(parent):
            edges.append((pname, type(child).__name__))
    return Counter(edges)


def _jaccard(a: Counter[tuple[str, str]], b: Counter[tuple[str, str]]) -> float:
    return sum((a & b).values()) / max(1, sum((a | b).values()))


def _ast_preorder_tokens(src: str) -> list[str]:
    """Return preorder AST node-type tokens (docstring stripped) for fast autojunk=False matching."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:]
    tokens: list[str] = []

    def _walk(node: ast.AST) -> None:
        tokens.append(type(node).__name__)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    _walk(tree)
    return tokens


def test_code_final_v1_sealed_structure_balance_and_pinned_digest() -> None:
    assert CODE_FINAL_V1_SEALED is True
    assert len(CODE_FINAL_V1_SUITE) == 30
    counts = Counter(sp.category for sp in CODE_FINAL_V1_SUITE)
    assert set(counts.keys()) == set(CODE_FINAL_V1_CATEGORIES)
    assert all(counts[cat] == 5 for cat in CODE_FINAL_V1_CATEGORIES)
    assert len({sp.task_id for sp in CODE_FINAL_V1_SUITE}) == 30
    assert len({sp.symbol for sp in CODE_FINAL_V1_SUITE}) == 30
    assert len({sp.module_path for sp in CODE_FINAL_V1_SUITE}) == 30
    manifest = code_final_v1_manifest()
    assert manifest["sealed"] is True
    assert manifest["total_tasks"] == 30
    assert manifest["sha256"] == CODE_FINAL_V1_MANIFEST_SHA256


def test_code_final_v1_zero_ast_identifier_and_structural_near_duplicate_overlap() -> (
    None
):
    train_val_specs = [
        sp for _arch, specs in _all_archetype_specs(seed=42) for sp in specs
    ]
    prior_specs = (*train_val_specs, *HELD_OUT_CODE_ORACLE_SUITE)

    prior_ast_digests: set[str] = set(CODE_AIRLOCK_RESERVED_AST_DIGESTS)
    prior_symbols: set[str] = set(CODE_AIRLOCK_RESERVED_IDENTIFIERS)
    prior_modules: set[str] = set()
    for sp in prior_specs:
        prior_ast_digests.add(canonical_python_ast_digest(sp.fixed_body))
        prior_ast_digests.add(canonical_python_ast_digest(sp.buggy_body))
        prior_symbols.add(sp.symbol)
        prior_modules.add(sp.module_path)

    train_val_fps = [
        (sp.task_id, sp.symbol, _ast_edge_multiset(sp.fixed_body))
        for sp in train_val_specs
    ]
    # Representative preorder AST-token sequence per archetype (fast, autojunk=False)
    archetype_tokens = [
        (arch, specs[0].symbol, _ast_preorder_tokens(specs[0].fixed_body))
        for arch, specs in _all_archetype_specs(seed=42)
        if specs
    ]

    # Regression fixture: verify this gate catches the retired cf02_zigzag_turns near-duplicate
    retired_cf02_body = (
        "def count_direction_flips(series: list[float]) -> int:\n"
        "    if len(series) < 3:\n"
        "        return 0\n"
        "    flips = 0\n"
        "    prev_dir = 0\n"
        "    for i in range(1, len(series)):\n"
        "        delta = series[i] - series[i - 1]\n"
        "        if delta == 0:\n"
        "            continue\n"
        "        cur_dir = 1 if delta > 0 else -1\n"
        "        if prev_dir != 0 and cur_dir != prev_dir:\n"
        "            flips += 1\n"
        "        prev_dir = cur_dir\n"
        "    return flips\n"
    )
    retired_toks = _ast_preorder_tokens(retired_cf02_body)
    retired_max = max(
        difflib.SequenceMatcher(None, retired_toks, atoks, autojunk=False).ratio()
        for _arch, _sym, atoks in archetype_tokens
    )
    assert retired_max >= 0.77, (
        f"near-duplicate gate failed to catch retired cf02 fixture (got {retired_max:.3f})"
    )

    final_fixed_digests: set[str] = set()
    for sp in CODE_FINAL_V1_SUITE:
        ast.parse(_render_module(sp.helper_source, sp.buggy_body))
        ast.parse(_render_module(sp.helper_source, sp.fixed_body))
        assert sp.symbol not in prior_symbols, f"symbol overlap: {sp.symbol}"
        assert sp.module_path not in prior_modules, f"module overlap: {sp.module_path}"
        fix_dig = canonical_python_ast_digest(sp.fixed_body)
        bug_dig = canonical_python_ast_digest(sp.buggy_body)
        assert fix_dig not in prior_ast_digests, (
            f"fixed AST overlap for {sp.task_id} ({sp.symbol})"
        )
        assert bug_dig not in prior_ast_digests, (
            f"buggy AST overlap for {sp.task_id} ({sp.symbol})"
        )
        assert fix_dig != bug_dig, f"no structural diff for {sp.task_id}"
        assert fix_dig not in final_fixed_digests, (
            f"duplicate fixed AST inside code_final_v1: {sp.task_id}"
        )
        final_fixed_digests.add(fix_dig)

        # Near-duplicate control-flow / AST-edge separation check (B1)
        fp = _ast_edge_multiset(sp.fixed_body)
        best_sim, best_tid, best_sym = max(
            ((_jaccard(fp, tfp), tid, sym) for tid, sym, tfp in train_val_fps),
            key=lambda x: x[0],
        )
        assert best_sim < 0.72, (
            f"structural near-duplicate detected for {sp.task_id}: "
            f"Jaccard={best_sim:.3f} vs {best_tid} ({best_sym})"
        )
        ftoks = _ast_preorder_tokens(sp.fixed_body)
        best_seq, best_arch, best_asym = max(
            (
                (
                    difflib.SequenceMatcher(None, ftoks, atoks, autojunk=False).ratio(),
                    arch,
                    sym,
                )
                for arch, sym, atoks in archetype_tokens
            ),
            key=lambda x: x[0],
        )
        assert best_seq < 0.77, (
            f"preorder AST-token near-duplicate for {sp.task_id}: "
            f"ratio={best_seq:.3f} vs {best_arch} ({best_asym})"
        )


def test_real_bugfix_extractor_refuses_all_sealed_code_final_v1_tasks(
    tmp_path: Path,
) -> None:
    """B2 regression: real_bugfix_corpus MUST retain 0/30 sealed code_final_v1 tasks
    both under their original module/symbol names AND when alpha-renamed."""
    src_exact = tmp_path / "commits_exact.jsonl"
    exact_rows = [
        {
            "old_file": sp.module_path,
            "new_file": sp.module_path,
            "old_contents": _render_module(sp.helper_source, sp.buggy_body),
            "new_contents": _render_module(sp.helper_source, sp.fixed_body),
            "subject": f"Fix edge-case bug in {sp.symbol} implementation",
        }
        for sp in CODE_FINAL_V1_SUITE
    ]
    src_exact.write_text(
        "\n".join(json.dumps(r) for r in exact_rows) + "\n", encoding="utf-8"
    )
    pairs_exact, _stats_exact = extract_real_python_bugfix_pairs(
        [src_exact], max_chars=4000
    )
    assert len(pairs_exact) == 0, (
        f"real_bugfix_corpus leaked {len(pairs_exact)}/30 exact final tasks"
    )

    # Renamed module & function name: MUST still be caught by canonical AST!
    src_renamed = tmp_path / "commits_renamed.jsonl"
    renamed_rows = [
        {
            "old_file": f"unseen_pkg_{idx}/impl.py",
            "new_file": f"unseen_pkg_{idx}/impl.py",
            "old_contents": _render_module(
                sp.helper_source,
                sp.buggy_body.replace(f"def {sp.symbol}(", f"def renamed_fn_{idx}(", 1),
            ),
            "new_contents": _render_module(
                sp.helper_source,
                sp.fixed_body.replace(f"def {sp.symbol}(", f"def renamed_fn_{idx}(", 1),
            ),
            "subject": f"Fix edge-case bug in renamed_fn_{idx} implementation",
        }
        for idx, sp in enumerate(CODE_FINAL_V1_SUITE)
    ]
    src_renamed.write_text(
        "\n".join(json.dumps(r) for r in renamed_rows) + "\n", encoding="utf-8"
    )
    pairs_renamed, stats_renamed = extract_real_python_bugfix_pairs(
        [src_renamed], max_chars=4000
    )
    assert len(pairs_renamed) == 0, (
        f"real_bugfix_corpus leaked {len(pairs_renamed)}/30 renamed final tasks"
    )
    assert stats_renamed["skipped_forbidden_overlap"] >= 20


@pytest.mark.parametrize("sp", CODE_FINAL_V1_SUITE, ids=lambda s: s.task_id)
def test_code_final_v1_buggy_fails_and_gold_passes_hidden_oracle(sp) -> None:
    with tempfile.TemporaryDirectory(prefix=f"cf_{sp.task_id}_") as tmp:
        root = Path(tmp)
        repo_dir = root / "repo"
        pkg = Path(sp.module_path).parts[1]
        seed_files = {
            f"src/{pkg}/__init__.py": "",
            sp.module_path: _render_module(sp.helper_source, sp.buggy_body),
            sp.test_path: sp.visible_test_source,
        }
        materialize_seed_git_repo(seed_files, repo_dir)
        backend = CodeAirlockBackend(
            repo_root=repo_dir,
            checks=("syntax", "ruff", "pytest"),
            timeout_s=15.0,
            allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
        )

        # 1. Buggy baseline MUST fail visible checks
        buggy_res = str(backend.call("RUN_CHECKS", (sp.module_path,)))
        assert buggy_res.startswith("FAIL:"), (
            f"{sp.task_id} buggy baseline unexpectedly passed: {buggy_res}"
        )

        # 2. Gold fix MUST pass syntax + isolated Ruff + visible pytest + hidden oracle
        handle = backend.payload_store.put(sp.fixed_body)
        passed, outcomes = verify_patch_with_hidden_oracles(
            backend,
            op="PROPOSE_PATCH",
            args=(sp.module_path, sp.symbol, handle),
            hidden_test_files={"tests/test_hidden_oracle.py": sp.hidden_oracle_source},
        )
        assert passed, f"{sp.task_id} gold fix failed checks: {outcomes}"
