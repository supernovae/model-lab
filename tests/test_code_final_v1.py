"""Unit and anti-leakage tests for the strictly SEALED 30-task ``code_final_v1`` suite.

These tests verify structural validity, buggy baseline failure, gold fix pass
(syntax + isolated Ruff + visible tests + fail-closed hidden oracles), and 0%
parameter-permutation-invariant canonical-AST & identifier overlap against all
training/validation archetypes and prior code suites. Zero neural evaluation is
performed here.
"""

from __future__ import annotations

import ast
import tempfile
from collections import Counter
from pathlib import Path

import pytest

from klab.corpus.code_final_v1 import (
    CODE_FINAL_V1_CATEGORIES,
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
from klab.ir.code_airlock import (
    CodeAirlockBackend,
    materialize_seed_git_repo,
    verify_patch_with_hidden_oracles,
)


def _render_module(prefix: str, body: str) -> str:
    return (
        f"{prefix.rstrip()}\n\n\n{body.strip()}\n"
        if prefix.strip()
        else f"{body.strip()}\n"
    )


def test_code_final_v1_sealed_structure_and_balance() -> None:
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
    assert len(manifest["sha256"]) == 64


def test_code_final_v1_zero_ast_and_identifier_overlap() -> None:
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

    final_fixed_digests: set[str] = set()
    for sp in CODE_FINAL_V1_SUITE:
        # Must parse cleanly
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
