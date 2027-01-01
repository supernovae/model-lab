"""Unit and integration tests for PatchPayloadStore, transitive test discovery,
hidden oracle verification, and the conditional Lobe 4 Code Patch Synthesizer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from klab.ir import (
    BackendRegistry,
    CodeAirlockBackend,
    ExecutionError,
    IrFormat,
    PatchPayloadStore,
    StepFabricRunner,
    export_verified_step_record,
    extract_fenced_patch_body,
    format_code_synth_target,
    is_bwrap_sandbox_available,
    materialize_seed_git_repo,
    parse_ir,
    run_code_patch_synthesis,
    verify_patch_with_hidden_oracles,
    verify_static_provenance,
)
from klab.ir.fabric_cli import FabricSession, apply_fabric_plan

_ALLOW_UNSANDBOXED = not is_bwrap_sandbox_available()


def _make_transitive_repo(tmp_path: Path) -> Path:
    return materialize_seed_git_repo(
        {
            "src/mod/limits.py": (
                "MAX_PCT = 50.0\n\n"
                "def bound_pct(v: float) -> float:\n"
                "    if v < 0.0:\n"
                "        return 0.0\n"
                "    if v > MAX_PCT:\n"
                "        return MAX_PCT\n"
                "    return float(v)\n"
            ),
            "src/mod/calc.py": (
                "from mod.limits import bound_pct\n\n"
                "def net_amount(base: float, pct: float) -> float:\n"
                '    """Compute net amount after bounded percentage reduction."""\n'
                "    if base < 0.0:\n"
                '        raise ValueError("base must be non-negative")\n'
                "    p = bound_pct(pct)\n"
                "    return round(base * (1.0 + p / 100.0), 2)\n"
            ),
            "tests/test_calc.py": (
                "from mod.calc import net_amount\n\n"
                "def test_net_amount_reduces() -> None:\n"
                "    assert net_amount(100.0, 20.0) == 80.0\n"
            ),
        },
        tmp_path / "repo",
    )


def test_patch_payload_store_roundtrip_tamper_missing_and_quotes(
    tmp_path: Path,
) -> None:
    store_dir = tmp_path / "payloads"
    store = PatchPayloadStore(store_dir)

    body = (
        "def net_amount(base: float, pct: float) -> float:\n"
        '    """Compute net amount after bounded percentage reduction."""\n'
        "    if base < 0.0:\n"
        '        raise ValueError("base must be non-negative")\n'
        "    p = bound_pct(pct)\n"
        "    return round(base * (1.0 - p / 100.0), 2)"
    )
    handle = store.put(body.replace("\n", "\r\n"))
    assert handle.startswith("patch:") and len(handle) == 22
    assert store.get(handle) == body

    # Missing handle fails closed
    with pytest.raises(ExecutionError) as exc_miss:
        store.get("patch:0000000000000000")
    assert exc_miss.value.code == "PATCH_PAYLOAD_MISSING"

    with pytest.raises(ExecutionError) as exc_bad:
        store.get("patch:not_a_hex_digest")
    assert exc_bad.value.code == "PATCH_PAYLOAD_MISSING"

    # Multi-line body with """docstrings""" and "double quotes" passes Rust crates/klab-ir
    # + ephemeral git worktree + atomic apply with zero quote-escaping errors!
    repo = _make_transitive_repo(tmp_path)
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
        payload_store=store,
    )
    reg = BackendRegistry(
        (cb,),
        backend_params={
            "code": {
                "repo_root": str(repo),
                "checks": ["syntax", "pytest"],
                "allow_unsandboxed_checks": _ALLOW_UNSANDBOXED,
                "payload_store_dir": str(store_dir),
            }
        },
    )
    runner = StepFabricRunner(world=None, registry=reg)
    ir_ssa = (
        f"r0 = CALL(backend=code, op=PROPOSE_PATCH, "
        f'args=[ " src/mod/calc.py", " net_amount", " {handle}" ])\n'
        "EMIT(r0)"
    )
    ast = parse_ir(ir_ssa, IrFormat.SSA)
    verify_static_provenance(
        f"Patch net_amount in src/mod/calc.py with {handle}",
        runner.schema_header(),
        ast,
    )
    plan_trace = runner.execute(ast, execution_mode="plan")
    assert plan_trace.status == "PLAN_READY"
    assert plan_trace.plan_diff is not None

    # Tamper payload on disk before apply -> apply MUST refuse with PATCH_PAYLOAD_TAMPERED
    # and touch 0 bytes of live repo!
    sha16 = handle.split(":", 1)[1]
    patch_file = store_dir / f"{sha16}.patch"
    orig_live = (repo / "src/mod/calc.py").read_bytes()
    patch_file.write_text(
        "def net_amount(base, pct):\n    return 9999\n", encoding="utf-8"
    )
    with pytest.raises(ExecutionError) as exc_tamp:
        runner.apply_plan(plan_trace, approved=True)
    assert exc_tamp.value.code == "PATCH_PAYLOAD_TAMPERED"
    assert (repo / "src/mod/calc.py").read_bytes() == orig_live

    # Restore valid payload -> apply commits cleanly!
    store.put(body)
    receipt = runner.apply_plan(plan_trace, approved=True)
    assert receipt.committed_value.startswith("src/mod/calc.py@")
    assert "1.0 - p / 100.0" in (repo / "src/mod/calc.py").read_text(encoding="utf-8")


def test_extract_fenced_patch_body_strict() -> None:
    body = 'def f(x: int) -> int:\n    """Doc."""\n    if x < 0:\n        raise ValueError("neg")\n    return x'
    fenced = format_code_synth_target(body)
    assert extract_fenced_patch_body(fenced) == body

    for bad in (
        "def f(x): return x",
        "<|patch|>\n   \n<|/patch|>",
        "<|/patch|>\ndef f(): pass\n<|patch|>",
        "<|patch|>\ndef a(): pass\n<|patch|>\ndef b(): pass\n<|/patch|>",
    ):
        with pytest.raises(ExecutionError) as exc:
            extract_fenced_patch_body(bad)
        assert exc.value.code == "PATCH_FENCE_INVALID"


def test_transitive_reverse_import_test_discovery_and_cycles(tmp_path: Path) -> None:
    repo = materialize_seed_git_repo(
        {
            "src/app/__init__.py": (
                "from app.core import core_val\nfrom app.sibling import sib_val\n"
            ),
            "src/app/core.py": "from .cycle import helper_c\n\ndef core_val() -> int:\n    return 1\n",
            "src/app/cycle.py": "from .core import core_val\n\ndef helper_c() -> int:\n    return core_val()\n",
            "src/app/service.py": "from app.core import core_val\n\ndef run_svc() -> int:\n    return core_val() + 1\n",
            "src/app/sibling.py": "def sib_val() -> int:\n    return 7\n",
            "tests/test_service.py": "from app.service import run_svc\n\ndef test_svc():\n    assert run_svc() == 2\n",
            "tests/test_sibling.py": "from app.sibling import sib_val\n\ndef test_sib():\n    assert sib_val() == 7\n",
            "tests/test_unrelated.py": "def test_other():\n    assert 1 + 1 == 2\n",
        },
        tmp_path / "cyc_repo",
    )
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax",),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    # Transitive chain: core.py -> service.py -> test_service.py (even with core <-> cycle circular import!)
    # AND tests importing re-exported symbol from app/__init__.py are included without bleeding siblings (#971).
    repo_reexp = materialize_seed_git_repo(
        {
            "src/app/__init__.py": (
                "from app.core import core_val\nfrom app.sibling import sib_val\n"
            ),
            "src/app/core.py": "def core_val() -> int:\n    return 1\n",
            "src/app/sibling.py": "def sib_val() -> int:\n    return 7\n",
            "tests/test_core.py": "from app.core import core_val\n\ndef test_c():\n    assert core_val() == 1\n",
            "tests/test_public_api.py": "from app import core_val\n\ndef test_pub():\n    assert core_val() == 1\n",
            "tests/test_sibling.py": "from app.sibling import sib_val\n\ndef test_sib():\n    assert sib_val() == 7\n",
        },
        tmp_path / "reexp_repo",
    )
    cb_reexp = CodeAirlockBackend(
        repo_root=repo_reexp,
        checks=("syntax",),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    core_tests = str(cb_reexp.call("LIST_TESTS", ("src/app/core.py",)))
    assert "tests/test_core.py" in core_tests
    assert "tests/test_public_api.py" in core_tests
    assert "tests/test_sibling.py" not in core_tests
    assert (
        str(cb_reexp.call("LIST_TESTS", ("src/app/sibling.py",)))
        == "tests/test_sibling.py"
    )

    discovered = cb.call("LIST_TESTS", ("src/app/core.py",))
    assert "tests/test_service.py" in str(discovered)
    assert "tests/test_sibling.py" not in str(discovered)
    assert "tests/test_unrelated.py" not in str(discovered)
    # Re-exporting __init__.py must NOT bleed sibling tests into direct submodule imports
    sib_tests = cb.call("LIST_TESTS", ("src/app/sibling.py",))
    assert str(sib_tests) == "tests/test_sibling.py"


def test_hidden_oracle_catches_reward_hacked_patch(tmp_path: Path) -> None:
    repo = _make_transitive_repo(tmp_path)
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    hidden_oracles = {
        "tests/test_hidden_oracle_calc.py": (
            "from mod.calc import net_amount\n\n"
            "def test_hidden_general_cases() -> None:\n"
            "    assert net_amount(200.0, 10.0) == 180.0\n"
            "    assert net_amount(50.0, 50.0) == 25.0\n"
        )
    }

    # Reward-hacked patch hardcodes the visible test case (100.0, 20.0) -> 80.0!
    hacked_body = (
        "def net_amount(base: float, pct: float) -> float:\n"
        "    if base == 100.0 and pct == 20.0:\n"
        "        return 80.0\n"
        "    return 0.0"
    )
    hacked_handle = cb.payload_store.put(hacked_body)
    passed_hack, outcomes_hack = verify_patch_with_hidden_oracles(
        cb,
        op="PROPOSE_PATCH",
        args=("src/mod/calc.py", "net_amount", hacked_handle),
        hidden_test_files=hidden_oracles,
    )
    assert not passed_hack
    vis_ok = all(o.ok for o in outcomes_hack if o.check != "hidden_oracle_pytest")
    hid_ok = all(o.ok for o in outcomes_hack if o.check == "hidden_oracle_pytest")
    assert vis_ok is True
    assert hid_ok is False
    # Hidden oracle files are NEVER written into live repo or visible_files()!
    assert "tests/test_hidden_oracle_calc.py" not in cb.visible_files()
    assert not (repo / "tests/test_hidden_oracle_calc.py").exists()

    # Refuses to export reward-hacked record when hidden_oracle_passed=False
    with pytest.raises(ExecutionError) as exc_ho:
        export_verified_step_record(
            schema_header=cb.capability_line(),
            ingress=f"Patch net_amount in src/mod/calc.py with {hacked_handle}",
            ir_ssa=f'r0 = CALL(backend=code, op=PROPOSE_PATCH, args=[ " src/mod/calc.py", " net_amount", " {hacked_handle}" ])\nEMIT(r0)',
            trace_hash="abc123",
            hidden_oracle_passed=False,
        )
    assert exc_ho.value.code == "HIDDEN_ORACLE_FAILED"

    # Real general fix passes BOTH visible checks AND hidden oracles!
    good_body = (
        "def net_amount(base: float, pct: float) -> float:\n"
        '    """Compute net amount after bounded percentage reduction."""\n'
        "    if base < 0.0:\n"
        '        raise ValueError("base must be non-negative")\n'
        "    p = bound_pct(pct)\n"
        "    return round(base * (1.0 - p / 100.0), 2)"
    )
    good_handle = cb.payload_store.put(good_body)
    passed_good, outcomes_good = verify_patch_with_hidden_oracles(
        cb,
        op="PROPOSE_PATCH",
        args=("src/mod/calc.py", "net_amount", good_handle),
        hidden_test_files=hidden_oracles,
    )
    assert passed_good is True
    assert all(o.ok for o in outcomes_good)
    assert "tests/test_hidden_oracle_calc.py" not in cb.visible_files()


def test_code_synthesizer_1step_markov_repair_and_cold_resume_apply(
    tmp_path: Path,
) -> None:
    repo = _make_transitive_repo(tmp_path)
    store_dir = tmp_path / "payload_store"
    sess_path = tmp_path / "session.json"
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
        payload_store_dir=store_dir,
    )
    session = FabricSession(sess_path)
    seen_prompts: list[str] = []

    def fake_lobe4(prompt: str, k: int, round_idx: int) -> list[str]:
        seen_prompts.append(prompt)
        if round_idx == 0:
            # Round 0 fails pytest in ephemeral worktree -> triggers 1-line NormalizedStepFeedback
            bad = (
                "def net_amount(base: float, pct: float) -> float:\n"
                '    raise ValueError("always fails")'
            )
            return [format_code_synth_target(bad)]
        # Round 1 MUST receive 1-line feedback CHECK_FAILED(...) and emit fixed body with quotes!
        assert "feedback CHECK_FAILED(" in prompt
        fixed = (
            "def net_amount(base: float, pct: float) -> float:\n"
            '    """Compute net amount after bounded percentage reduction."""\n'
            "    if base < 0.0:\n"
            '        raise ValueError("base must be non-negative")\n'
            "    p = bound_pct(pct)\n"
            "    return round(base * (1.0 - p / 100.0), 2)"
        )
        return [format_code_synth_target(fixed)]

    orig_live = (repo / "src/mod/calc.py").read_bytes()
    res = run_code_patch_synthesis(
        backend=cb,
        path="src/mod/calc.py",
        symbol="net_amount",
        user_prompt="Fix net_amount so percentage reduces base instead of increasing it.",
        candidate_generator=fake_lobe4,
        rerank_k=2,
        max_repair_rounds=1,
        session=session,
    )
    assert res.status == "PLAN_READY"
    assert res.rounds_used == 2
    assert res.plan_hash is not None
    assert res.patch_handle is not None and res.patch_handle.startswith("patch:")
    # Rejected Round-0 candidates are garbage-collected; only the chosen patch remains on disk (#969)
    assert len(list(store_dir.glob("*.patch"))) == 1
    # Live repo untouched during plan!
    assert (repo / "src/mod/calc.py").read_bytes() == orig_live
    session.save()

    # Cold-Resume apply from disk in a brand-new process/session with zero in-memory state!
    applied = apply_fabric_plan(
        plan_hash=res.plan_hash,
        session_path=sess_path,
    )
    assert applied["status"] == "COMMITTED"
    assert "1.0 - p / 100.0" in (repo / "src/mod/calc.py").read_text(encoding="utf-8")


def test_code_synthesizer_and_airlock_have_zero_domain_strings() -> None:
    root = Path(__file__).resolve().parent.parent / "src" / "klab" / "ir"
    for fname in ("code_synthesizer.py", "code_airlock.py", "workflow.py"):
        src = (root / fname).read_text(encoding="utf-8").lower()
        for word in (
            "chembl",
            "pubmed",
            "biotech",
            "lab-repo",
            "ops-deploy",
            "pricing.py",
            "discount_pct",
            "kybern-workshop",
            "darkmatter-zero",
        ):
            assert word not in src, f"forbidden domain string {word!r} in {fname}"


def test_code_synth_corpus_zero_overlap_and_mechanical_oracle_verification(
    tmp_path: Path,
) -> None:
    from klab.corpus.code_synth_corpus import (
        CODE_AIRLOCK_RESERVED_IDENTIFIERS,
        HELD_OUT_CODE_ORACLE_SUITE,
        TRAIN_FAMILY_COUNT,
        _all_family_specs,
        _task_identifiers,
        _verify_python_body_against_tests,
        compile_code_synth_corpus,
    )

    assert TRAIN_FAMILY_COUNT >= 48
    assert len(HELD_OUT_CODE_ORACLE_SUITE) == 10

    # Verify all 10 held-out oracle benchmarks: buggy fails visible, fixed passes visible & hidden!
    held_out_ids: set[str] = set()
    for ho in HELD_OUT_CODE_ORACLE_SUITE:
        held_out_ids |= _task_identifiers(ho)
        assert not (_task_identifiers(ho) & CODE_AIRLOCK_RESERVED_IDENTIFIERS)
        # Strip 'from ... import ...' line when running in isolated single-namespace check
        vis_no_imp = "\n".join(
            ln
            for ln in ho.visible_test_source.splitlines()
            if not ln.startswith("from ")
        )
        hid_no_imp = "\n".join(
            ln
            for ln in ho.hidden_oracle_source.splitlines()
            if not ln.startswith("from ")
        )
        bug_ok, _ = _verify_python_body_against_tests(
            ho.helper_source, ho.buggy_body, vis_no_imp
        )
        assert not bug_ok, f"held-out buggy {ho.task_id} should fail visible test"
        vis_ok, vis_err = _verify_python_body_against_tests(
            ho.helper_source, ho.fixed_body, vis_no_imp
        )
        assert vis_ok, f"held-out fixed {ho.task_id} failed visible: {vis_err}"
        hid_ok, hid_err = _verify_python_body_against_tests(
            ho.helper_source, ho.fixed_body, hid_no_imp
        )
        assert hid_ok, f"held-out fixed {ho.task_id} failed hidden oracle: {hid_err}"

    # Verify 0% stdlib shadowing, 0% identifier overlap, and 0% canonical-AST overlap!
    import sys

    from klab.corpus.code_synth_corpus import (
        CODE_AIRLOCK_RESERVED_AST_DIGESTS,
        _top_level_package,
        canonical_python_ast_digest,
    )

    for sp in (*_all_family_specs(42), *HELD_OUT_CODE_ORACLE_SUITE):
        assert _top_level_package(sp.module_path) not in sys.stdlib_module_names, (
            f"stdlib shadow on {sp.task_id}: {sp.module_path}"
        )

    # Verify ho_10_peak_count runs cleanly through real CodeAirlockBackend + hidden oracle pytest
    ho10 = HELD_OUT_CODE_ORACLE_SUITE[9]
    assert ho10.task_id == "ho_10_peak_count"
    ho10_pkg = Path(ho10.module_path).parent.as_posix()
    ho10_repo = materialize_seed_git_repo(
        {
            f"{ho10_pkg}/__init__.py": "",
            ho10.module_path: ho10.buggy_body + "\n",
            ho10.test_path: ho10.visible_test_source + "\n",
        },
        tmp_path / "ho10_airlock_repo",
    )
    ho10_cb = CodeAirlockBackend(
        repo_root=ho10_repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    ho10_good_h = ho10_cb.payload_store.put(ho10.fixed_body)
    ho10_pass, _ = verify_patch_with_hidden_oracles(
        ho10_cb,
        op="PROPOSE_PATCH",
        args=(ho10.module_path, ho10.symbol, ho10_good_h),
        hidden_test_files={"tests/test_hidden_peaks.py": ho10.hidden_oracle_source},
    )
    assert ho10_pass is True
    ho10_bad_h = ho10_cb.payload_store.put(ho10.buggy_body)
    ho10_fail, _ = verify_patch_with_hidden_oracles(
        ho10_cb,
        op="PROPOSE_PATCH",
        args=(ho10.module_path, ho10.symbol, ho10_bad_h),
        hidden_test_files={"tests/test_hidden_peaks.py": ho10.hidden_oracle_source},
    )
    assert ho10_fail is False

    held_out_digests = {
        canonical_python_ast_digest(h.fixed_body) for h in HELD_OUT_CODE_ORACLE_SUITE
    }
    for sp in _all_family_specs(42):
        assert not (_task_identifiers(sp) & CODE_AIRLOCK_RESERVED_IDENTIFIERS)
        assert sp.symbol not in {h.symbol for h in HELD_OUT_CODE_ORACLE_SUITE}
        assert sp.module_path not in {h.module_path for h in HELD_OUT_CODE_ORACLE_SUITE}
        d = canonical_python_ast_digest(sp.fixed_body)
        assert d not in held_out_digests, (
            f"canonical-AST leak vs held-out on {sp.task_id}"
        )
        assert d not in CODE_AIRLOCK_RESERVED_AST_DIGESTS, (
            f"canonical-AST leak vs code-airlock on {sp.task_id}"
        )

    # Compile a small verified corpus end-to-end using default lexical_replay_fraction=0.0
    manifest = compile_code_synth_corpus(
        tmp_path / "code_synth",
        examples=240,
        seed=42,
        validation_fraction=0.1,
    )
    assert manifest["mechanical_oracle_verified"] is True
    assert manifest["lexicon_violations"] == 0
    assert manifest["canonical_ast_overlap_count"] == 0
    assert manifest["total_archetypes"] >= 64
    assert not (
        set(manifest["train_archetypes"]) & set(manifest["validation_archetypes"])
    )
    assert manifest["uniqueness"]["unique_train_targets"] > 0
    assert manifest["uniqueness"]["unique_validation_targets"] > 0
    assert manifest["total_families"] >= 300
    assert manifest["records"]["train"] == 216
    assert manifest["records"]["validation"] == 24
    assert (
        manifest["mode_counts"].get("round0_baseline_delta", 0)
        + manifest["mode_counts"].get("markov_repair_with_attempt", 0)
    ) > 0
    assert manifest["mode_counts"].get("novel_synthesis", 0) > 0


def test_hidden_oracle_fails_closed_on_non_test_filenames_and_empty_oracles(
    tmp_path: Path,
) -> None:
    """B2 regression: non-test_* oracle filenames with assert False or 0 collected tests MUST fail closed."""
    repo = _make_transitive_repo(tmp_path)
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    good_body = (
        "def net_amount(base: float, pct: float) -> float:\n"
        '    """Compute net amount after bounded percentage reduction."""\n'
        "    if base < 0.0:\n"
        '        raise ValueError("base must be non-negative")\n'
        "    p = bound_pct(pct)\n"
        "    return round(base * (1.0 - p / 100.0), 2)"
    )
    handle = cb.payload_store.put(good_body)

    for bad_path, bad_src in (
        ("tests/check_hidden.py", "def test_always_fails():\n    assert False\n"),
        ("oracles/check_net.py", "assert False\n"),
        ("tests/oracle_net.py", "def check_uncollected():\n    assert False\n"),
        ("tests/empty_oracle.py", "X = 1\n"),
        (
            "tests/test_spoof_warning.py",
            (
                "import warnings\nimport pytest\n\n"
                "def test_spoof():\n"
                "    warnings.warn('1 passed')\n"
                "    pytest.skip('skipped')\n"
            ),
        ),
    ):
        passed, outcomes = verify_patch_with_hidden_oracles(
            cb,
            op="PROPOSE_PATCH",
            args=("src/mod/calc.py", "net_amount", handle),
            hidden_test_files={bad_path: bad_src},
        )
        assert passed is False, f"hidden oracle {bad_path!r} failed open!"
        hid = [o for o in outcomes if o.check == "hidden_oracle_pytest"]
        assert hid and all(not o.ok for o in hid)

    # Absolute oracle paths must be rejected loudly rather than stripped
    with pytest.raises(ValueError, match="safe relative .py path"):
        verify_patch_with_hidden_oracles(
            cb,
            op="PROPOSE_PATCH",
            args=("src/mod/calc.py", "net_amount", handle),
            hidden_test_files={"/tmp/evil_oracle.py": "def test_x(): assert True\n"},
        )


def test_in_repo_payload_store_refused_and_helper_files_excluded(
    tmp_path: Path,
) -> None:
    repo = materialize_seed_git_repo(
        {
            "src/app/__init__.py": "from app.core import core_val\n",
            "src/app/core.py": "def core_val() -> int:\n    return 1\n",
            "tests/corpus_fixtures.py": "from app.core import core_val\nVAL = core_val()\n",
            "tests/test_core.py": "from app.core import core_val\n\ndef test_core():\n    assert core_val() == 1\n",
        },
        tmp_path / "perf_repo",
    )
    # In-repo payload_store_dir MUST be refused loudly
    with pytest.raises(ValueError, match="outside repo_root"):
        CodeAirlockBackend(
            repo_root=repo,
            checks=("syntax",),
            allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
            payload_store_dir=repo / "patches",
        )

    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax",),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    # Non-test helper tests/corpus_fixtures.py MUST NOT be returned as a pytest test file
    discovered = cb.call("LIST_TESTS", ("src/app/core.py",))
    assert str(discovered) == "tests/test_core.py"
    # Second call (even on a brand-new temp checkout with identical content) hits cache cleanly
    repo2 = materialize_seed_git_repo(
        {
            "src/app/__init__.py": "from app.core import core_val\n",
            "src/app/core.py": "def core_val() -> int:\n    return 1\n",
            "tests/corpus_fixtures.py": "from app.core import core_val\nVAL = core_val()\n",
            "tests/test_core.py": "from app.core import core_val\n\ndef test_core():\n    assert core_val() == 1\n",
        },
        tmp_path / "perf_repo_clone",
    )
    assert cb.adapter.discover_tests(
        repo2, "src/app/core.py", visible_files=cb.visible_files()
    ) == ("tests/test_core.py",)
    assert len(cb.adapter._rev_graph_cache) == 1

    # Negative literal + parameter-permutation + BoolOp normalization catches swapped-arg duplicates (#972)
    from klab.corpus.code_synth_corpus import canonical_python_ast_digest

    f_neg_swapped = (
        "def margin_celsius(current_c: float, max_c: float) -> float:\n"
        "    if current_c < -273.15 or max_c < -273.15:\n"
        '        raise ValueError("below abs zero")\n'
        "    return round(max(0.0, max_c - current_c), 2)\n"
    )
    f_zero_orig = (
        "def remaining_headroom(limit_val: float, current_val: float) -> float:\n"
        "    if limit_val < 0.0 or current_val < 0.0:\n"
        '        raise ValueError("neg")\n'
        "    return round(max(0.0, limit_val - current_val), 2)\n"
    )
    assert canonical_python_ast_digest(f_neg_swapped) == canonical_python_ast_digest(
        f_zero_orig
    )


def test_code_synthesizer_baseline_feedback_and_2round_markov_repair(
    tmp_path: Path,
) -> None:
    """Round 0 receives baseline assertion delta; Rounds 1-2 stay strictly Markov and GC rejected patches."""
    repo = _make_transitive_repo(tmp_path)
    store_dir = tmp_path / "payload_store_2r"
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
        payload_store_dir=store_dir,
    )
    prompts_seen: list[str] = []

    def two_round_lobe4(prompt: str, k: int, round_idx: int) -> list[str]:
        prompts_seen.append(prompt)
        if round_idx == 0:
            # Round 0 MUST include baseline assertion delta from current buggy repo!
            assert "feedback CHECK_FAILED(" in prompt
            assert "120.0 == 80.0" in prompt
            assert "failed_attempt:" not in prompt
            return [
                format_code_synth_target(
                    "def net_amount(base: float, pct: float) -> float:\n"
                    "    return round(base * (1.0 + bound_pct(pct) / 50.0), 2)"
                )
            ]
        if round_idx == 1:
            # Round 1 receives ONLY the latest attempt + its delta (strictly Markov!)
            assert "failed_attempt:" in prompt
            assert "140.0 == 80.0" in prompt
            assert "120.0 == 80.0" not in prompt
            return [
                format_code_synth_target(
                    "def net_amount(base: float, pct: float) -> float:\n"
                    "    return round(base * (1.0 + bound_pct(pct) / 25.0), 2)"
                )
            ]
        # Round 2 sees Round 1's attempt & delta (not Round 0's -> zero transcript growth!)
        assert "failed_attempt:" in prompt
        assert "180.0 == 80.0" in prompt
        assert "140.0 == 80.0" not in prompt
        return [
            format_code_synth_target(
                "def net_amount(base: float, pct: float) -> float:\n"
                '    """Compute net amount after bounded percentage reduction."""\n'
                "    if base < 0.0:\n"
                '        raise ValueError("base must be non-negative")\n'
                "    p = bound_pct(pct)\n"
                "    return round(base * (1.0 - p / 100.0), 2)"
            )
        ]

    res = run_code_patch_synthesis(
        backend=cb,
        path="src/mod/calc.py",
        symbol="net_amount",
        user_prompt="Fix net_amount so percentage reduces base.",
        candidate_generator=two_round_lobe4,
        rerank_k=1,
        max_repair_rounds=2,
        include_baseline_feedback=True,
    )
    assert res.status == "PLAN_READY"
    assert res.round_index == 2
    assert res.rounds_used == 3
    assert len(prompts_seen) == 3
    # Rejected Round 0 and Round 1 handles are discarded; only the winning handle remains
    assert len(list(store_dir.glob("*.patch"))) == 1

    # Opting out of baseline feedback omits feedback CHECK_FAILED from Round 0
    seen_no_fb: list[str] = []

    def one_shot_ok(prompt: str, k: int, round_idx: int) -> list[str]:
        seen_no_fb.append(prompt)
        return [
            format_code_synth_target(
                "def net_amount(base: float, pct: float) -> float:\n"
                "    if base < 0.0:\n"
                '        raise ValueError("base must be non-negative")\n'
                "    return round(base * (1.0 - bound_pct(pct) / 100.0), 2)"
            )
        ]

    res_no_fb = run_code_patch_synthesis(
        backend=cb,
        path="src/mod/calc.py",
        symbol="net_amount",
        user_prompt="Fix net_amount.",
        candidate_generator=one_shot_ok,
        rerank_k=1,
        max_repair_rounds=0,
        include_baseline_feedback=False,
    )
    assert res_no_fb.status == "PLAN_READY"
    assert res_no_fb.round_index == 0
    assert "feedback CHECK_FAILED(" not in seen_no_fb[0]


def test_rung29_algo_factory_breadth_and_zero_ast_overlap(tmp_path: Path) -> None:
    import random

    from klab.corpus.code_synth_corpus import (
        HELD_OUT_CODE_ORACLE_SUITE,
        TRAIN_FAMILY_COUNT,
        compile_code_synth_corpus,
        generate_ast_mutants,
        verify_body_with_assertion_delta,
    )

    assert len(HELD_OUT_CODE_ORACLE_SUITE) == 10
    assert TRAIN_FAMILY_COUNT >= 300

    # AST mutation factory produces distinct failing mutants with concrete assertion deltas
    gold = (
        "def clamped_sum(vals: list[int], cap: int) -> int:\n"
        "    total = 0\n"
        "    for v in vals:\n"
        "        total += v\n"
        "    return cap if total > cap else total"
    )
    muts = generate_ast_mutants(gold, rng=random.Random(7), max_mutants=6)
    assert len(muts) >= 4
    tests = (
        "def test_clamped_sum() -> None:\n"
        "    assert clamped_sum([2, 3, 4], 7) == 7\n"
        "    assert clamped_sum([1, 2], 7) == 3\n"
    )
    failing_deltas = []
    for m in muts:
        ok, _raw, fb = verify_body_with_assertion_delta("", m, tests)
        if not ok and fb:
            failing_deltas.append(fb)
    assert failing_deltas and any("assert " in d for d in failing_deltas)

    # Full corpus compile check: >= 64 archetypes, >= 10 unseen val archetypes,
    # >= 300 unique train gold targets, >= 2,500 unique prompts, 0% canonical-AST overlap!
    manifest = compile_code_synth_corpus(
        tmp_path / "r29_corpus", examples=10000, seed=2901
    )
    assert manifest["total_archetypes"] >= 64
    assert len(manifest["validation_archetypes"]) >= 10
    assert manifest["canonical_ast_overlap_count"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["uniqueness"]["unique_train_targets"] >= 300
    assert manifest["uniqueness"]["unique_train_prompts"] >= 2500
    assert manifest["verified_ast_mutants_total"] >= 1000

    # Zero domain-vertical strings in code_synth_algos.py
    algo_src = (
        (
            Path(__file__).resolve().parent.parent
            / "src"
            / "klab"
            / "corpus"
            / "code_synth_algos.py"
        )
        .read_text(encoding="utf-8")
        .lower()
    )
    for word in (
        "chembl",
        "pubmed",
        "biotech",
        "lab-repo",
        "ops-deploy",
        "pricing.py",
        "discount_pct",
        "kybern-workshop",
        "darkmatter-zero",
    ):
        assert word not in algo_src, (
            f"forbidden domain string {word!r} in code_synth_algos.py"
        )

    # Confirm all 10 frozen HELD_OUT_CODE_ORACLE_SUITE gold fixes pass syntax+ruff+pytest
    # under CodeAirlockBackend's isolated core Ruff rules (E4,E7,E9,F) while buggy baselines fail.
    for sp in HELD_OUT_CODE_ORACLE_SUITE:
        pkg = Path(sp.module_path).parent.as_posix()
        repo = materialize_seed_git_repo(
            {
                f"{pkg}/__init__.py": "",
                sp.module_path: (
                    f"{sp.helper_source.rstrip()}\n\n{sp.fixed_body.rstrip()}\n"
                    if sp.helper_source.strip()
                    else sp.fixed_body.rstrip() + "\n"
                ),
                sp.test_path: sp.visible_test_source.rstrip() + "\n",
            },
            tmp_path / f"gold_{sp.task_id}",
        )
        cb = CodeAirlockBackend(
            repo_root=repo,
            checks=("syntax", "ruff", "pytest"),
            allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
        )
        chk = str(cb.call("RUN_CHECKS", (sp.module_path,)))
        assert chk.startswith("PASS:"), (
            f"gold fix failed airlock checks on {sp.task_id}: {chk}"
        )


def test_rung29_pr995_mutant_leakage_repair_labels_and_ruff_config(
    tmp_path: Path,
) -> None:
    """Regressions for #995: zero emitted AST leakage across seeds, valid synthetic repair labels,
    metadata-only pyproject.toml Ruff isolation, and default max_repair_rounds=1."""
    import ast as py_ast
    import inspect
    import json

    from klab.corpus.code_synth_corpus import (
        CODE_AIRLOCK_RESERVED_AST_DIGESTS,
        HELD_OUT_CODE_ORACLE_SUITE,
        canonical_python_ast_digest,
        compile_code_synth_corpus,
    )
    from klab.ir.code_airlock import strip_numbered_symbol_source
    from klab.ir.code_synthesizer import extract_fenced_patch_body

    # P2: default max_repair_rounds is 1 (callers can still pass 2 or 3 explicitly)
    sig = inspect.signature(run_code_patch_synthesis)
    assert sig.parameters["max_repair_rounds"].default == 1

    held_out_digests = {
        canonical_python_ast_digest(h.fixed_body) for h in HELD_OUT_CODE_ORACLE_SUITE
    }
    forbidden_digests = held_out_digests | CODE_AIRLOCK_RESERVED_AST_DIGESTS

    # B1 + NB1 + NB2: Check both seed=42 and seed=2902 (the exact seeds flagged on #995)
    for seed in (42, 2902):
        out_dir = tmp_path / f"corpus_s{seed}"
        manifest = compile_code_synth_corpus(out_dir, examples=600, seed=seed)
        assert manifest["canonical_ast_overlap_count"] == 0
        assert manifest["verified_baselines_total"] == manifest["total_families"]
        assert manifest["verified_ast_mutants_total"] >= 1000
        assert manifest["verified_ast_mutants_total"] < 1800

        split_digests: dict[str, set[str]] = {"train": set(), "validation": set()}
        for split in ("train", "validation"):
            rows = [
                json.loads(line)
                for line in (out_dir / f"code_synth.{split}.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            for row in rows:
                gold = extract_fenced_patch_body(row["target"])
                assert gold is not None
                split_digests[split].add(canonical_python_ast_digest(gold))

                prompt = row["prompt"]
                # Extract source: block (ends at tests:, failed_attempt:, feedback, or <|ingress|>)
                if "\nsource:\n" in prompt:
                    after_src = prompt.split("\nsource:\n", 1)[1]
                    for marker in (
                        "\ntests:\n",
                        "\nfailed_attempt:\n",
                        "\nfeedback ",
                        "\n<|ingress|>",
                    ):
                        after_src = after_src.split(marker, 1)[0]
                    src_body = strip_numbered_symbol_source(after_src).strip()
                    if src_body and src_body != "# new symbol":
                        src_tree = py_ast.parse(src_body)
                        for node in src_tree.body:
                            if isinstance(
                                node,
                                (
                                    py_ast.FunctionDef,
                                    py_ast.AsyncFunctionDef,
                                    py_ast.ClassDef,
                                ),
                            ):
                                split_digests[split].add(
                                    canonical_python_ast_digest(py_ast.unparse(node))
                                )

                # Extract failed_attempt: block and verify synthetic lint/syntax labels
                if "\nfailed_attempt:\n" in prompt:
                    after_fa = prompt.split("\nfailed_attempt:\n", 1)[1]
                    fa_body, rest = after_fa.split("\nfeedback ", 1)
                    fa_body = fa_body.strip()
                    fb_line = rest.splitlines()[0]
                    if "ruff: F841" in fb_line:
                        tree = py_ast.parse(fa_body)
                        # unused_tmp = 0 MUST be inside a function/method body, never class level
                        func_nodes = [
                            n
                            for n in py_ast.walk(tree)
                            if isinstance(
                                n, (py_ast.FunctionDef, py_ast.AsyncFunctionDef)
                            )
                        ]
                        assert any(
                            "unused_tmp = 0" in py_ast.unparse(fn) for fn in func_nodes
                        ), (
                            f"F841 unused_tmp not inside function on seed={seed}: {fa_body}"
                        )
                        for cls in [
                            n for n in tree.body if isinstance(n, py_ast.ClassDef)
                        ]:
                            for stmt in cls.body:
                                assert not (
                                    isinstance(stmt, py_ast.Assign)
                                    and any(
                                        isinstance(t, py_ast.Name)
                                        and t.id == "unused_tmp"
                                        for t in stmt.targets
                                    )
                                ), (
                                    f"F841 unused_tmp placed at class level on seed={seed}"
                                )
                        split_digests[split].add(canonical_python_ast_digest(fa_body))
                    elif "syntax:" in fb_line:
                        with pytest.raises(SyntaxError):
                            py_ast.parse(fa_body)
                    else:
                        try:
                            split_digests[split].add(
                                canonical_python_ast_digest(fa_body)
                            )
                        except SyntaxError:
                            pass

        assert not (split_digests["train"] & split_digests["validation"]), (
            f"train/val canonical-AST leakage on seed={seed}"
        )
        assert not (
            (split_digests["train"] | split_digests["validation"]) & forbidden_digests
        ), f"held-out/reserved canonical-AST leakage on seed={seed}"

    # NB4: Metadata-only pyproject.toml (no [tool.ruff]) still enforces isolated core Ruff (E4,E7,E9,F)
    meta_repo = materialize_seed_git_repo(
        {
            "pyproject.toml": ('[project]\nname = "demo-meta"\nversion = "0.1.0"\n'),
            "src/clamp.py": (
                "def cap_val(a: int, b: int) -> int:\n"
                "    if a > b:\n"
                "        a = b\n"
                "    return a\n"
            ),
            "tests/test_clamp.py": (
                "from clamp import cap_val\n\n"
                "def test_cap_val() -> None:\n"
                "    assert cap_val(9, 4) == 4\n"
            ),
        },
        tmp_path / "meta_pyproject_repo",
    )
    cb_meta = CodeAirlockBackend(
        repo_root=meta_repo,
        checks=("syntax", "ruff", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    chk_meta = str(cb_meta.call("RUN_CHECKS", ("src/clamp.py",)))
    assert chk_meta.startswith("PASS:"), (
        f"metadata-only pyproject.toml unexpectedly broke Ruff check: {chk_meta}"
    )


def test_code_synthesizer_preserves_head_on_long_diff_with_real_tokenizer_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1004 end-to-end telemetry in run_code_patch_synthesis when waymark_loaded exposes tokenizer + max_seq_len."""
    repo = _make_transitive_repo(tmp_path)
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    # Valid multi-line patch with many harmless local bindings to force a >4,000-char diff
    filler = "\n".join(f"    _pad_{i} = {i}" for i in range(180))
    long_valid_body = (
        "def net_amount(base: float, pct: float) -> float:\n"
        '    """Compute net amount after bounded percentage reduction."""\n'
        f"{filler}\n"
        "    if base < 0.0:\n"
        '        raise ValueError("base must be non-negative")\n'
        "    p = bound_pct(pct)\n"
        "    return round(base * (1.0 - p / 100.0), 2)"
    )

    class _MiniTok:
        class _Enc:
            def __init__(self, ids: list[int]) -> None:
                self.ids = ids

        def encode(self, text: str, add_special_tokens: bool = False) -> _Enc:
            return self._Enc(list(range(max(1, (len(text) + 3) // 4))))

    class _MiniModelCfg:
        max_seq_len = 180

    class _MiniCfg:
        model = _MiniModelCfg()

    class _MiniWaymark:
        tokenizer = _MiniTok()
        config = _MiniCfg()

    captured: list[str] = []

    def fake_score(
        _wm: object, prompts: list[str], **_kwargs: object
    ) -> list[dict[str, float]]:
        captured.extend(prompts)
        return [{"p_structural": 0.95, "p_accept": 0.91} for _ in prompts]

    monkeypatch.setattr("klab.probes.concordance.score_waymark_candidates", fake_score)
    res = run_code_patch_synthesis(
        backend=cb,
        path="src/mod/calc.py",
        symbol="net_amount",
        user_prompt="Fix net_amount so it subtracts bounded pct.",
        candidate_generator=lambda _p, _k, _r: [
            format_code_synth_target(long_valid_body)
        ],
        waymark_loaded=_MiniWaymark(),
        waymark_veto_threshold=0.05,
        waymark_temperature=1.0,
        include_diff_for_waymark=True,
        waymark_max_diff_chars=5000,
        rerank_k=1,
        max_repair_rounds=0,
    )
    assert res.status == "PLAN_READY"
    assert len(captured) == 1
    assert captured[0].startswith("<|schema|>\n")
    assert "<|ingress|>\nPatch symbol net_amount in src/mod/calc.py" in captured[0]
    assert captured[0].endswith("\n<|gate|>")
    assert "[diff truncated]" in captured[0]
    assert res.passing_candidates[0].diff_truncated is True
    assert res.passing_candidates[0].waymark_prompt_tokens is not None
    assert res.passing_candidates[0].waymark_prompt_tokens <= 180
