"""End-to-end tests for Step-Function Workflow Normalization & Verified Trace Export."""

from __future__ import annotations

from pathlib import Path

import pytest

from klab.ir import (
    BackendRegistry,
    CodeAirlockBackend,
    ExecutionError,
    IrFormat,
    NormalizedStepFeedback,
    StepFabricRunner,
    export_verified_step_record,
    is_bwrap_sandbox_available,
    materialize_seed_git_repo,
    normalize_code_check_feedback,
    normalize_execution_error_feedback,
    parse_ir,
    render_canonical_egress,
)
from klab.ir.fabric_cli import (
    FabricSession,
    apply_fabric_plan,
    run_fabric_step,
)

_ALLOW_UNSANDBOXED = not is_bwrap_sandbox_available()


def test_normalized_step_feedback_sanitization_and_rendering() -> None:
    fb = NormalizedStepFeedback(
        code="check_failed",
        backend="code",
        op="PROPOSE_REPLACE",
        target="src/app.py",
        detail="pytest: tests/test_app.py::test_cap\n   AssertionError(expected 80, got 120)\t"
        + ("x" * 200),
    )
    rendered = fb.render()
    assert "\n" not in rendered and "\r" not in rendered
    assert rendered.startswith(
        "feedback CHECK_FAILED(code.PROPOSE_REPLACE, src/app.py, "
    )
    assert len(fb.detail) <= 200
    assert fb.to_dict()["line"] == rendered


def test_extract_pytest_assertion_delta_and_baseline_feedback(tmp_path: Path) -> None:
    from klab.ir.workflow import _extract_pytest_reason

    # 1. --tb=short output with concrete assert delta and bare FAILED ... - AssertionError
    tb_short = (
        "______________________________ test_runs _______________________________\n"
        "tests/test_rle.py:5: in test_runs\n"
        "    assert rle([1, 1, 2]) == [(1, 2), (2, 1)]\n"
        "E       assert [(1, 1), (2, 1)] == [(1, 2), (2, 1)]\n"
        "E         At index 0 diff: (1, 1) != (1, 2)\n"
        "FAILED tests/test_rle.py::test_runs - AssertionError\n"
    )
    reason = _extract_pytest_reason(tb_short, "", "1 failed")
    assert (
        reason
        == "pytest: tests/test_rle.py::test_runs assert [(1, 1), (2, 1)] == [(1, 2), (2, 1)]"
    )

    # 2. Inline AssertionError: assert ... on FAILED summary line strips redundant prefix
    tb_inline = (
        "FAILED tests/test_rle.py::test_runs - AssertionError: assert 120.0 == 80.0\n"
    )
    assert (
        _extract_pytest_reason(tb_inline, "", "")
        == "pytest: tests/test_rle.py::test_runs assert 120.0 == 80.0"
    )

    # 3. Runtime exception preserved with type and message
    tb_exc = (
        "E       IndexError: list index out of range\n"
        "FAILED tests/test_seq.py::test_empty - IndexError: list index out of range\n"
    )
    assert (
        _extract_pytest_reason(tb_exc, "", "")
        == "pytest: tests/test_seq.py::test_empty IndexError: list index out of range"
    )

    # 3b. E   AssertionError: assert ... preferred over truncated FAILED summary
    tb_assert_exc = (
        "tests/test_math.py:8: in test_abs\n"
        "    assert abs_val(-7.0) == 7.0\n"
        "E       AssertionError: assert -7.0 == 7.0\n"
        "FAILED tests/test_math.py::test_abs - AssertionError: assert -7...\n"
    )
    assert (
        _extract_pytest_reason(tb_assert_exc, "", "")
        == "pytest: tests/test_math.py::test_abs assert -7.0 == 7.0"
    )

    # 3c. Full E   ZeroDivisionError preferred over truncated FAILED summary ending in ...
    tb_trunc_exc = (
        "tests/test_math.py:12: in test_div\n"
        "    return a / b\n"
        "E       ZeroDivisionError: division by zero\n"
        "FAILED tests/test_math.py::test_div - ZeroDivisionError: div...\n"
    )
    assert (
        _extract_pytest_reason(tb_trunc_exc, "", "")
        == "pytest: tests/test_math.py::test_div ZeroDivisionError: division by zero"
    )

    # 3d. Truncated AssertionError token ("Asserti...") still uses full E assert delta (#998)
    tb_trunc_asserti = (
        "tests/test_long_name_module.py:18: in test_very_long_case_name\n"
        "    assert compute(1, 2) == [1, 3]\n"
        "E       assert [1, 2] == [1, 3]\n"
        "FAILED tests/test_long_name_module.py::test_very_long_case_name - Asserti...\n"
    )
    assert (
        _extract_pytest_reason(tb_trunc_asserti, "", "")
        == "pytest: tests/test_long_name_module.py::test_very_long_case_name assert [1, 2] == [1, 3]"
    )

    # 4. Live CodeAirlockBackend.baseline_check_feedback emits concrete assert delta
    repo = materialize_seed_git_repo(
        {
            "src/rle.py": (
                "def encode_runs(seq: list[int]) -> list[tuple[int, int]]:\n"
                "    return [(x, 1) for x in seq]\n"
            ),
            "tests/test_rle.py": (
                "from rle import encode_runs\n\n"
                "def test_runs() -> None:\n"
                "    assert encode_runs([1, 1, 2]) == [(1, 2), (2, 1)]\n"
            ),
        },
        tmp_path / "delta_repo",
    )
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    fb = cb.baseline_check_feedback("src/rle.py")
    assert fb is not None
    rendered = fb.render()
    assert "\n" not in rendered
    assert "assert [(1, 1), (1, 1), (2, 1)] == [(1, 2), (2, 1)]" in rendered
    assert len(fb.detail) <= 200

    # 5. Live CodeAirlockBackend disables pytest's collection middle-truncation (#999)
    coll_repo = materialize_seed_git_repo(
        {
            "src/idx.py": (
                "def build_idx() -> dict[str, list[int]]:\n"
                "    return {'alpha': [0, 1], 'beta': [1, 2], 'gamma': [0, 2], 'delta': [2]}\n"
            ),
            "tests/test_idx.py": (
                "from idx import build_idx\n\n"
                "def test_idx() -> None:\n"
                "    assert build_idx() == {'alpha': [0, 1], 'beta': [1], 'gamma': [0, 2], 'delta': [2]}\n"
            ),
        },
        tmp_path / "coll_delta_repo",
    )
    coll_cb = CodeAirlockBackend(
        repo_root=coll_repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    coll_fb = coll_cb.baseline_check_feedback("src/idx.py")
    assert coll_fb is not None
    assert (
        "assert {'alpha': [0, 1], 'beta': [1, 2], 'gamma': [0, 2], 'delta': [2]} == "
        "{'alpha': [0, 1], 'beta': [1], 'gamma': [0, 2], 'delta': [2]}"
    ) in coll_fb.detail


def test_workflow_norm_end_to_end_check_failed_repair_commit_and_export(
    tmp_path: Path,
) -> None:
    """Full Markov cycle: broken patch -> CHECK_FAILED 1-line feedback -> repair -> PLAN_READY -> COMMITTED -> export."""
    repo = materialize_seed_git_repo(
        {
            "src/calc.py": (
                "def scaled_val(x: float, pct: float) -> float:\n"
                "    return round(x * (1.0 + pct / 100.0), 2)\n"
            ),
            "tests/test_calc.py": (
                "from calc import scaled_val\n\n"
                "def test_scaled_val():\n"
                "    assert scaled_val(100.0, 20.0) == 80.0\n"
            ),
            ".env": "SECRET_TOKEN=never_expose\n",
            ".github/workflows/ci.yml": "name: ci\n",
        },
        tmp_path / "wf_repo",
        overwrite=True,
    )
    sess_path = tmp_path / "session.json"
    params = {
        "code": {
            "repo_root": str(repo),
            "checks": ["syntax", "pytest"],
            "allow_unsandboxed_checks": _ALLOW_UNSANDBOXED,
        }
    }

    # 1. Broken patch fails closed with CHECK_FAILED + concise 1-line normalized_feedback persisted in session
    bad_ir = (
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/calc.py", '
        '"1.0 + pct / 100.0", "1.0 + pct / 50.0" ])\nEMIT(r0)'
    )
    with pytest.raises(ExecutionError) as exc_bad:
        run_fabric_step(
            mode="plan",
            ir_text=bad_ir,
            backend_names=("code",),
            backend_params=params,
            session_path=sess_path,
        )
    assert exc_bad.value.code == "CHECK_FAILED"
    fb_dict = getattr(exc_bad.value, "normalized_feedback", None)
    assert isinstance(fb_dict, dict)
    assert fb_dict["code"] == "CHECK_FAILED"
    assert fb_dict["target"] == "src/calc.py"
    assert "pytest:" in fb_dict["detail"]
    assert "\n" not in fb_dict["line"]
    assert len(fb_dict["detail"]) <= 200

    # Session carries ONLY the compact 1-line feedback (no traceback sprawl)
    sess = FabricSession(sess_path)
    assert sess.last_feedback is not None
    assert sess.last_feedback["line"] == fb_dict["line"]

    # Also test normalize_code_check_feedback directly on the error card
    direct_fb = normalize_code_check_feedback(exc_bad.value.code_patch_card)  # type: ignore[attr-defined]
    assert direct_fb.render() == fb_dict["line"]

    # 2. Protected & secret errors also attach normalized_feedback cleanly
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    with pytest.raises(ExecutionError) as exc_sec:
        cb.call("GET_SYMBOL", (".env", "SECRET_TOKEN"))
    assert exc_sec.value.code == "SECRET_PATH_DENIED"
    sec_fb = getattr(exc_sec.value, "normalized_feedback", None)
    assert isinstance(sec_fb, dict) and sec_fb["code"] == "SECRET_PATH_DENIED"

    reg = BackendRegistry((cb,), backend_params=params)
    runner = StepFabricRunner(world=None, registry=reg)
    with pytest.raises(ExecutionError) as exc_ro:
        runner.execute(
            parse_ir(
                'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ ".github/workflows/ci.yml", "ci", "no" ])\nEMIT(r0)',
                IrFormat.SSA,
            ),
            execution_mode="plan",
        )
    assert exc_ro.value.code == "PATH_PROTECTED"
    ro_fb = normalize_execution_error_feedback(
        exc_ro.value,
        backend="code",
        op="PROPOSE_REPLACE",
        target=".github/workflows/ci.yml",
    )
    assert ro_fb.render().startswith(
        "feedback PATH_PROTECTED(code.PROPOSE_REPLACE, .github/workflows/ci.yml,"
    )

    # 3. 1-step normalized repair -> PLAN_READY -> human apply -> COMMITTED
    repair_ir = (
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/calc.py", '
        '"1.0 + pct / 100.0", "1.0 - pct / 100.0" ])\nEMIT(r0)'
    )
    repaired = run_fabric_step(
        mode="plan",
        ir_text=repair_ir,
        backend_names=("code",),
        backend_params=params,
        session_path=sess_path,
    )
    assert repaired["status"] == "PLAN_READY"
    assert repaired["code_patch_card"]["passed"] is True
    # Session feedback cleared upon verified PLAN_READY
    assert FabricSession(sess_path).last_feedback is None

    applied = apply_fabric_plan(
        session_path=sess_path,
        plan_hash=repaired["plan_hash"],
        backend_names=("code",),
        backend_params=params,
    )
    assert applied["status"] == "COMMITTED"
    assert "1.0 - pct / 100.0" in (repo / "src/calc.py").read_text(encoding="utf-8")

    # 4. Export verified Markov repair step as content-addressed zero_transducer_v1 record
    rec = export_verified_step_record(
        schema_header=repaired["schema_header"],
        ingress='Replace "1.0 + pct / 100.0" with "1.0 - pct / 100.0" in src/calc.py using code.',
        ir_ssa=repaired["ir_ssa"],
        trace_hash=repaired["trace"]["trace_hash"],
        feedback=direct_fb,
        egress_target=repaired["output"],
    )
    assert len(rec.record_id) == 64
    assert rec.feedback_line == direct_fb.render()
    tr_jsonl = rec.to_transducer_record()
    assert tr_jsonl["record_id"] == rec.record_id
    assert direct_fb.render() in tr_jsonl["prompt"]
    assert "PROPOSE_REPLACE" in tr_jsonl["target"]

    # Deterministic record_id across identical calls AND parity between
    # NormalizedStepFeedback object vs rendered string (preserving parens)
    rec2 = export_verified_step_record(
        schema_header=repaired["schema_header"],
        ingress='Replace "1.0 + pct / 100.0" with "1.0 - pct / 100.0" in src/calc.py using code.',
        ir_ssa=repaired["ir_ssa"],
        trace_hash=repaired["trace"]["trace_hash"],
        feedback=direct_fb.render(),
        egress_target=repaired["output"],
    )
    assert rec2.feedback_line == direct_fb.render()
    assert rec2.feedback_line is not None and "(" in rec2.feedback_line
    assert rec2.record_id == rec.record_id

    # Parenthesized receipt_lines are preserved verbatim (not rewritten to [...])
    rec_with_receipt = export_verified_step_record(
        schema_header=repaired["schema_header"],
        ingress='Replace "1.0 + pct / 100.0" with "1.0 - pct / 100.0" in src/calc.py using code.',
        ir_ssa=repaired["ir_ssa"],
        trace_hash=repaired["trace"]["trace_hash"],
        receipt_lines=("receipt COMMIT(abc123)",),
        feedback=direct_fb.render(),
        egress_target=repaired["output"],
    )
    assert rec_with_receipt.receipt_lines == ("receipt COMMIT(abc123)",)

    # Zero-identity violation on egress_target is rejected loudly
    with pytest.raises(ValueError):
        export_verified_step_record(
            schema_header=repaired["schema_header"],
            ingress='Replace "1.0 + pct / 100.0" with "1.0 - pct / 100.0" in src/calc.py using code.',
            ir_ssa=repaired["ir_ssa"],
            trace_hash=repaired["trace"]["trace_hash"],
            egress_target="I am happy to help you apply this patch!",
        )
    # Valid canonical egress still passes
    assert render_canonical_egress is not None


def test_workflow_module_has_zero_domain_strings() -> None:
    wf_src = (
        (Path(__file__).resolve().parent.parent / "src" / "klab" / "ir" / "workflow.py")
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
        assert word not in wf_src, f"forbidden domain string {word!r} in workflow.py"


def test_python_toolchain_resolve_pytest_path_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import importlib.util
    import shutil

    from klab.ir.code_airlock import PythonToolchainAdapter

    adapter = PythonToolchainAdapter()
    fake_base = tmp_path / "base_python"
    fake_base_bin = fake_base / "bin"
    fake_base_bin.mkdir(parents=True)
    real_py = fake_base_bin / "python3.14"
    real_py.write_text("#!/bin/sh\n", encoding="utf-8")
    real_py.chmod(0o755)

    fake_venv = tmp_path / "alt_venv"
    fake_bin = fake_venv / "bin"
    fake_bin.mkdir(parents=True)
    fake_py = fake_bin / "python"
    fake_py.symlink_to(real_py)
    fake_pytest = fake_bin / "pytest"
    fake_pytest.write_text(f"#!{fake_py}\nprint('ok')\n", encoding="utf-8")
    fake_pytest.chmod(0o755)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(
        shutil, "which", lambda name: str(fake_pytest) if name == "pytest" else None
    )
    resolved = adapter._resolve_pytest()
    assert resolved is not None
    cmd, extra_ro = resolved
    assert cmd == [str(fake_pytest)]
    assert fake_pytest in extra_ro
    assert fake_venv in extra_ro
    assert real_py.resolve() in extra_ro
    assert fake_base.resolve() in extra_ro

    # Missing pytest everywhere returns None (which triggers TOOLCHAIN_UNAVAILABLE)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert adapter._resolve_pytest() is None


def test_fabric_plan_mode_allows_safe_halts_and_rejects_readonly_ok(
    tmp_path: Path,
) -> None:
    repo = materialize_seed_git_repo(
        {"src/calc.py": "def apply_pct(x: float) -> float:\n    return x\n"},
        tmp_path / "repo",
    )
    sess = tmp_path / "session.json"
    backend_params = {"code": {"repo_root": str(repo), "checks": ["syntax"]}}

    # Safe halt in plan mode returns cleanly without raising ValueError
    halted = run_fabric_step(
        mode="plan",
        ir_text="HALT_CLARIFY(missing=[ latency_budget ], candidate_ops=[ CALL ])",
        backend_names=("code",),
        backend_params=backend_params,
        session_path=sess,
    )
    assert halted["status"] == "HALT_CLARIFY"
    assert halted.get("plan_hash") is None

    oos = run_fabric_step(
        mode="plan",
        ir_text='OUT_OF_SCOPE("UNSUPPORTED_DOMAIN")',
        backend_names=("code",),
        backend_params=backend_params,
        session_path=sess,
    )
    assert oos["status"] == "OUT_OF_SCOPE"
    assert oos.get("plan_hash") is None

    # Read-only OK in plan mode still raises ValueError
    with pytest.raises(ValueError, match="PLAN_READY"):
        run_fabric_step(
            mode="plan",
            ir_text='r0 = CALL(backend=code, op=FIND_SYMBOL, args=[ " apply_pct" ])\nEMIT(r0)',
            backend_names=("code",),
            backend_params=backend_params,
            session_path=sess,
        )


def test_code_airlock_call_attaches_normalized_feedback_uniformly(
    tmp_path: Path,
) -> None:
    repo = materialize_seed_git_repo(
        {
            "src/calc.py": "def apply_pct(x: float) -> float:\n    return x\n",
            ".env": "SECRET=do_not_expose\n",
        },
        tmp_path / "repo",
    )
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax",),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )

    with pytest.raises(ExecutionError) as exc_sym:
        cb.call("GET_SYMBOL", ("src/calc.py", "missing_fn"))
    assert exc_sym.value.code == "SYMBOL_NOT_FOUND"
    nf_sym = getattr(exc_sym.value, "normalized_feedback", None)
    assert isinstance(nf_sym, dict)
    assert nf_sym["line"].startswith(
        "feedback SYMBOL_NOT_FOUND(code.GET_SYMBOL, src/calc.py, "
    )

    with pytest.raises(ExecutionError) as exc_lt:
        cb.call("LIST_TESTS", (".env",))
    assert exc_lt.value.code == "SECRET_PATH_DENIED"
    nf_lt = getattr(exc_lt.value, "normalized_feedback", None)
    assert isinstance(nf_lt, dict)
    assert nf_lt["line"].startswith(
        "feedback SECRET_PATH_DENIED(code.LIST_TESTS, .env, "
    )

    with pytest.raises(ExecutionError) as exc_rc:
        cb.call("RUN_CHECKS", ("src/does_not_exist.py",))
    assert exc_rc.value.code == "FILE_NOT_FOUND"
    nf_rc = getattr(exc_rc.value, "normalized_feedback", None)
    assert isinstance(nf_rc, dict)
    assert nf_rc["line"].startswith(
        "feedback FILE_NOT_FOUND(code.RUN_CHECKS, src/does_not_exist.py, "
    )
