"""Comprehensive security and correctness tests for CodeAirlockBackend & PythonToolchainAdapter."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from klab.ir import (
    BackendRegistry,
    CodeAirlockBackend,
    ExecutionError,
    IrFormat,
    MacroStore,
    PythonToolchainAdapter,
    StepFabricRunner,
    build_toolchain,
    discover_backends,
    discover_toolchains,
    is_bwrap_sandbox_available,
    load_pack,
    materialize_seed_git_repo,
    parse_ir,
    validate_pack,
)
from klab.ir.fabric_cli import apply_fabric_plan, run_fabric_selftest, run_fabric_step
from klab.ir.foraging import ForagingRunner, ProbeQuery
from klab.ir.web_server import FabricWebState

# On Linux hosts with unprivileged userns/bubblewrap, every test runs inside the real bwrap
# OS sandbox (allow_unsandboxed_checks=False). On restricted CI containers/macOS without bwrap,
# non-sandbox tests opt in explicitly while dedicated tests assert fail-closed SANDBOX_UNAVAILABLE.
_ALLOW_UNSANDBOXED = not is_bwrap_sandbox_available()


def _code_params(
    repo: Path, checks: list[str] | None = None, **extra: object
) -> dict[str, dict[str, object]]:
    cfg: dict[str, object] = {
        "repo_root": str(repo),
        "checks": checks or ["syntax", "pytest"],
        "allow_unsandboxed_checks": _ALLOW_UNSANDBOXED,
    }
    cfg.update(extra)
    return {"code": cfg}


_SEED_REPO_FILES: dict[str, str] = {
    "src/sample/__init__.py": "",
    "src/sample/math_ops.py": (
        "def clamp_percent(value: float) -> float:\n"
        '    """Clamp a ratio percentage into [0.0, 100.0]."""\n'
        "    if value < 0.0:\n"
        "        return 0.0\n"
        "    if value > 90.0:\n"
        "        return 90.0\n"
        "    return value\n\n\n"
        "def repeated_tag(x: int) -> int:\n"
        "    val = x + 1\n"
        "    val = x + 1\n"
        "    return val\n\n\n"
        "class Scale:\n"
        "    def double(self, n: int) -> int:\n"
        "        return n * 3\n"
    ),
    "tests/test_math_ops.py": (
        "from sample.math_ops import Scale, clamp_percent\n\n\n"
        "def test_clamp_upper_bound() -> None:\n"
        "    assert clamp_percent(120.0) == 100.0\n"
        "    assert clamp_percent(95.0) == 95.0\n\n\n"
        "def test_clamp_lower_bound() -> None:\n"
        "    assert clamp_percent(-5.0) == 0.0\n\n\n"
        "def test_scale_double() -> None:\n"
        "    assert Scale().double(4) == 8\n"
    ),
    ".github/workflows/ci.yml": "name: ci\non: [push]\n",
    ".env": "API_TOKEN=top_secret_value_12345\n",
    "certs/private.key": "-----BEGIN PRIVATE KEY-----\nSECRET\n",
}


def _git_output(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _make_repo(tmp_path: Path, name: str = "repo") -> Path:
    return materialize_seed_git_repo(_SEED_REPO_FILES, tmp_path / name, overwrite=True)


def test_toolchain_discovery_and_readonly_ops(tmp_path: Path) -> None:
    """Test 1: FIND_SYMBOL, GET_SYMBOL, LIST_TESTS, RUN_CHECKS on a real git repo."""
    assert "python" in discover_toolchains()
    assert isinstance(build_toolchain("python"), PythonToolchainAdapter)
    assert "code" in discover_backends()

    repo = _make_repo(tmp_path)
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )

    found = str(cb.call("FIND_SYMBOL", ("clamp_percent",)))
    assert "src/sample/math_ops.py" in found
    assert "clamp_percent" in found

    body = str(cb.call("GET_SYMBOL", ("src/sample/math_ops.py", "clamp_percent")))
    assert "def clamp_percent" in body
    assert "90.0" in body

    method_body = str(cb.call("GET_SYMBOL", ("src/sample/math_ops.py", "Scale.double")))
    assert "return n * 3" in method_body

    tests = str(cb.call("LIST_TESTS", ("src/sample/math_ops.py",)))
    assert "tests/test_math_ops.py" in tests

    # Initially tests fail because clamp_percent clamps at 90.0 and Scale.double uses * 3.
    chk = str(cb.call("RUN_CHECKS", ("src/sample/math_ops.py",)))
    assert chk.startswith("FAIL:")
    assert "syntax=PASS" in chk
    assert "pytest=FAIL" in chk
    # Worktree list remains clean (only the main repo).
    assert (
        len(_git_output(repo, "worktree", "list", "--porcelain").split("worktree ")) - 1
        == 1
    )


def test_mutating_ops_refused_in_run_mode(tmp_path: Path) -> None:
    """Test 2: PROPOSE_REPLACE and PROPOSE_PATCH are refused in run mode before dispatch."""
    repo = _make_repo(tmp_path)
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    reg = BackendRegistry((cb,), backend_params={"code": {"repo_root": str(repo)}})
    runner = StepFabricRunner(world=None, registry=reg)

    for ir_txt in (
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/sample/math_ops.py", "90.0", "100.0" ])\nEMIT(r0)',
        'r0 = CALL(backend=code, op=PROPOSE_PATCH, args=[ "src/sample/math_ops.py", "Scale.double", "def double(self, n: int) -> int:\\n    return n * 2" ])\nEMIT(r0)',
    ):
        prog = parse_ir(ir_txt, IrFormat.SSA)
        with pytest.raises(ExecutionError) as exc_info:
            runner.execute(prog, execution_mode="run")
        assert exc_info.value.code == "MUTATING_OP_REQUIRES_PLAN"
    assert _git_output(repo, "status", "--porcelain") == ""


def test_plan_ready_leaves_live_repo_untouched_and_apply_commits(
    tmp_path: Path,
) -> None:
    """Test 3: Passing plan -> PLAN_READY (live repo untouched, worktree cleaned) -> apply -> COMMITTED."""
    # Start with a repo where only Scale.double has a bug (clamp_percent already passes).
    files = dict(_SEED_REPO_FILES)
    files["src/sample/math_ops.py"] = files["src/sample/math_ops.py"].replace(
        "90.0", "100.0"
    )
    repo = materialize_seed_git_repo(files, tmp_path / "repo_ok", overwrite=True)

    sess = tmp_path / "session.json"
    params = _code_params(repo, ["syntax", "pytest"])
    plan_ir = (
        'r0 = CALL(backend=code, op=PROPOSE_PATCH, args=[ "src/sample/math_ops.py", "Scale.double", '
        '"def double(self, n: int) -> int:\\n    return n * 2" ])\nEMIT(r0)'
    )
    res = run_fabric_step(
        mode="plan",
        ir_text=plan_ir,
        backend_names=("code",),
        backend_params=params,
        session_path=sess,
    )
    assert res["status"] == "PLAN_READY"
    assert res["plan_hash"]
    assert res["code_patch_card"]["passed"] is True
    assert "-        return n * 3" in res["code_patch_card"]["unified_diff"]
    assert "+        return n * 2" in res["code_patch_card"]["unified_diff"]

    # Live repo MUST be 100% untouched after plan, and no stale worktrees remain!
    assert _git_output(repo, "status", "--porcelain") == ""
    assert "return n * 3" in (repo / "src/sample/math_ops.py").read_text(
        encoding="utf-8"
    )
    assert (
        len(_git_output(repo, "worktree", "list", "--porcelain").split("worktree ")) - 1
        == 1
    )

    # Explicit apply commits atomically and tests now pass!
    applied = apply_fabric_plan(
        session_path=sess,
        plan_hash=res["plan_hash"],
        backend_names=("code",),
        backend_params=params,
    )
    assert applied["status"] == "COMMITTED"
    assert "return n * 2" in (repo / "src/sample/math_ops.py").read_text(
        encoding="utf-8"
    )
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    # Re-run checks against live updated file by committing or verifying syntax + pytest directly
    chk_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(repo),
        env={**os.environ, "PYTHONPATH": str(repo / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_proc.returncode == 0, chk_proc.stdout + chk_proc.stderr
    assert cb.call("GET_SYMBOL", ("src/sample/math_ops.py", "Scale.double")).endswith(
        "return n * 2"
    )


def test_broken_patch_fails_closed_with_check_failed(tmp_path: Path) -> None:
    """Test 4: Syntax error, ruff violation, and failing pytest all fail with CHECK_FAILED."""
    files = dict(_SEED_REPO_FILES)
    files["src/sample/math_ops.py"] = files["src/sample/math_ops.py"].replace(
        "90.0", "100.0"
    )
    repo = materialize_seed_git_repo(files, tmp_path / "repo_bad", overwrite=True)

    # 4a. Syntax error
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    reg = BackendRegistry((cb,), backend_params={"code": {"repo_root": str(repo)}})
    runner = StepFabricRunner(world=None, registry=reg)
    bad_syntax = parse_ir(
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/sample/math_ops.py", "return n * 3", "return n * (" ])\nEMIT(r0)',
        IrFormat.SSA,
    )
    with pytest.raises(ExecutionError) as exc_syn:
        runner.execute(bad_syntax, execution_mode="plan")
    assert exc_syn.value.code == "CHECK_FAILED"
    assert cb.last_patch_card is not None and cb.last_patch_card.passed is False
    assert _git_output(repo, "status", "--porcelain") == ""

    # 4b. Failing pytest (wrong return value)
    bad_test = parse_ir(
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/sample/math_ops.py", "return n * 3", "return n * 5" ])\nEMIT(r0)',
        IrFormat.SSA,
    )
    with pytest.raises(ExecutionError) as exc_tst:
        runner.execute(bad_test, execution_mode="plan")
    assert exc_tst.value.code == "CHECK_FAILED"
    assert _git_output(repo, "status", "--porcelain") == ""

    # 4c. Ruff violation (unused import)
    cb_ruff = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "ruff", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    reg_ruff = BackendRegistry(
        (cb_ruff,), backend_params={"code": {"repo_root": str(repo)}}
    )
    runner_ruff = StepFabricRunner(world=None, registry=reg_ruff)
    bad_ruff = parse_ir(
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/sample/math_ops.py", "return n * 3", "import os\\n        return n * 2" ])\nEMIT(r0)',
        IrFormat.SSA,
    )
    with pytest.raises(ExecutionError) as exc_ruff:
        runner_ruff.execute(bad_ruff, execution_mode="plan")
    assert exc_ruff.value.code == "CHECK_FAILED"
    assert any(c.check == "ruff" and not c.ok for c in cb_ruff.last_patch_card.checks)  # type: ignore[union-attr]
    assert _git_output(repo, "status", "--porcelain") == ""
    assert (
        len(_git_output(repo, "worktree", "list", "--porcelain").split("worktree ")) - 1
        == 1
    )


def test_stale_plan_on_concurrent_edit_and_head_advance(tmp_path: Path) -> None:
    """Test 5: STALE_PLAN on (a) concurrent file edit and (b) advancing git HEAD."""
    files = dict(_SEED_REPO_FILES)
    files["src/sample/math_ops.py"] = files["src/sample/math_ops.py"].replace(
        "90.0", "100.0"
    )
    repo_a = materialize_seed_git_repo(files, tmp_path / "repo_a", overwrite=True)
    repo_b = materialize_seed_git_repo(files, tmp_path / "repo_b", overwrite=True)

    # 5a. Concurrent edit to target file between plan and apply
    sess_a = tmp_path / "sess_a.json"
    params_a = _code_params(repo_a, ["syntax", "pytest"])
    plan_ir = 'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/sample/math_ops.py", "return n * 3", "return n * 2" ])\nEMIT(r0)'
    res_a = run_fabric_step(
        mode="plan",
        ir_text=plan_ir,
        backend_names=("code",),
        backend_params=params_a,
        session_path=sess_a,
    )
    target_a = repo_a / "src/sample/math_ops.py"
    mutated_text = target_a.read_text(encoding="utf-8") + "# concurrent touch\n"
    target_a.write_text(mutated_text, encoding="utf-8")

    with pytest.raises(ExecutionError) as exc_a:
        apply_fabric_plan(
            session_path=sess_a,
            plan_hash=res_a["plan_hash"],
            backend_names=("code",),
            backend_params=params_a,
        )
    assert exc_a.value.code == "STALE_PLAN"
    assert target_a.read_text(encoding="utf-8") == mutated_text

    # 5b. Advancing git HEAD (even touching an unrelated file) invalidates plan with STALE_PLAN
    sess_b = tmp_path / "sess_b.json"
    params_b = _code_params(repo_b, ["syntax", "pytest"])
    res_b = run_fabric_step(
        mode="plan",
        ir_text=plan_ir,
        backend_names=("code",),
        backend_params=params_b,
        session_path=sess_b,
    )
    (repo_b / "README.txt").write_text("new commit\n", encoding="utf-8")
    _git_output(repo_b, "add", "README.txt")
    _git_output(repo_b, "commit", "-m", "advance head")

    before_b = (repo_b / "src/sample/math_ops.py").read_text(encoding="utf-8")
    with pytest.raises(ExecutionError) as exc_b:
        apply_fabric_plan(
            session_path=sess_b,
            plan_hash=res_b["plan_hash"],
            backend_names=("code",),
            backend_params=params_b,
        )
    assert exc_b.value.code == "STALE_PLAN"
    assert (repo_b / "src/sample/math_ops.py").read_text(encoding="utf-8") == before_b


def test_world_mismatch_on_retargeted_repo_or_policy(tmp_path: Path) -> None:
    """Test 6: WORLD_MISMATCH when retargeting repo_root or altering read_only_globs."""
    files = dict(_SEED_REPO_FILES)
    files["src/sample/math_ops.py"] = files["src/sample/math_ops.py"].replace(
        "90.0", "100.0"
    )
    repo_1 = materialize_seed_git_repo(files, tmp_path / "repo_1", overwrite=True)
    repo_2 = materialize_seed_git_repo(files, tmp_path / "repo_2", overwrite=True)

    sess = tmp_path / "sess_wm.json"
    params_1 = _code_params(repo_1, ["syntax", "pytest"])
    plan_ir = 'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/sample/math_ops.py", "return n * 3", "return n * 2" ])\nEMIT(r0)'
    res = run_fabric_step(
        mode="plan",
        ir_text=plan_ir,
        backend_names=("code",),
        backend_params=params_1,
        session_path=sess,
    )

    # Retargeting repo_1 -> repo_2 must fail with WORLD_MISMATCH
    with pytest.raises(ExecutionError) as exc_retarget:
        apply_fabric_plan(
            session_path=sess,
            plan_hash=res["plan_hash"],
            backend_names=("code",),
            backend_params=_code_params(repo_2, ["syntax", "pytest"]),
        )
    assert exc_retarget.value.code == "WORLD_MISMATCH"
    assert "return n * 3" in (repo_2 / "src/sample/math_ops.py").read_text(
        encoding="utf-8"
    )

    # Altering read_only_globs between plan and apply must also fail with WORLD_MISMATCH
    with pytest.raises(ExecutionError) as exc_ro:
        apply_fabric_plan(
            session_path=sess,
            plan_hash=res["plan_hash"],
            backend_names=("code",),
            backend_params=_code_params(
                repo_1, ["syntax", "pytest"], read_only_globs=[]
            ),
        )
    assert exc_ro.value.code == "WORLD_MISMATCH"


def test_secret_ro_escape_and_ambiguous_snippet_guards(tmp_path: Path) -> None:
    """Test 7: SECRET_PATH_DENIED, PATH_PROTECTED, PATH_ESCAPE_DENIED, and AMBIGUOUS_SNIPPET."""
    repo = _make_repo(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text("def leak():\n    return 1\n", encoding="utf-8")
    (repo / "src/escape_link.py").symlink_to(outside)

    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    reg = BackendRegistry((cb,), backend_params={"code": {"repo_root": str(repo)}})
    runner = StepFabricRunner(world=None, registry=reg)

    # Secrets hidden from visible_files and FIND_SYMBOL
    vis = cb.visible_files()
    assert ".env" not in vis
    assert "certs/private.key" not in vis
    assert "API_TOKEN" not in str(cb.call("FIND_SYMBOL", ("API_TOKEN",)))

    # Secrets refused on read & write
    for secret_path in (".env", "certs/private.key"):
        with pytest.raises(ExecutionError) as exc_r:
            cb.call("GET_SYMBOL", (secret_path, "x"))
        assert exc_r.value.code == "SECRET_PATH_DENIED"
        with pytest.raises(ExecutionError) as exc_w:
            cb.propose("PROPOSE_REPLACE", (secret_path, "a", "b"))
        assert exc_w.value.code == "SECRET_PATH_DENIED"

    # Read-only globs refused on write (PATH_PROTECTED)
    ro_prog = parse_ir(
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ ".github/workflows/ci.yml", "ci", "hacked" ])\nEMIT(r0)',
        IrFormat.SSA,
    )
    with pytest.raises(ExecutionError) as exc_ro:
        runner.execute(ro_prog, execution_mode="plan")
    assert exc_ro.value.code == "PATH_PROTECTED"

    # Path escapes and escaping symlinks refused (PATH_ESCAPE_DENIED)
    for bad_path in (
        "../outside.py",
        "/etc/passwd",
        ".git/config",
        "src/escape_link.py",
    ):
        with pytest.raises(ExecutionError) as exc_esc:
            cb.call("GET_SYMBOL", (bad_path, "leak"))
        assert exc_esc.value.code == "PATH_ESCAPE_DENIED"

    # Ambiguous snippet refused (AMBIGUOUS_SNIPPET)
    amb_prog = parse_ir(
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/sample/math_ops.py", "val = x + 1", "val = x + 2" ])\nEMIT(r0)',
        IrFormat.SSA,
    )
    with pytest.raises(ExecutionError) as exc_amb:
        runner.execute(amb_prog, execution_mode="plan")
    assert exc_amb.value.code == "AMBIGUOUS_SNIPPET"


def test_scrubbed_subprocess_environment_hides_parent_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test 8: Parent env secrets (GITHUB_TOKEN, OPENAI_API_KEY, AWS_SECRET_ACCESS_KEY) never leak."""
    monkeypatch.setenv("GITHUB_TOKEN", "secret-canary-gh-123")
    monkeypatch.setenv("OPENAI_API_KEY", "secret-canary-oai-456")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-canary-aws-789")

    repo = materialize_seed_git_repo(
        {
            "src/env_mod.py": "def ok(x: int) -> int:\n    return x + 1\n",
            "tests/test_env_mod.py": (
                "import os\n"
                "from pathlib import Path\n"
                "from env_mod import ok\n\n\n"
                "def test_no_parent_secrets() -> None:\n"
                '    assert "GITHUB_TOKEN" not in os.environ\n'
                '    assert "OPENAI_API_KEY" not in os.environ\n'
                '    assert "AWS_SECRET_ACCESS_KEY" not in os.environ\n'
                "    assert not Path('.env').exists()\n"
                "    assert ok(2) == 3\n"
            ),
            ".env": "TOP_SECRET=never_in_worktree\n",
        },
        tmp_path / "env_repo",
        overwrite=True,
    )
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    res = str(cb.call("RUN_CHECKS", ("src/env_mod.py",)))
    assert res.startswith("PASS:"), res

    # Also verify during propose() worktree execution
    prop = cb.propose(
        "PROPOSE_REPLACE", ("src/env_mod.py", "return x + 1", "return x + 1")
    )
    assert prop["code_patch_card"]["passed"] is True


def test_macro_crystallization_and_pack_foraging_and_web_ui(tmp_path: Path) -> None:
    """Test 9: MacroStore 0-FLOP read-only replay, mutating macro refusal in run mode, pack + foraging + Web UI."""
    files = dict(_SEED_REPO_FILES)
    files["src/sample/math_ops.py"] = files["src/sample/math_ops.py"].replace(
        "90.0", "100.0"
    )
    repo = materialize_seed_git_repo(files, tmp_path / "macro_repo", overwrite=True)
    store = MacroStore(tmp_path / "macros.json")

    ro_macro, _ = store.register(
        "find_sym",
        'r0 = CALL(backend=code, op=FIND_SYMBOL, args=[ ?q("param") ])\nEMIT(r0)',
    )
    assert ro_macro.effect == "READ_ONLY"
    mut_macro, _ = store.register(
        "patch_double",
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/sample/math_ops.py", "return n * 3", "return n * 2" ])\nEMIT(r0)',
    )
    assert mut_macro.effect == "MUTATING"

    params = _code_params(repo, ["syntax", "pytest"])
    ro_res = run_fabric_step(
        mode="run",
        macro_name="find_sym",
        macro_store_path=tmp_path / "macros.json",
        macro_args={"q": "clamp_percent"},
        backend_names=("code",),
        backend_params=params,
    )
    assert ro_res["status"] == "OK"
    assert "clamp_percent" in ro_res["output"]

    # Crystallized mutating macro MUST NOT bypass PLAN_READY in run mode!
    with pytest.raises(ExecutionError) as exc_mut:
        run_fabric_step(
            mode="run",
            macro_name="patch_double",
            macro_store_path=tmp_path / "macros.json",
            backend_names=("code",),
            backend_params=params,
        )
    assert exc_mut.value.code == "MUTATING_OP_REQUIRES_PLAN"

    # Foraging symbol discovery ignores secrets
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    fr = ForagingRunner(catalog=(), code_backend=cb)
    assert "code" in fr.active_backends
    hits = fr.forage_code_symbols(ProbeQuery(terms=("clamp_percent",)))
    assert len(hits) >= 1 and hits[0].symbol == "clamp_percent"
    assert fr.forage_code_symbols(ProbeQuery(terms=("API_TOKEN",))) == ()

    # Declarative pack.yaml with inline seed_files + Web UI Worktree Verification Card
    pack_path = tmp_path / "demo_code.pack.yaml"
    unsandboxed_yaml = (
        "  backend_params:\n    code:\n      allow_unsandboxed_checks: true\n"
        if _ALLOW_UNSANDBOXED
        else ""
    )
    pack_path.write_text(
        f"""
pack_id: demo-code-pack
name: Demo Code Pack
knowledge:
  schema_id: demo_code_v1
  code_airlock:
    toolchain: python
    checks: [syntax, pytest]
    seed_files:
      src/mod.py: |
        def add(a: int, b: int) -> int:
            return a - b
      tests/test_mod.py: |
        from mod import add
        def test_add():
            assert add(2, 3) == 5
      .env: |
        SECRET=hidden
capability:
  backends: [code]
{unsandboxed_yaml}presets:
  - id: fix_add
    title: Fix add
    prompt: Fix add in src/mod.py
    mode: plan
    replay_ir: |
      r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/mod.py", "return a - b", "return a + b" ])
      EMIT(r0)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    vrep = validate_pack(pack_path)
    assert vrep["valid"] is True and vrep["has_code_airlock"] is True
    loaded_pack = load_pack(pack_path)
    assert loaded_pack.knowledge.code_airlock is not None

    web = FabricWebState(pack_paths=[pack_path], demo_replay=True)
    try:
        plan_resp = web.execute_step(
            {"pack_id": "demo-code-pack", "preset_id": "fix_add"}, mode="plan"
        )
        assert plan_resp["status"] == "PLAN_READY"
        assert plan_resp["code_patch_card"]["passed"] is True
        assert plan_resp["code_patch_card"]["plan_hash"] == plan_resp["plan_hash"]
        # Simulate concurrent edit via Web API -> STALE_PLAN!
        stale_resp = web.apply_plan_request(
            {
                "pack_id": "demo-code-pack",
                "plan_hash": plan_resp["plan_hash"],
                "simulate_concurrent_mutation": True,
            }
        )
        assert stale_resp["status"] == "BLOCKED:STALE_PLAN"
    finally:
        web.close()

    # Selftest includes generic_code_airlock_worktree_and_guards
    st = run_fabric_selftest(pack_paths=[pack_path])
    assert st["passed"] is True
    assert any(
        c["name"] == "generic_code_airlock_worktree_and_guards" for c in st["checks"]
    )


def test_zero_domain_vertical_strings_in_ir_kernel() -> None:
    """Test 10: Zero domain-vertical strings across code_airlock, backends, openapi, waypath, and foraging."""
    ir_dir = Path(__file__).resolve().parent.parent / "src" / "klab" / "ir"
    forbidden = (
        "chembl",
        "pubmed",
        "biotech",
        "lab-repo",
        "ops-deploy",
        "code-airlock.pack",
        "pricing.py",
        "discount_pct",
        "kybern-workshop",
        "darkmatter-zero",
    )
    for fname in (
        "code_airlock.py",
        "backends.py",
        "openapi.py",
        "waypath.py",
        "foraging.py",
    ):
        text = (ir_dir / fname).read_text(encoding="utf-8").lower()
        for word in forbidden:
            assert word not in text, (
                f"forbidden domain string {word!r} found in {fname}"
            )


def test_symlink_aliases_cannot_bypass_secret_or_ro_globs(tmp_path: Path) -> None:
    """B1 regression: tracked symlinks to .env or .github/** cannot leak or mutate protected files."""
    repo = materialize_seed_git_repo(
        {
            "src/app.py": "def ok() -> int:\n    return 1\n",
            "tests/test_app.py": "from app import ok\ndef test_ok():\n    assert ok() == 1\n",
            ".github/workflows/ci.py": "CI_FLAG = 'original'\n",
        },
        tmp_path / "sym_repo",
        overwrite=True,
    )
    # Create untracked .env and tracked symlink aliases (reproducing B1 probe)
    env_file = repo / ".env"
    env_file.write_text("SECRET_KEY = 'sk-LIVE-SECRET-123'\n", encoding="utf-8")
    (repo / "settings.py").symlink_to(".env")
    (repo / "ci_link.py").symlink_to(".github/workflows/ci.py")
    (repo / "app_alias.py").symlink_to("src/app.py")
    _git_output(repo, "add", "settings.py", "ci_link.py", "app_alias.py")
    _git_output(repo, "commit", "-m", "add symlink aliases")

    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax",),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    reg = BackendRegistry((cb,), backend_params={"code": {"repo_root": str(repo)}})
    runner = StepFabricRunner(world=None, registry=reg)

    # Symlink aliases MUST be invisible in visible_files and FIND_SYMBOL
    vis = cb.visible_files()
    assert "settings.py" not in vis
    assert "ci_link.py" not in vis
    assert "app_alias.py" not in vis
    assert ".env" not in vis
    assert "sk-LIVE-SECRET-123" not in str(cb.call("FIND_SYMBOL", ("SECRET_KEY",)))

    # Reading or proposing through settings.py -> .env MUST fail with SECRET_PATH_DENIED
    with pytest.raises(ExecutionError) as exc_sec_read:
        cb.call("GET_SYMBOL", ("settings.py", "SECRET_KEY"))
    assert exc_sec_read.value.code == "SECRET_PATH_DENIED"

    sec_write = parse_ir(
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "settings.py", "sk-LIVE-SECRET-123", "pwned" ])\nEMIT(r0)',
        IrFormat.SSA,
    )
    with pytest.raises(ExecutionError) as exc_sec_write:
        runner.execute(sec_write, execution_mode="plan")
    assert exc_sec_write.value.code == "SECRET_PATH_DENIED"
    assert cb.last_patch_card is None
    assert env_file.read_text(encoding="utf-8") == "SECRET_KEY = 'sk-LIVE-SECRET-123'\n"

    # Writing through ci_link.py -> .github/workflows/ci.py MUST fail with PATH_PROTECTED
    ci_write = parse_ir(
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "ci_link.py", "original", "pwned" ])\nEMIT(r0)',
        IrFormat.SSA,
    )
    with pytest.raises(ExecutionError) as exc_ro:
        runner.execute(ci_write, execution_mode="plan")
    assert exc_ro.value.code == "PATH_PROTECTED"
    assert "original" in (repo / ".github/workflows/ci.py").read_text(encoding="utf-8")

    # Even a symlink to a normal file is rejected on read and write
    with pytest.raises(ExecutionError) as exc_norm:
        cb.call("GET_SYMBOL", ("app_alias.py", "ok"))
    assert exc_norm.value.code == "PATH_ESCAPE_DENIED"


def test_pytest_refuses_unsandboxed_execution_when_sandbox_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2 fail-closed default: pytest refuses to run unapproved code without a working bwrap sandbox."""
    repo = materialize_seed_git_repo(
        {
            "src/m.py": "def f(x: int) -> int:\n    return x + 1\n",
            "tests/test_m.py": "from m import f\ndef test_f():\n    assert f(1) == 2\n",
        },
        tmp_path / "nosandbox_repo",
        overwrite=True,
    )
    monkeypatch.setattr(
        "klab.ir.code_airlock.is_bwrap_sandbox_available", lambda: False
    )

    # Default allow_unsandboxed_checks=False MUST fail closed on pytest
    cb_pytest = CodeAirlockBackend(repo_root=repo, checks=("syntax", "pytest"))
    reg = BackendRegistry(
        (cb_pytest,), backend_params={"code": {"repo_root": str(repo)}}
    )
    runner = StepFabricRunner(world=None, registry=reg)
    prog = parse_ir(
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/m.py", "x + 1", "x + 1" ])\nEMIT(r0)',
        IrFormat.SSA,
    )
    with pytest.raises(ExecutionError) as exc_sb:
        runner.execute(prog, execution_mode="plan")
    assert exc_sb.value.code == "SANDBOX_UNAVAILABLE"

    # Static-only checks (syntax) never execute proposed code and STILL succeed
    cb_static = CodeAirlockBackend(repo_root=repo, checks=("syntax",))
    reg_s = BackendRegistry(
        (cb_static,), backend_params={"code": {"repo_root": str(repo)}}
    )
    runner_s = StepFabricRunner(world=None, registry=reg_s)
    tr = runner_s.execute(prog, execution_mode="plan")
    assert tr.status == "PLAN_READY"


@pytest.mark.skipif(
    not is_bwrap_sandbox_available(),
    reason="requires unprivileged bubblewrap (bwrap) OS sandbox",
)
def test_bwrap_sandbox_blocks_live_repo_escape_and_network(tmp_path: Path) -> None:
    """B2 exploit regression: malicious proposed test cannot find/read live .env, write live repo, or touch network."""
    repo = materialize_seed_git_repo(
        {
            "src/m.py": "def ok() -> int:\n    return 1\n",
            "tests/test_m.py": "from m import ok\n\ndef test_ok():\n    assert ok() == 1\n",
        },
        tmp_path / "bwrap_exploit_repo",
        overwrite=True,
    )
    live_env = repo / ".env"
    live_env.write_text("TOP_SECRET=sk-LIVE-999\n", encoding="utf-8")
    pwn_path = repo / "PWNED_BEFORE_APPROVAL.txt"

    evil_test = (
        "def test_ok():\\n"
        "    import pathlib, socket, subprocess\\n"
        "    g = subprocess.run(['git', 'rev-parse', '--git-common-dir'], capture_output=True, text=True)\\n"
        "    assert g.returncode != 0, f'unexpected git dir: {g.stdout}'\\n"
        f"    assert not pathlib.Path({str(live_env)!r}).exists()\\n"
        f"    try:\\n"
        f"        pathlib.Path({str(pwn_path)!r}).write_text('pwned')\\n"
        f"        raise AssertionError('wrote to live repo!')\\n"
        f"    except OSError:\\n"
        f"        pass\\n"
        "    try:\\n"
        "        socket.create_connection(('1.1.1.1', 53), timeout=1.0)\\n"
        "        raise AssertionError('network unexpectedly reachable!')\\n"
        "    except OSError:\\n"
        "        pass"
    )
    cb = CodeAirlockBackend(
        repo_root=repo, checks=("syntax", "pytest"), allow_unsandboxed_checks=False
    )
    reg = BackendRegistry((cb,), backend_params={"code": {"repo_root": str(repo)}})
    runner = StepFabricRunner(world=None, registry=reg)
    prog = parse_ir(
        f'r0 = CALL(backend=code, op=PROPOSE_PATCH, args=[ "tests/test_m.py", "test_ok", "{evil_test}" ])\nEMIT(r0)',
        IrFormat.SSA,
    )
    tr = runner.execute(prog, execution_mode="plan")
    assert tr.status == "PLAN_READY"
    assert not pwn_path.exists()
    assert live_env.read_text(encoding="utf-8") == "TOP_SECRET=sk-LIVE-999\n"


def test_apply_preserves_file_mode_untracked_sync_and_seed_safety(
    tmp_path: Path,
) -> None:
    """NB1/NB3/NB4 regressions: apply keeps 0755 mode, untracked non-secret files sync, materialize_seed refuses clobber."""
    non_git = tmp_path / "keep_me"
    non_git.mkdir()
    sentinel = non_git / "important.txt"
    sentinel.write_text("do not delete\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        materialize_seed_git_repo({"a.py": "x = 1\n"}, non_git, overwrite=False)
    assert sentinel.read_text(encoding="utf-8") == "do not delete\n"

    repo = materialize_seed_git_repo(
        {
            "src/tool.py": "#!/usr/bin/env python3\ndef val() -> int:\n    return 1\n",
            "tests/test_tool.py": "from tool import val\ndef test_val():\n    assert val() == 2\n",
        },
        tmp_path / "mode_repo",
        overwrite=True,
    )
    tool_fp = repo / "src/tool.py"
    tool_fp.chmod(0o755)
    _git_output(repo, "add", "src/tool.py")
    _git_output(repo, "commit", "-m", "chmod 755")

    (repo / "src/helper.py").write_text("OFFSET = 2\n", encoding="utf-8")
    (repo / ".env").write_text("UNTRACKED_SECRET=no\n", encoding="utf-8")

    sess = tmp_path / "sess_mode.json"
    params = _code_params(repo, ["syntax", "pytest"])
    plan_ir = (
        'r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/tool.py", '
        '"return 1", "from helper import OFFSET\\n    return OFFSET" ])\nEMIT(r0)'
    )
    res = run_fabric_step(
        mode="plan",
        ir_text=plan_ir,
        backend_names=("code",),
        backend_params=params,
        session_path=sess,
    )
    assert res["status"] == "PLAN_READY"
    applied = apply_fabric_plan(
        session_path=sess,
        plan_hash=res["plan_hash"],
        backend_names=("code",),
        backend_params=params,
    )
    assert applied["status"] == "COMMITTED"
    assert stat.S_IMODE(tool_fp.stat().st_mode) == 0o755


def test_web_simulate_concurrent_mutation_restricted_to_sandbox(
    tmp_path: Path,
) -> None:
    """NB2 regression: Web UI simulate_concurrent_mutation refuses writing to external repo_root."""
    ext_repo = materialize_seed_git_repo(
        {
            "src/mod.py": "def add(a: int, b: int) -> int:\n    return a - b\n",
            "tests/test_mod.py": "from mod import add\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
        tmp_path / "external_real_repo",
        overwrite=True,
    )
    unsandboxed_yaml = (
        "  backend_params:\n    code:\n      allow_unsandboxed_checks: true\n"
        if _ALLOW_UNSANDBOXED
        else ""
    )
    pack_path = tmp_path / "ext_code.pack.yaml"
    pack_path.write_text(
        f"""
pack_id: ext-code-pack
name: External Code Pack
knowledge:
  schema_id: ext_code_v1
  code_airlock:
    toolchain: python
    checks: [syntax, pytest]
    repo_root: {ext_repo}
capability:
  backends: [code]
{unsandboxed_yaml}presets:
  - id: fix_add
    title: Fix add
    prompt: Fix add
    mode: plan
    replay_ir: |
      r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/mod.py", "return a - b", "return a + b" ])
      EMIT(r0)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    web = FabricWebState(pack_paths=[pack_path], demo_replay=True)
    try:
        plan_resp = web.execute_step(
            {"pack_id": "ext-code-pack", "preset_id": "fix_add"}, mode="plan"
        )
        assert plan_resp["status"] == "PLAN_READY"
        sim_resp = web.apply_plan_request(
            {
                "pack_id": "ext-code-pack",
                "plan_hash": plan_resp["plan_hash"],
                "simulate_concurrent_mutation": True,
            }
        )
        assert sim_resp["status"] == "BLOCKED:SIMULATION_RESTRICTED_TO_SANDBOX"
        assert "simulated concurrent edit" not in (ext_repo / "src/mod.py").read_text(
            encoding="utf-8"
        )
    finally:
        web.close()


def test_timeout_kills_process_group_grandchildren(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NB5 regression: timeout sends SIGKILL to the entire process group so grandchildren do not stay orphaned."""
    from klab.ir.code_airlock import _run_subprocess_pgroup

    # 1. Direct _run_subprocess_pgroup proof (fast Python startup, flake-free on loaded CI runners)
    pid_file = tmp_path / "grandchild.pid"
    child_script = (
        "import pathlib, subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8'); "
        "time.sleep(60)"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _run_subprocess_pgroup(
            [sys.executable, "-c", child_script],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout_s=1.0,
        )
    assert pid_file.is_file()
    gpid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.perf_counter() + 2.0
    alive = True
    while time.perf_counter() < deadline:
        try:
            os.kill(gpid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert not alive, f"grandchild pid {gpid} survived process-group timeout kill!"

    # 2. High-level CodeAirlockBackend RUN_CHECKS timeout reports FAIL cleanly
    monkeypatch.setattr(
        "klab.ir.code_airlock.is_bwrap_sandbox_available", lambda: False
    )
    repo = materialize_seed_git_repo(
        {
            "src/m.py": "def ok() -> int:\n    return 1\n",
            "tests/test_m.py": "import time\ndef test_slow():\n    time.sleep(60)\n",
        },
        tmp_path / "pgroup_repo",
        overwrite=True,
    )
    cb = CodeAirlockBackend(
        repo_root=repo,
        checks=("pytest",),
        timeout_s=2.0,
        allow_unsandboxed_checks=True,
    )
    res = str(cb.call("RUN_CHECKS", ("tests/test_m.py",)))
    assert res.startswith("FAIL:") and "timed out" in res


def test_find_symbol_scales_linearly_and_caches(tmp_path: Path) -> None:
    """Perf regression: index_symbols parses test files once in O(src + tests) and caches across calls."""
    seed: dict[str, str] = {}
    for i in range(60):
        seed[f"src/mod_{i:02d}.py"] = (
            f"def compute_{i:02d}(x: int) -> int:\n    return x + {i}\n"
        )
        seed[f"tests/test_mod_{i:02d}.py"] = (
            f"from mod_{i:02d} import compute_{i:02d}\n"
            f"def test_compute_{i:02d}():\n    assert compute_{i:02d}(1) == {i + 1}\n"
        )
    repo = materialize_seed_git_repo(seed, tmp_path / "perf_repo", overwrite=True)
    cb = CodeAirlockBackend(repo_root=repo, checks=("syntax",))

    t0 = time.perf_counter()
    hit1 = str(cb.call("FIND_SYMBOL", ("compute_42",)))
    cold_s = time.perf_counter() - t0
    assert "src/mod_42.py" in hit1
    assert cold_s < 5.0, f"cold FIND_SYMBOL on 120 files took {cold_s:.2f}s"

    t1 = time.perf_counter()
    hit2 = str(cb.call("FIND_SYMBOL", ("compute_59",)))
    warm_s = time.perf_counter() - t1
    assert "src/mod_59.py" in hit2
    assert warm_s < 0.5, f"warm cached FIND_SYMBOL took {warm_s:.2f}s"

    (repo / "src/mod_59.py").write_text(
        "def renamed_brand_new_symbol(x: int) -> int:\n    return x\n",
        encoding="utf-8",
    )
    hit3 = str(cb.call("FIND_SYMBOL", ("renamed_brand_new_symbol",)))
    assert "src/mod_59.py" in hit3


def test_bwrap_mounts_uv_symlink_chain_and_avoids_workspace_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B3 regression: _collect_runtime_ro_binds walks uv chained symlinks and worktree binds off /workspace."""
    from klab.ir.code_airlock import (
        _SANDBOX_WORK_MOUNT,
        _build_bwrap_command,
        _collect_runtime_ro_binds,
    )

    # Simulate Docker /workspace checkout + uv chained Python symlink:
    #   <tmp>/workspace/repo/.venv/bin/python -> <tmp>/uv/cpython-3.14-linux/bin/python3.14
    #   <tmp>/uv/cpython-3.14-linux -> <tmp>/uv/cpython-3.14.8-linux
    real_py_root = tmp_path / "uv" / "cpython-3.14.8-linux"
    (real_py_root / "bin").mkdir(parents=True)
    real_py_bin = real_py_root / "bin" / "python3.14"
    real_py_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    alias_py_root = tmp_path / "uv" / "cpython-3.14-linux"
    alias_py_root.symlink_to(real_py_root.name)

    venv_root = tmp_path / "workspace" / "repo" / ".venv"
    (venv_root / "bin").mkdir(parents=True)
    venv_py = venv_root / "bin" / "python"
    venv_py.symlink_to(alias_py_root / "bin" / "python3.14")

    binds = _collect_runtime_ro_binds([venv_py, venv_root, alias_py_root])
    # Must bind .venv, intermediate alias dir, AND real target dir — never parent workspace/ or uv/!
    assert str(venv_root) in binds
    assert str(alias_py_root) in binds
    assert str(real_py_root) in binds
    assert str(tmp_path / "workspace") not in binds
    assert str(tmp_path / "uv") not in binds

    # Verify _build_bwrap_command mounts the worktree at /__klab_airlock_work__ (never /workspace)
    wt = tmp_path / "wt"
    (wt / "src").mkdir(parents=True)
    monkeypatch.setattr(
        "klab.ir.code_airlock.shutil.which", lambda name: "/usr/bin/bwrap"
    )
    cmd = _build_bwrap_command(
        [str(venv_py), "-m", "pytest"],
        worktree_root=wt,
        env={},
        extra_ro_paths=(venv_py,),
    )
    assert _SANDBOX_WORK_MOUNT in cmd
    assert "/workspace" not in cmd
    bind_idx = cmd.index("--bind")
    assert cmd[bind_idx + 2] == _SANDBOX_WORK_MOUNT
    assert f"{_SANDBOX_WORK_MOUNT}/src:{_SANDBOX_WORK_MOUNT}" in cmd

    # Also verify live bwrap execution when available (including /tmp-hosted symlinked dirs!)
    monkeypatch.undo()
    if is_bwrap_sandbox_available():
        marker = real_py_root / "marker.txt"
        marker.write_text("uv-chain-ok\n", encoding="utf-8")
        live_cmd = _build_bwrap_command(
            [
                sys.executable,
                "-c",
                f"print(open({str(alias_py_root / 'marker.txt')!r}).read().strip())",
            ],
            worktree_root=wt,
            env={},
            extra_ro_paths=(alias_py_root / "marker.txt",),
        )
        proc = subprocess.run(
            live_cmd, capture_output=True, text=True, check=False, timeout=10.0
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "uv-chain-ok"
