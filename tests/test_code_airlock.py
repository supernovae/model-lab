"""Comprehensive security and correctness tests for CodeAirlockBackend & PythonToolchainAdapter."""

from __future__ import annotations

import os
import subprocess
import sys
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
    load_pack,
    materialize_seed_git_repo,
    parse_ir,
    validate_pack,
)
from klab.ir.fabric_cli import apply_fabric_plan, run_fabric_selftest, run_fabric_step
from klab.ir.foraging import ForagingRunner, ProbeQuery
from klab.ir.web_server import FabricWebState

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
    cb = CodeAirlockBackend(repo_root=repo, checks=("syntax", "pytest"))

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
    cb = CodeAirlockBackend(repo_root=repo, checks=("syntax", "pytest"))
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
    params = {"code": {"repo_root": str(repo), "checks": ["syntax", "pytest"]}}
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
    cb = CodeAirlockBackend(repo_root=repo, checks=("syntax", "pytest"))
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
    cb = CodeAirlockBackend(repo_root=repo, checks=("syntax", "pytest"))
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
    cb_ruff = CodeAirlockBackend(repo_root=repo, checks=("syntax", "ruff", "pytest"))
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
    params_a = {"code": {"repo_root": str(repo_a), "checks": ["syntax", "pytest"]}}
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
    params_b = {"code": {"repo_root": str(repo_b), "checks": ["syntax", "pytest"]}}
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
    params_1 = {"code": {"repo_root": str(repo_1), "checks": ["syntax", "pytest"]}}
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
            backend_params={
                "code": {"repo_root": str(repo_2), "checks": ["syntax", "pytest"]}
            },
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
            backend_params={
                "code": {
                    "repo_root": str(repo_1),
                    "checks": ["syntax", "pytest"],
                    "read_only_globs": [],
                }
            },
        )
    assert exc_ro.value.code == "WORLD_MISMATCH"


def test_secret_ro_escape_and_ambiguous_snippet_guards(tmp_path: Path) -> None:
    """Test 7: SECRET_PATH_DENIED, PATH_PROTECTED, PATH_ESCAPE_DENIED, and AMBIGUOUS_SNIPPET."""
    repo = _make_repo(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text("def leak():\n    return 1\n", encoding="utf-8")
    (repo / "src/escape_link.py").symlink_to(outside)

    cb = CodeAirlockBackend(repo_root=repo, checks=("syntax", "pytest"))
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
    cb = CodeAirlockBackend(repo_root=repo, checks=("syntax", "pytest"))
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

    params = {"code": {"repo_root": str(repo), "checks": ["syntax", "pytest"]}}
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
    cb = CodeAirlockBackend(repo_root=repo, checks=("syntax", "pytest"))
    fr = ForagingRunner(catalog=(), code_backend=cb)
    assert "code" in fr.active_backends
    hits = fr.forage_code_symbols(ProbeQuery(terms=("clamp_percent",)))
    assert len(hits) >= 1 and hits[0].symbol == "clamp_percent"
    assert fr.forage_code_symbols(ProbeQuery(terms=("API_TOKEN",))) == ()

    # Declarative pack.yaml with inline seed_files + Web UI Worktree Verification Card
    pack_path = tmp_path / "demo_code.pack.yaml"
    pack_path.write_text(
        """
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
presets:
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
