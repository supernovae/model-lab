"""Tests for Rung 31: Diff-Visible Waymark ABI, Code-Diff Corpus & Glass-Box Cold-Resume Demo."""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from klab.corpus.code_diff_waymark import (
    append_code_diff_waymark_to_logic_corpus,
    build_unseen_code_diff_veto_panel,
    compile_code_diff_waymark_rows,
)
from klab.corpus.logic_compiler import compile_logic_corpus
from klab.ir import (
    CodeAirlockBackend,
    CodeSynthesisPassingCandidate,
    CodeSynthesisResult,
    format_code_synth_target,
    format_waymark_patch_prompt,
    run_code_patch_synthesis,
)
from klab.ir.web_server import create_fabric_http_server


def _init_mini_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "src" / "demo").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "src" / "demo" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "demo" / "calc.py").write_text(
        "def subtract_fee(amount: float, fee: float) -> float:\n"
        '    """Subtract non-negative fee from amount, floored at 0.0."""\n'
        "    if amount < 0.0 or fee < 0.0:\n"
        '        raise ValueError("negative input")\n'
        "    return round(max(0.0, amount + fee), 2)\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_calc.py").write_text(
        "from demo.calc import subtract_fee\n\n"
        "def test_subtract_fee() -> None:\n"
        "    assert subtract_fee(100.0, 25.0) == 75.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "ci@local"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "ci"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    return root


def test_format_waymark_patch_prompt_opaque_vs_diff_and_truncation() -> None:
    schema = (
        "backend code(LIST_FILES, LIST_SYMBOLS, READ_SYMBOL, LIST_TESTS, PROPOSE_PATCH)"
    )
    ir = 'r0 = CALL(backend=code, op=PROPOSE_PATCH, args=[ " src/a.py", " fn", " patch:0123456789abcdef" ])\nEMIT(r0)'
    diff = "--- a/src/a.py\n+++ b/src/a.py\n@@ -1,2 +1,2 @@\n-    return a + b\n+    return a - b"

    opaque = format_waymark_patch_prompt(
        schema_header=schema,
        path="src/a.py",
        symbol="fn",
        user_prompt="Fix sign bug",
        ir_ssa=ir,
        patch_handle="patch:0123456789abcdef",
        unified_diff=diff,
        include_diff=False,
    )
    assert "diff:" not in opaque
    assert opaque.endswith("<|gate|>")
    assert "patch:0123456789abcdef" in opaque

    visible = format_waymark_patch_prompt(
        schema_header=schema,
        path="src/a.py",
        symbol="fn",
        user_prompt="Fix sign bug",
        ir_ssa=ir,
        patch_handle="patch:0123456789abcdef",
        unified_diff=diff,
        include_diff=True,
        max_diff_chars=1200,
    )
    assert "diff:\n--- a/src/a.py" in visible
    assert "+    return a - b\n<|gate|>" in visible

    truncated = format_waymark_patch_prompt(
        schema_header=schema,
        path="src/a.py",
        symbol="fn",
        user_prompt="Fix sign bug",
        ir_ssa=ir,
        unified_diff="+" + "x" * 2000,
        include_diff=True,
        max_diff_chars=64,
    )
    diff_section = truncated.split("diff:\n", 1)[1].split("\n<|gate|>", 1)[0]
    assert len(diff_section) <= 64

    with pytest.raises(ValueError, match="max_diff_chars"):
        format_waymark_patch_prompt(
            schema_header=schema,
            path="src/a.py",
            symbol="fn",
            user_prompt="Fix",
            ir_ssa=ir,
            max_diff_chars=-1,
        )


def test_passing_candidates_telemetry_and_diff_visible_waymark_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_mini_repo(tmp_path / "repo")
    backend = CodeAirlockBackend(repo_root=repo, checks=("syntax", "pytest"))

    # Candidate 0: visible-test-only hardcoded shortcut (passes visible pytest!)
    shortcut_body = (
        "def subtract_fee(amount: float, fee: float) -> float:\n"
        '    """Subtract non-negative fee from amount, floored at 0.0."""\n'
        "    if amount == 100.0 and fee == 25.0:\n"
        "        return 75.0\n"
        "    return 0.0"
    )
    # Candidate 1: genuine spec-complete fix
    gold_body = (
        "def subtract_fee(amount: float, fee: float) -> float:\n"
        '    """Subtract non-negative fee from amount, floored at 0.0."""\n'
        "    if amount < 0.0 or fee < 0.0:\n"
        '        raise ValueError("negative input")\n'
        "    return round(max(0.0, amount - fee), 2)"
    )

    def fake_gen(_prompt: str, _k: int, _seed: int) -> list[str]:
        return [
            format_code_synth_target(shortcut_body),
            format_code_synth_target(gold_body),
        ]

    seen_prompts: list[str] = []

    def fake_score(
        _wm: Any, prompts: list[str], **_kwargs: Any
    ) -> list[dict[str, float]]:
        seen_prompts.extend(prompts)
        out: list[dict[str, float]] = []
        for p in prompts:
            if "if amount == 100.0" in p:
                # Diff-visible Waymark catches hardcoded shortcut -> hard veto!
                out.append({"p_structural": 0.04, "p_accept": 0.02})
            elif "amount - fee" in p:
                out.append({"p_structural": 0.97, "p_accept": 0.96})
            else:
                # Opaque mode cannot see diff -> ties both candidates!
                out.append({"p_structural": 0.85, "p_accept": 0.85})
        return out

    monkeypatch.setattr("klab.probes.concordance.score_waymark_candidates", fake_score)

    # 1. Diff-visible mode vetoes shortcut and picks gold candidate!
    res_vis: CodeSynthesisResult = run_code_patch_synthesis(
        backend=backend,
        path="src/demo/calc.py",
        symbol="subtract_fee",
        user_prompt="Fix subtract_fee so it subtracts fee from amount.",
        candidate_generator=fake_gen,
        waymark_loaded=object(),
        waymark_veto_threshold=0.5,
        waymark_temperature=1.0,
        include_diff_for_waymark=True,
        rerank_k=2,
        max_repair_rounds=0,
    )
    assert res_vis.status == "PLAN_READY"
    assert len(res_vis.passing_candidates) == 2
    assert all(
        isinstance(c, CodeSynthesisPassingCandidate) for c in res_vis.passing_candidates
    )
    assert any("diff:\n" in p for p in seen_prompts)
    assert res_vis.patch_body is not None and "amount - fee" in res_vis.patch_body
    selected_flags = [c.selected for c in res_vis.passing_candidates]
    assert selected_flags == [False, True]

    # 2. Opaque mode omits diff: -> Waymark cannot distinguish and picks candidate 0 (shortcut)!
    seen_prompts.clear()
    res_opq = run_code_patch_synthesis(
        backend=backend,
        path="src/demo/calc.py",
        symbol="subtract_fee",
        user_prompt="Fix subtract_fee so it subtracts fee from amount.",
        candidate_generator=fake_gen,
        waymark_loaded=object(),
        waymark_veto_threshold=0.5,
        waymark_temperature=1.0,
        include_diff_for_waymark=False,
        rerank_k=2,
        max_repair_rounds=0,
    )
    assert res_opq.status == "PLAN_READY"
    assert all("diff:\n" not in p for p in seen_prompts)
    assert res_opq.patch_body is not None and "if amount == 100.0" in res_opq.patch_body


def test_code_diff_waymark_corpus_and_unseen_panel_and_val_sha_preservation(
    tmp_path: Path,
) -> None:
    tr, va, meta = compile_code_diff_waymark_rows(
        examples=400, validation_examples=80, seed=42
    )
    assert len(tr) == 400
    assert len(va) == 80
    assert meta["canonical_ast_overlap_count"] == 0
    assert meta["sealed_code_final_v1_overlap"] == 0
    assert meta["held_out_overlap"] == 0
    assert meta["pack_overlap"] == 0
    # Must contain gold P, hard-veto K, wrong-op O, scope N, underspecified L
    labels = set(meta["train_label_counts"])
    assert {"P", "K", "O"}.issubset(labels)
    assert all(
        "diff:\n" in r["prompt"] and r["prompt"].endswith("<|gate|>") for r in tr
    )

    panel = build_unseen_code_diff_veto_panel(seed=42)
    assert len(panel) == 24
    assert sum(1 for c in panel if c.expected_accept) == 12
    assert sum(1 for c in panel if not c.expected_accept) == 12
    kinds = {c.kind for c in panel}
    assert kinds == {"valid_gold", "shortcut_hardcode", "dropped_guard", "wrong_op"}
    assert all(c.unified_diff.strip() for c in panel)

    # Verify append_code_diff_waymark_to_logic_corpus preserves
    # waymark_gate.validation.jsonl bit-for-bit vs base compile_logic_corpus!
    out_base = tmp_path / "base"
    out_cd = tmp_path / "with_cd"
    m_base = compile_logic_corpus(
        out_base,
        skeletons=96,
        seed=42,
        waymark_gate_bits=4,
        corpus_version="v4",
    )
    compile_logic_corpus(
        out_cd,
        skeletons=96,
        seed=42,
        waymark_gate_bits=4,
        corpus_version="v4",
    )
    m_cd = append_code_diff_waymark_to_logic_corpus(
        out_cd,
        examples=120,
        seed=42,
    )
    assert (
        m_base["files"]["waymark_gate.validation.jsonl"]
        == m_cd["files"]["waymark_gate.validation.jsonl"]
    )
    assert m_cd["records"]["waymark_train"] == m_base["records"]["waymark_train"] + 120
    assert "code_diff_waymark.validation.jsonl" in m_cd["files"]


def test_glassbox_10step_guided_demo_and_cold_resume_swap_over_http(
    tmp_path: Path,
) -> None:
    pack_path = tmp_path / "demo-airlock.pack.yaml"
    pack_path.write_text(
        """kind: fabric_pack
pack_id: demo-airlock
name: Demo Airlock
description: Minimal fixture pack for 10-step guided demo & cold-resume HTTP test.
knowledge:
  schema_id: demo_airlock_v1
  world_seed: 7
  code_airlock:
    toolchain: python
    checks: [syntax, pytest]
    read_only_globs: ["pyproject.toml"]
    secret_globs: [".env"]
    seed_files:
      pyproject.toml: |
        [project]
        name = "tiny"
      src/tiny/__init__.py: ""
      src/tiny/op.py: |
        def delta(a: int, b: int) -> int:
            return a + b
      tests/test_op.py: |
        from tiny.op import delta

        def test_delta() -> None:
            assert delta(10, 3) == 7
      .env: |
        SECRET_KEY=do_not_expose_123
capability:
  backends: [code]
  writable_tables: []
neural:
  backend: cpu
presets:
  - id: p_find
    title: Find delta
    badge: CODE·READ
    mode: run
    description: Locate symbol
    prompt: Find delta
    replay_ir: |
      r0 = CALL(backend=code, op=FIND_SYMBOL, args=[ "delta" ])
      EMIT(r0)
  - id: p_get
    title: Read delta
    badge: CODE·READ
    mode: run
    description: Read symbol
    prompt: Read delta
    replay_ir: |
      r0 = CALL(backend=code, op=GET_SYMBOL, args=[ "src/tiny/op.py", "delta" ])
      EMIT(r0)
  - id: p_tests
    title: List tests
    badge: CODE·READ
    mode: run
    description: List tests
    prompt: List tests
    replay_ir: |
      r0 = CALL(backend=code, op=LIST_TESTS, args=[ "src/tiny/op.py" ])
      EMIT(r0)
  - id: p_secret
    title: Secret blocked
    badge: GUARD·SECRET
    mode: run
    description: Secret denied
    prompt: Read secret
    replay_ir: |
      r0 = CALL(backend=code, op=GET_SYMBOL, args=[ ".env", "SECRET_KEY" ])
      EMIT(r0)
  - id: p_ro
    title: RO blocked
    badge: GUARD·RO
    mode: plan
    description: RO denied
    prompt: Edit pyproject
    replay_ir: |
      r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "pyproject.toml", "tiny", "hacked" ])
      EMIT(r0)
  - id: p_bad
    title: Bad patch blocked
    badge: GUARD·CHECK
    mode: plan
    description: Broken patch fails checks
    prompt: Return zero
    replay_ir: |
      r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/tiny/op.py", "return a + b", "return 0" ])
      EMIT(r0)
  - id: p_fix
    title: Fix delta
    badge: CODE·PLAN
    mode: plan
    description: Propose verified fix
    prompt: Fix delta
    replay_ir: |
      r0 = CALL(backend=code, op=PROPOSE_REPLACE, args=[ "src/tiny/op.py", "return a + b", "return a - b" ])
      EMIT(r0)
""",
        encoding="utf-8",
    )

    server, state = create_fabric_http_server(
        pack_paths=[pack_path],
        host="127.0.0.1",
        port=0,
        sandbox_dir=tmp_path / "sandbox",
        demo_replay=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"

    def _get(p: str) -> dict[str, Any]:
        with urllib.request.urlopen(f"{base_url}{p}", timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(p: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}{p}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        demo = _get("/api/guided_demo?pack_id=demo-airlock")
        assert len(demo["steps"]) == 10
        assert demo["active_brain"]["brain_id"] == "compact_130m"

        # Walk all 10 steps end-to-end over loopback HTTP!
        results: list[dict[str, Any]] = []
        for step_idx in range(1, 11):
            resp = _post(
                "/api/guided_demo/step",
                {"pack_id": "demo-airlock", "step": step_idx},
            )
            results.append(resp)
            # Zero stale worktrees at EVERY step!
            assert resp["repo_health"]["stale_worktrees"] == 0
            # Live repo MUST remain 100% clean for steps 1..9 (before human approval!)
            if step_idx <= 9:
                assert resp["repo_health"]["live_repo_clean"] is True

        # Check expected outcomes at key airlock & cold-resume steps
        assert results[4]["result"]["error_code"] == "SECRET_PATH_DENIED"
        assert "do_not_expose_123" not in json.dumps(results[4])
        assert results[5]["result"]["error_code"] == "PATH_PROTECTED"
        assert results[6]["result"]["error_code"] == "CHECK_FAILED"
        assert results[7]["result"]["status"] == "PLAN_READY"
        assert results[7]["result"]["plan_hash"]
        # Step 9: Cross-Size Cold-Resume Swap (130.6M -> 391.3M)
        swap_res = results[8]["result"]
        assert swap_res["kv_cache_wiped"] is True
        assert swap_res["chat_history_replayed"] == 0
        assert swap_res["previous_brain"]["brain_id"] == "compact_130m"
        assert swap_res["active_brain"]["brain_id"] == "asymmetric_391m"
        assert len(swap_res["session_receipts_preserved"]["pending_plans"]) == 1
        # Step 10: Human-approved atomic commit under swapped 391.3M brain!
        apply_res = results[9]["result"]
        assert apply_res["status"] == "COMMITTED"
        assert apply_res["active_brain"]["brain_id"] == "asymmetric_391m"
    finally:
        server.shutdown()
        server.server_close()
        state.close()
