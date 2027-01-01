"""Tests for Rung 31: Diff-Visible Waymark ABI, Code-Diff Corpus & Glass-Box Cold-Resume Demo."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from klab.corpus.code_diff_waymark import (
    _make_guard_operator_weakening_bodies,
    _make_guard_operator_weakening_pairs,
    append_code_diff_waymark_to_logic_corpus,
    build_unseen_code_diff_veto_panel,
    compile_code_diff_waymark_rows,
)
from klab.corpus.logic_compiler import compile_logic_corpus
from klab.ir import (
    CodeAirlockBackend,
    CodeSynthesisPassingCandidate,
    CodeSynthesisResult,
    fit_waymark_patch_prompt_to_budget,
    format_code_synth_target,
    format_waymark_patch_prompt,
    is_bwrap_sandbox_available,
    make_normalized_unified_diff,
    run_code_patch_synthesis,
)
from klab.ir.calibration import WaymarkCalibration
from klab.ir.web_server import FabricWebState, create_fabric_http_server

_ALLOW_UNSANDBOXED = not is_bwrap_sandbox_available()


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
    assert "[diff truncated]" in diff_section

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
    backend = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )

    shortcut_body = (
        "def subtract_fee(amount: float, fee: float) -> float:\n"
        '    """Subtract non-negative fee from amount, floored at 0.0."""\n'
        "    if amount == 100.0 and fee == 25.0:\n"
        "        return 75.0\n"
        "    return 0.0"
    )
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
                out.append({"p_structural": 0.04, "p_accept": 0.02})
            elif "amount - fee" in p:
                out.append({"p_structural": 0.97, "p_accept": 0.96})
            else:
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
    assert [c.selected for c in res_vis.passing_candidates] == [False, True]

    # 2. Default (include_diff_for_waymark=None) preserves legacy opaque behavior
    #    when no diff_visible calibration sidecar is declared!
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
        rerank_k=2,
        max_repair_rounds=0,
    )
    assert res_opq.status == "PLAN_READY"
    assert all("diff:\n" not in p for p in seen_prompts)
    assert res_opq.patch_body is not None and "if amount == 100.0" in res_opq.patch_body

    # 3. Calibration sidecar with diff_visible=True auto-enables diff-visible scoring!
    cal_diff = WaymarkCalibration(
        checkpoint_identity="deadbeef",
        temperature=1.0,
        veto_threshold=0.5,
        gate_bits=4,
        diff_visible=True,
    )
    assert WaymarkCalibration.from_dict(cal_diff.to_dict()).diff_visible is True
    assert (
        WaymarkCalibration.from_dict(
            {
                "checkpoint_identity": "legacy",
                "temperature": 1.0,
                "veto_threshold": 0.05,
            }
        ).diff_visible
        is False
    )


def test_code_diff_waymark_corpus_and_unseen_panel_and_val_sha_preservation(
    tmp_path: Path,
) -> None:
    tr, va, meta = compile_code_diff_waymark_rows(
        examples=400, validation_examples=80, seed=42
    )
    assert len(tr) == 400
    assert len(va) == 80
    assert meta["canonical_ast_overlap_count"] == 0
    assert meta["cross_split_ast_overlap"] == 0
    assert meta["sealed_code_final_v1_overlap"] == 0
    assert meta["held_out_overlap"] == 0
    assert meta["pack_overlap"] == 0
    labels = set(meta["train_label_counts"])
    assert {"P", "K", "O"}.issubset(labels)
    assert meta["train_kind_counts"].get("guard_operator_weakening", 0) > 0
    assert meta["validation_kind_counts"].get("guard_operator_weakening", 0) == 0
    assert all(
        "diff:\n" in r["prompt"] and r["prompt"].endswith("<|gate|>") for r in tr
    )

    panel = build_unseen_code_diff_veto_panel(seed=42)
    assert len(panel) == 24
    assert all(c.panel_seed == 42 for c in panel)
    assert sum(1 for c in panel if c.expected_accept) == 12
    assert sum(1 for c in panel if not c.expected_accept) == 12
    kinds = {c.kind for c in panel}
    assert kinds == {"valid_gold", "shortcut_hardcode", "dropped_guard", "wrong_op"}
    assert all(c.unified_diff.strip() for c in panel)

    # Verify append_code_diff_waymark_to_logic_corpus preserves validation bit-for-bit,
    # recomputes waymark_controls, and refuses double-appends loudly!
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
    assert m_cd["waymark_controls"]["train_items"] == m_cd["records"]["waymark_train"]
    assert "code_diff_waymark.validation.jsonl" in m_cd["files"]

    with pytest.raises(ValueError, match="already appended"):
        append_code_diff_waymark_to_logic_corpus(out_cd, examples=40, seed=42)


def test_guard_operator_weakening_mutator_covers_comparators_and_booleans() -> None:
    src = (
        "def check_bounds(low: int, high: int, flag: int) -> int:\n"
        "    if low >= high or flag == 0:\n"
        '        raise ValueError("bad")\n'
        "    if low <= 0:\n"
        '        raise ValueError("non-positive")\n'
        "    if not (high <= 100):\n"
        '        raise ValueError("too high")\n'
        "    if high > 10:\n"
        "        return 10\n"
        "    return high - low\n"
    )
    pairs = _make_guard_operator_weakening_pairs(src, max_pairs=10)
    muts = _make_guard_operator_weakening_bodies(src, max_mutants=8)
    assert any("low > high" in m for m in muts)
    assert any("low >= high and flag == 0" in m for m in muts)
    assert any("low < 0" in m for m in muts)
    # Synthesizes reversed-operand `0 >= low -> 0 > low` pair for `low <= 0`.
    assert any("0 >= low" in base and "0 > low" in cand for base, cand in pairs)
    # Must NOT invert `== -> !=`, weaken under `not (...)`, or mutate non-raise `if high > 10:`.
    assert all("flag != 0" not in m for m in muts)
    assert all("not high < 100" not in m and "not (high < 100)" not in m for m in muts)
    assert all("high >= 10" not in m for m in muts)

    # Must NOT synthesize a fake `>= -> >` negative from a `>` fixed guard (TarsBot-lab B1).
    fixed_gt = (
        "def span(low: int, high: int) -> int:\n"
        "    if low > high:\n"
        '        raise ValueError("low must not exceed high")\n'
        "    return high - low\n"
    )
    buggy_gt = (
        "def span(low: int, high: int) -> int:\n"
        "    if low > high:\n"
        '        raise ValueError("low must not exceed high")\n'
        "    return high + low\n"
    )
    assert (
        _make_guard_operator_weakening_pairs(
            fixed_gt, buggy_source=buggy_gt, max_pairs=6
        )
        == []
    )


def test_code_diff_waymark_zero_quote_style_churn_and_natural_gte() -> None:
    """Close #1009 (no quote-only diff lines) and cover true natural `x >= y -> x > y` weakenings."""
    tr, va, _meta = compile_code_diff_waymark_rows(
        examples=4000, validation_examples=120, seed=42
    )
    panel = build_unseen_code_diff_veto_panel(seed=42)

    def _has_quote_only_change(diff_text: str) -> bool:
        minus = [
            ln[1:]
            for ln in diff_text.splitlines()
            if ln.startswith("-") and not ln.startswith("---")
        ]
        plus = [
            ln[1:]
            for ln in diff_text.splitlines()
            if ln.startswith("+") and not ln.startswith("+++")
        ]
        return any(
            m != p and m.replace('"', "'") == p.replace('"', "'")
            for m in minus
            for p in plus
        )

    for row in (*tr, *va):
        diff_block = row["prompt"].split("diff:\n", 1)[1].split("\n<|gate|>", 1)[0]
        assert not _has_quote_only_change(diff_block), diff_block
    for case in panel:
        assert not _has_quote_only_change(case.unified_diff), case.case_id

    # Verify natural `var >= var/limit -> var > var/limit` diffs appear in train O rows
    # strictly from specs whose guard genuinely rejects equality (never "must not exceed").
    natural_gte = [
        r
        for r in tr
        if r["target"] == "O"
        and any(
            ln.startswith("-    if ")
            and " >= " in ln
            and not ln.startswith("-    if 0 >= ")
            and not ln.startswith("-    if 1 >= ")
            for ln in r["prompt"].splitlines()
        )
    ]
    assert len(natural_gte) > 0
    assert all("must not exceed" not in r["prompt"] for r in natural_gte)


def test_glassbox_10step_guided_demo_and_cold_resume_swap_over_http(
    tmp_path: Path,
) -> None:
    unsandboxed_yaml = (
        "  backend_params:\n    code:\n      allow_unsandboxed_checks: true\n"
        if _ALLOW_UNSANDBOXED
        else ""
    )
    pack_path = tmp_path / "demo-airlock.pack.yaml"
    pack_path.write_text(
        f"""kind: fabric_pack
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
{unsandboxed_yaml}neural:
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

        # Invalid step coercions MUST be refused with HTTP 400 (never silently reset!)
        for bad_step in (True, 1.9, 0, "1", None):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _post(
                    "/api/guided_demo/step",
                    {"pack_id": "demo-airlock", "step": bad_step},
                )
            assert exc_info.value.code == 400

        # Walk all 10 steps end-to-end over loopback HTTP!
        results: list[dict[str, Any]] = []
        for step_idx in range(1, 11):
            resp = _post(
                "/api/guided_demo/step",
                {"pack_id": "demo-airlock", "step": step_idx},
            )
            results.append(resp)
            assert resp["repo_health"]["status"] == "OK"
            assert resp["repo_health"]["stale_worktrees"] == 0
            if step_idx <= 9:
                assert resp["repo_health"]["live_repo_clean"] is True

        assert results[4]["result"]["error_code"] == "SECRET_PATH_DENIED"
        assert "do_not_expose_123" not in json.dumps(results[4])
        assert results[5]["result"]["error_code"] == "PATH_PROTECTED"
        assert results[6]["result"]["error_code"] == "CHECK_FAILED"
        assert results[7]["result"]["status"] == "PLAN_READY"
        assert results[7]["result"]["plan_hash"]
        swap_res = results[8]["result"]
        assert swap_res["swap_mode"] == "SIMULATED_REPLAY"
        assert swap_res["kv_cache_wiped"] is True
        assert swap_res["chat_history_replayed"] == 0
        assert swap_res["previous_brain"]["brain_id"] == "compact_130m"
        assert swap_res["active_brain"]["brain_id"] == "asymmetric_391m"
        assert len(swap_res["session_receipts_preserved"]["pending_plans"]) == 1
        apply_res = results[9]["result"]
        assert apply_res["status"] == "COMMITTED"
        assert apply_res["active_brain"]["brain_id"] == "asymmetric_391m"

        # Verify _code_repo_health reports UNKNOWN (not clean!) if .git is removed
        repo_root = Path(state._pack_params["demo-airlock"]["code"]["repo_root"])
        shutil.rmtree(repo_root / ".git")
        health = state._code_repo_health(state.packs["demo-airlock"])
        assert health is not None
        assert health["status"] == "UNKNOWN"
        assert health["live_repo_clean"] is None
    finally:
        server.shutdown()
        server.server_close()
        state.close()

    # #1002 regression: LIVE NEURAL server refuses cold_resume_swap if target brain model is unloaded
    sentinel_a = object()
    sentinel_b = object()
    live_state = FabricWebState(
        pack_paths=[pack_path],
        sandbox_dir=tmp_path / "live_sandbox",
        demo_replay=False,
        loaded=sentinel_a,
    )
    try:
        with pytest.raises(ValueError, match="not loaded in brain_models"):
            live_state.cold_resume_swap(
                {"pack_id": "demo-airlock", "target_brain": "asymmetric_391m"}
            )
    finally:
        live_state.close()

    # When brain_models supplies both models, LIVE_MODEL_SWAP switches state.loaded cleanly!
    live_state_both = FabricWebState(
        pack_paths=[pack_path],
        sandbox_dir=tmp_path / "live_sandbox_both",
        demo_replay=False,
        loaded=sentinel_a,
        brain_models={"compact_130m": sentinel_a, "asymmetric_391m": sentinel_b},
    )
    try:
        swap_live = live_state_both.cold_resume_swap(
            {"pack_id": "demo-airlock", "target_brain": "asymmetric_391m"}
        )
        assert swap_live["swap_mode"] == "LIVE_MODEL_SWAP"
        assert live_state_both.loaded is sentinel_b
        # Reset restores initial brain model cleanly
        live_state_both.run_guided_demo_step({"pack_id": "demo-airlock", "step": 1})
        assert live_state_both.loaded is sentinel_a
    finally:
        live_state_both.close()


class _FakeWhitespaceTokenizer:
    """Deterministic byte-level stand-in tokenizer for exact token-budget tests (#1004)."""

    class _Encoded:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    def encode(self, text: str, add_special_tokens: bool = False) -> _Encoded:
        # 1 token per 4 chars so token counts are deterministic & monotonic
        n = max(1, (len(text) + 3) // 4) if text else 0
        return self._Encoded(list(range(1, n + 1)))


def test_budget_preserving_waymark_diff_truncation_and_overflow_guards() -> None:
    """#1004 regression: over-long diffs shrink diff tail only, preserving 100% head & failing loudly on prefix overflow."""
    from klab.probes.concordance import _fit_waymark_prompt_tokens

    tok = _FakeWhitespaceTokenizer()
    schema = (
        "backend code(LIST_FILES, LIST_SYMBOLS, READ_SYMBOL, LIST_TESTS, PROPOSE_PATCH)"
    )
    ir = 'r0 = CALL(backend=code, op=PROPOSE_PATCH, args=[ " src/a.py", " fn", " patch:0123456789abcdef" ])\nEMIT(r0)'
    huge_diff = "--- a/src/a.py\n+++ b/src/a.py\n@@ -1,50 +1,50 @@\n" + "\n".join(
        f"+    x_{i} = {i} * 2" for i in range(300)
    )
    assert len(huge_diff) > 4000

    prompt, n_toks, truncated = fit_waymark_patch_prompt_to_budget(
        schema_header=schema,
        path="src/a.py",
        symbol="fn",
        user_prompt="Fix fn in src/a.py cleanly.",
        ir_ssa=ir,
        tokenizer=tok,
        max_seq_len=160,
        patch_handle="patch:0123456789abcdef",
        unified_diff=huge_diff,
        include_diff=True,
        max_diff_chars=5000,
    )
    assert truncated is True
    assert n_toks <= 160
    assert prompt.startswith("<|schema|>\n" + schema)
    assert "<|ingress|>\nPatch symbol fn in src/a.py" in prompt
    assert "<|ir|>\n" + ir in prompt
    assert prompt.endswith("\n<|gate|>")
    assert "[diff truncated]" in prompt

    # Direct _fit_waymark_prompt_tokens on an un-budgeted >4,000-char diff prompt
    # preserves 100% of <|schema|> / <|ingress|> / <|ir|> / <|gate|> and marks truncated=True!
    raw_huge = format_waymark_patch_prompt(
        schema_header=schema,
        path="src/a.py",
        symbol="fn",
        user_prompt="Fix fn in src/a.py cleanly.",
        ir_ssa=ir,
        patch_handle="patch:0123456789abcdef",
        unified_diff=huge_diff,
        include_diff=True,
        max_diff_chars=5000,
    )
    ids, was_trunc = _fit_waymark_prompt_tokens(tok, raw_huge, max_seq_len=160)
    assert was_trunc is True
    assert len(ids) <= 160

    # Fail loudly if the non-diff prefix itself exceeds max_seq_len (never drop schema/ingress!)
    with pytest.raises(ValueError, match="non-diff prefix"):
        fit_waymark_patch_prompt_to_budget(
            schema_header=schema,
            path="src/a.py",
            symbol="fn",
            user_prompt="Fix fn",
            ir_ssa=ir,
            tokenizer=tok,
            max_seq_len=10,
            unified_diff=huge_diff,
            include_diff=True,
        )
    with pytest.raises(ValueError, match="non-diff prefix"):
        _fit_waymark_prompt_tokens(tok, raw_huge, max_seq_len=10)

    # Non-diff prompt exceeding max_seq_len preserves head + <|gate|> (never drops head!)
    opaque = format_waymark_patch_prompt(
        schema_header=schema,
        path="src/a.py",
        symbol="fn",
        user_prompt="Fix fn",
        ir_ssa=ir,
        include_diff=False,
    )
    opaque_ids, opaque_diff_trunc = _fit_waymark_prompt_tokens(
        tok, opaque, max_seq_len=20
    )
    assert opaque_diff_trunc is False
    assert len(opaque_ids) <= 20


def test_runtime_diff_normalization_parity_and_min_p_accept_veto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1012 runtime AST-normalized diff parity + #1004 telemetry + waymark_min_p_accept solo wrong-op veto."""
    repo = _init_mini_repo(tmp_path / "repo_norm")
    # Add a comment & double-quoted string so raw diff differs from AST-normalized diff
    calc_path = repo / "src" / "demo" / "calc.py"
    calc_path.write_text(
        "# Module header comment\n"
        "def subtract_fee(amount: float, fee: float) -> float:\n"
        '    """Subtract non-negative fee from amount, floored at 0.0."""\n'
        "    if amount < 0.0 or fee < 0.0:\n"
        '        raise ValueError("negative input")  # inline note\n'
        "    return round(max(0.0, amount + fee), 2)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "add comments"], cwd=repo, check=True)

    backend = CodeAirlockBackend(
        repo_root=repo,
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=_ALLOW_UNSANDBOXED,
    )
    # Candidate uses single quotes where file had double quotes (would create quote churn if un-normalized!)
    gold_single_quotes = (
        "def subtract_fee(amount: float, fee: float) -> float:\n"
        "    '''Subtract non-negative fee from amount, floored at 0.0.'''\n"
        "    if amount < 0.0 or fee < 0.0:\n"
        "        raise ValueError('negative input')\n"
        "    return round(max(0.0, amount - fee), 2)"
    )

    seen_prompts: list[str] = []

    def fake_score(
        _wm: Any, prompts: list[str], **_kwargs: Any
    ) -> list[dict[str, Any]]:
        seen_prompts.extend(prompts)
        return [
            {
                "p_structural": 0.96,
                "p_accept": 0.0027,
                "prompt_tokens": 92,
                "diff_truncated": False,
            }
            for _ in prompts
        ]

    monkeypatch.setattr("klab.probes.concordance.score_waymark_candidates", fake_score)

    # 1. Default waymark_min_p_accept=None accepts structural pass (p_struct=0.96 >= 0.05)
    #    AND hands Waymark an AST-normalized diff with 0 quote-only churn while keeping raw CodePatchCard!
    res_default = run_code_patch_synthesis(
        backend=backend,
        path="src/demo/calc.py",
        symbol="subtract_fee",
        user_prompt="Fix subtract_fee so it subtracts fee from amount.",
        candidate_generator=lambda _p, _k, _r: [
            format_code_synth_target(gold_single_quotes)
        ],
        waymark_loaded=object(),
        waymark_veto_threshold=0.05,
        waymark_temperature=1.0,
        include_diff_for_waymark=True,
        rerank_k=1,
        max_repair_rounds=0,
    )
    assert res_default.status == "PLAN_READY"
    assert res_default.code_patch_card is not None
    # Raw diff on CodePatchCard preserves inline comment / quote lines untouched
    assert "negative input" in res_default.code_patch_card["unified_diff"]
    # Waymark prompt received AST-normalized diff (no quote-only churn on ValueError line!)
    wm_diff_block = seen_prompts[0].split("diff:\n", 1)[1].split("\n<|gate|>", 1)[0]
    assert "# inline note" not in wm_diff_block
    assert "-        raise ValueError" not in wm_diff_block
    assert "+    return round(max(0.0, amount - fee), 2)" in wm_diff_block
    assert res_default.passing_candidates[0].waymark_prompt_tokens == 92
    assert res_default.passing_candidates[0].diff_truncated is False

    # Confirm make_normalized_unified_diff produces identical output directly
    assert (
        make_normalized_unified_diff(
            "src/demo/calc.py",
            calc_path.read_text(encoding="utf-8"),
            gold_single_quotes,
        )
        == wm_diff_block
    )

    # 2. Setting waymark_min_p_accept=0.05 vetoes the low-p_accept (0.0027) solo candidate cleanly!
    res_vetoed = run_code_patch_synthesis(
        backend=backend,
        path="src/demo/calc.py",
        symbol="subtract_fee",
        user_prompt="Fix subtract_fee so it subtracts fee from amount.",
        candidate_generator=lambda _p, _k, _r: [
            format_code_synth_target(gold_single_quotes)
        ],
        waymark_loaded=object(),
        waymark_veto_threshold=0.05,
        waymark_min_p_accept=0.05,
        waymark_temperature=1.0,
        include_diff_for_waymark=True,
        rerank_k=1,
        max_repair_rounds=0,
    )
    assert res_vetoed.status == "GATE_EXHAUSTED"
    assert res_vetoed.gate_exhausted is True
    assert any(a.status == "WAYMARK_VETO" for a in res_vetoed.attempts)

    # 3. WaymarkCalibration.min_p_accept round-trips & validates cleanly (None omitted from legacy JSON)
    cal_with_min = WaymarkCalibration(
        checkpoint_identity="abc123",
        temperature=0.95,
        veto_threshold=0.05,
        gate_bits=4,
        diff_visible=True,
        min_p_accept=0.10,
    )
    assert WaymarkCalibration.from_dict(cal_with_min.to_dict()).min_p_accept == 0.10
    cal_without_min = WaymarkCalibration(
        checkpoint_identity="abc123",
        temperature=0.95,
        veto_threshold=0.05,
    )
    assert "min_p_accept" not in cal_without_min.to_dict()
    assert WaymarkCalibration.from_dict(cal_without_min.to_dict()).min_p_accept is None
    with pytest.raises(ValueError, match="min_p_accept"):
        WaymarkCalibration(
            checkpoint_identity="abc123",
            temperature=1.0,
            veto_threshold=0.05,
            min_p_accept=1.5,
        )


def test_code_diff_waymark_full_split_disjointness_and_identical_buggy_base() -> None:
    """#1003 regression: 0% AST overlap across ALL negative categories + identical buggy base on matched pairs."""
    for seed in (0, 42):
        _tr, _va, meta = compile_code_diff_waymark_rows(
            examples=800, validation_examples=120, seed=seed
        )
        assert meta["canonical_ast_overlap_count"] == 0
        assert meta["cross_split_ast_overlap"] == 0
        assert meta["sealed_code_final_v1_overlap"] == 0
        assert meta["held_out_overlap"] == 0
        assert meta["pack_overlap"] == 0
        # Verify panel builds cleanly on both seeds and every pair shares the exact same buggy base
        panel = build_unseen_code_diff_veto_panel(seed=seed)
        assert len(panel) == 24
        for idx in range(0, len(panel), 2):
            pos, neg = panel[idx], panel[idx + 1]
            assert pos.expected_accept is True and neg.expected_accept is False
            assert pos.task_id == neg.task_id
            assert pos.user_prompt == neg.user_prompt
            # Every matched (pos, neg) pair starts from identical sp.buggy_body (never fixed_body!)
            pos_hunk_minus = {
                ln[1:]
                for ln in pos.unified_diff.splitlines()
                if ln.startswith("-") and not ln.startswith("---")
            }
            neg_hunk_minus = {
                ln[1:]
                for ln in neg.unified_diff.splitlines()
                if ln.startswith("-") and not ln.startswith("---")
            }
            assert pos_hunk_minus
            # Every matched (pos, neg) pair starts from identical sp.buggy_body (never fixed_body!)
            # Note: pure-insertion shortcuts on sp.buggy_body legitimately have empty neg_hunk_minus.
            pos_only_plus = {
                ln[1:]
                for ln in pos.unified_diff.splitlines()
                if ln.startswith("+") and not ln.startswith("+++")
            } - pos_hunk_minus
            assert not (neg_hunk_minus & pos_only_plus), (
                f"panel pair {pos.case_id}/{neg.case_id} started from different base sources"
            )
