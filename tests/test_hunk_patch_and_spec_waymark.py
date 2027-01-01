from __future__ import annotations

import inspect
import json
import types
from pathlib import Path
from typing import Any

import pytest

from klab.corpus.code_diff_waymark import (
    build_unseen_code_diff_veto_panel,
    compile_code_diff_waymark_rows,
)
from klab.corpus.code_synth_corpus import compile_code_synth_corpus
from klab.corpus.exec_verified_bugfix import (
    compile_exec_verified_bugfix_corpus,
    extract_exec_verified_python_repairs,
)
from klab.ir import (
    CodeAirlockBackend,
    ExecutionError,
    apply_hunk_blocks_to_span,
    build_minimal_hunk_payload,
    encode_hunk_payload,
    extract_fenced_patch_or_hunk,
    extract_symbol_spec,
    fit_waymark_patch_prompt_to_budget,
    format_code_synth_hunk_target,
    format_waymark_patch_prompt,
    is_hunk_payload,
    materialize_seed_git_repo,
    parse_hunk_blocks,
    run_code_patch_synthesis,
    verify_patch_with_hidden_oracles,
)
from klab.ir.calibration import WaymarkCalibration


def _seed_demo_repo(tmp_path: Path) -> Path:
    return materialize_seed_git_repo(
        {
            "src/mod/calc.py": (
                "def compute_net(amount: float, rate: float) -> float:\n"
                '    """Return net value after subtracting rate percentage; rejects negative amount."""\n'
                "    if amount < 0.0:\n"
                '        raise ValueError("negative amount")\n'
                "    if rate < 0.0:\n"
                '        raise ValueError("negative rate")\n'
                "    scaled = amount * (1.0 + rate / 100.0)\n"
                "    return round(scaled, 2)\n"
            ),
            "tests/test_calc.py": (
                "import pytest\n"
                "from mod.calc import compute_net\n\n"
                "def test_compute_net() -> None:\n"
                "    assert compute_net(100.0, 20.0) == 80.0\n"
                "    with pytest.raises(ValueError):\n"
                "        compute_net(-1.0, 10.0)\n"
            ),
        },
        tmp_path / "repo",
        overwrite=True,
    )


def test_hunk_parsing_application_and_error_codes() -> None:
    raw = (
        "<|hunk|>\n"
        "<<<OLD\n"
        "    scaled = amount * (1.0 + rate / 100.0)\n"
        "===\n"
        "    scaled = amount * (1.0 - rate / 100.0)\n"
        ">>>\n"
        "<|/hunk|>"
    )
    kind, inner = extract_fenced_patch_or_hunk(raw)
    assert kind == "hunk"
    blocks = parse_hunk_blocks(inner)
    assert blocks == [
        (
            "    scaled = amount * (1.0 + rate / 100.0)",
            "    scaled = amount * (1.0 - rate / 100.0)",
        )
    ]
    encoded = encode_hunk_payload(inner)
    assert is_hunk_payload(encoded)

    # Reject mixed fences and malformed hunk structure.
    with pytest.raises(ExecutionError) as exc_mix:
        extract_fenced_patch_or_hunk(
            "<|hunk|>\n<<<OLD\nx\n===\ny\n>>>\n<|/hunk|><|patch|>x<|/patch|>"
        )
    assert exc_mix.value.code == "PATCH_FENCE_INVALID"

    with pytest.raises(ExecutionError) as exc_empty:
        extract_fenced_patch_or_hunk("<|hunk|>\n<<<OLD\n   \n===\ny\n>>>\n<|/hunk|>")
    assert exc_empty.value.code == "PATCH_FENCE_INVALID"

    # HUNK_NOT_FOUND on indentation mismatch or absent line.
    span = "def f(x):\n    y = x + 1\n    y = x + 1\n    return y\n"
    with pytest.raises(ExecutionError) as exc_nf:
        apply_hunk_blocks_to_span(span, "<<<OLD\n  y = x + 1\n===\n  y = x + 2\n>>>")
    assert exc_nf.value.code == "HUNK_NOT_FOUND"

    # AMBIGUOUS_HUNK when OLD occurs > 1 times.
    with pytest.raises(ExecutionError) as exc_amb:
        apply_hunk_blocks_to_span(
            span, "<<<OLD\n    y = x + 1\n===\n    y = x + 2\n>>>"
        )
    assert exc_amb.value.code == "AMBIGUOUS_HUNK"

    # Minimal hunk builder expands context cleanly to resolve duplicate lines.
    buggy_long = "\n".join(
        [
            "def long_fn(items: list[int]) -> int:",
            "    total = 0",
            *[f"    total += {i}" for i in range(1, 15)],
            "    step = 1",
            "    total += step",
            "    step = 1",
            "    total -= step",
            *[f"    total += {i}" for i in range(15, 30)],
            "    return total",
        ]
    )
    fixed_long = buggy_long.replace("    total -= step", "    total += step * 2")
    minimal = build_minimal_hunk_payload(buggy_long, fixed_long, context_lines=1)
    assert len(minimal.splitlines()) < 12
    assert apply_hunk_blocks_to_span(buggy_long, minimal).rstrip("\n") == fixed_long


def test_hunk_propose_verify_hidden_oracle_and_feedback(tmp_path: Path) -> None:
    repo = _seed_demo_repo(tmp_path)
    be = CodeAirlockBackend(
        repo_root=repo,
        toolchain="python",
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=True,
    )
    hunk_payload = encode_hunk_payload(
        "<<<OLD\n"
        "    scaled = amount * (1.0 + rate / 100.0)\n"
        "===\n"
        "    scaled = amount * (1.0 - rate / 100.0)\n"
        ">>>"
    )
    handle = be.payload_store.put(hunk_payload)
    assert handle.startswith("patch:")

    plan = be.propose("PROPOSE_PATCH", ("src/mod/calc.py", "compute_net", handle))
    assert plan["field"] == "compute_net"
    assert be.last_patch_card is not None and be.last_patch_card.passed
    assert (
        "-    scaled = amount * (1.0 + rate / 100.0)" in be.last_patch_card.unified_diff
    )
    assert (
        "+    scaled = amount * (1.0 - rate / 100.0)" in be.last_patch_card.unified_diff
    )

    # Hidden oracle verification works transparently on hunk handles.
    ok, _outcomes = verify_patch_with_hidden_oracles(
        be,
        op="PROPOSE_PATCH",
        args=("src/mod/calc.py", "compute_net", handle),
        hidden_test_files={
            "tests/test_hidden_calc.py": (
                "from mod.calc import compute_net\n"
                "def test_hidden() -> None:\n"
                "    assert compute_net(200.0, 25.0) == 150.0\n"
            )
        },
    )
    assert ok is True

    # Missing hunk fails closed with HUNK_NOT_FOUND + NormalizedStepFeedback.
    bad_h = be.payload_store.put(
        encode_hunk_payload("<<<OLD\n    does_not_exist = 1\n===\n    x = 2\n>>>")
    )
    with pytest.raises(ExecutionError) as exc_nf:
        be.propose("PROPOSE_PATCH", ("src/mod/calc.py", "compute_net", bad_h))
    assert exc_nf.value.code == "HUNK_NOT_FOUND"
    assert getattr(exc_nf.value, "normalized_feedback", None) is not None

    # Invalid syntax produced by hunk fails closed with SYNTAX_ERROR.
    syn_h = be.payload_store.put(
        encode_hunk_payload(
            "<<<OLD\n"
            "    scaled = amount * (1.0 + rate / 100.0)\n"
            "===\n"
            "    scaled = amount * (1.0 - rate / 100.0\n"
            ">>>"
        )
    )
    with pytest.raises(ExecutionError) as exc_syn:
        be.propose("PROPOSE_PATCH", ("src/mod/calc.py", "compute_net", syn_h))
    assert exc_syn.value.code == "SYNTAX_ERROR"
    assert getattr(exc_syn.value, "normalized_feedback", None) is not None


def test_extract_symbol_spec_and_budget_protection() -> None:
    src = (
        "def clamp_val(x: float, limit: float = 10.0) -> float:\n"
        '    """Clamp x into [0.0, limit]; raises ValueError when limit <= 0."""\n'
        "    if limit <= 0.0:\n"
        '        raise ValueError("bad limit")\n'
        "    return max(0.0, min(limit, x))\n"
    )
    spec = extract_symbol_spec(src, "clamp_val", max_chars=400)
    assert spec.startswith("def clamp_val(x: float, limit: float=10.0) -> float:")
    assert "Clamp x into [0.0, limit]" in spec
    assert extract_symbol_spec("def broken(:", "broken") == ""

    class _CharTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> Any:
            return types.SimpleNamespace(ids=list(text.encode("utf-8")))

    long_diff = "\n".join([f"+    x_{i} = {i}" for i in range(120)])
    prompt, n_toks, truncated = fit_waymark_patch_prompt_to_budget(
        schema_header="backend code(PROPOSE_PATCH)",
        path="src/mod/calc.py",
        symbol="clamp_val",
        user_prompt="Fix clamp_val",
        ir_ssa='r0 = CALL(backend=code, op=PROPOSE_PATCH, args=[ " src/mod/calc.py", " clamp_val", " patch:0123456789abcdef" ])\nEMIT(r0)',
        tokenizer=_CharTok(),
        max_seq_len=520,
        patch_handle="patch:0123456789abcdef",
        symbol_spec=spec,
        unified_diff=long_diff,
        include_diff=True,
    )
    assert truncated is True
    assert n_toks <= 520
    assert "spec:\n" in prompt
    assert spec in prompt
    assert prompt.endswith("\n<|gate|>")

    # Calibration sidecar spec_visible round-trip.
    cal = WaymarkCalibration(
        checkpoint_identity="abc123",
        temperature=0.95,
        veto_threshold=0.05,
        diff_visible=True,
        spec_visible=True,
        min_p_accept=0.10,
    )
    cal2 = WaymarkCalibration.from_dict(cal.to_dict())
    assert cal2.spec_visible is True
    assert cal2.diff_visible is True
    assert cal2.min_p_accept == pytest.approx(0.10)


def test_run_code_patch_synthesis_hunk_default_512_and_policy3_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sig = inspect.signature(run_code_patch_synthesis)
    assert sig.parameters["max_new_tokens"].default == 512

    repo = _seed_demo_repo(tmp_path)
    be = CodeAirlockBackend(
        repo_root=repo,
        toolchain="python",
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=True,
    )
    seen_synth_prompts: list[str] = []
    seen_wm_prompts: list[str] = []

    def _gen(prompt: str, k: int, round_idx: int) -> list[str]:
        seen_synth_prompts.append(prompt)
        if round_idx == 0:
            # Round 0: shortcut hunk that passes visible test but will be flagged by Policy 3
            return [
                format_code_synth_hunk_target(
                    "<<<OLD\n"
                    "    scaled = amount * (1.0 + rate / 100.0)\n"
                    "===\n"
                    "    scaled = 80.0 if amount == 100.0 else amount * (1.0 - rate / 100.0)\n"
                    ">>>"
                )
            ]
        # Round 1: clean general hunk
        return [
            format_code_synth_hunk_target(
                "<<<OLD\n"
                "    scaled = amount * (1.0 + rate / 100.0)\n"
                "===\n"
                "    scaled = amount * (1.0 - rate / 100.0)\n"
                ">>>"
            )
        ]

    def _fake_score(
        waymark_loaded: Any, prompts: list[str], **kwargs: Any
    ) -> list[dict[str, Any]]:
        seen_wm_prompts.extend(prompts)
        out = []
        for p in prompts:
            if "80.0 if amount == 100.0" in p:
                out.append(
                    {
                        "p_structural": 0.95,
                        "p_accept": 0.01,
                        "prompt_tokens": 120,
                        "diff_truncated": False,
                    }
                )
            else:
                out.append(
                    {
                        "p_structural": 0.99,
                        "p_accept": 0.92,
                        "prompt_tokens": 120,
                        "diff_truncated": False,
                    }
                )
        return out

    monkeypatch.setattr("klab.probes.concordance.score_waymark_candidates", _fake_score)
    dummy_wm = types.SimpleNamespace(identity={"checkpoint_sha256": "deadbeef"})
    cal = WaymarkCalibration(
        checkpoint_identity="deadbeef",
        temperature=1.0,
        veto_threshold=0.05,
        diff_visible=True,
        spec_visible=True,
        min_p_accept=0.10,
    )

    res = run_code_patch_synthesis(
        backend=be,
        path="src/mod/calc.py",
        symbol="compute_net",
        user_prompt="Fix compute_net so rate reduces amount.",
        candidate_generator=_gen,
        waymark_loaded=dummy_wm,
        waymark_calibration=cal,
        rerank_k=1,
        max_repair_rounds=1,
    )
    assert res.status == "PLAN_READY"
    assert res.rounds_used == 2
    assert res.passing_candidates[0].payload_kind == "hunk"
    assert "WAYMARK_VETO" in seen_synth_prompts[1]
    assert "spec/guard incomplete; p_accept=0.0100" in seen_synth_prompts[1]
    assert all("spec:\ndef compute_net(" in p for p in seen_wm_prompts)

    # When round 1 also fails min_p_accept, Policy 3 fails closed with GATE_EXHAUSTED.
    res_fail = run_code_patch_synthesis(
        backend=be,
        path="src/mod/calc.py",
        symbol="compute_net",
        user_prompt="Fix compute_net so rate reduces amount.",
        candidate_generator=lambda p, k, r: [
            format_code_synth_hunk_target(
                "<<<OLD\n"
                "    scaled = amount * (1.0 + rate / 100.0)\n"
                "===\n"
                "    scaled = 80.0 if amount == 100.0 else amount * (1.0 - rate / 100.0)\n"
                ">>>"
            )
        ],
        waymark_loaded=dummy_wm,
        waymark_calibration=cal,
        rerank_k=1,
        max_repair_rounds=1,
    )
    assert res_fail.status == "GATE_EXHAUSTED"
    assert res_fail.rounds_used == 2
    assert res_fail.gate_exhausted is True


def test_code_diff_waymark_emits_identical_spec_and_panel_specs() -> None:
    train_rows, val_rows, meta = compile_code_diff_waymark_rows(
        examples=64, validation_examples=24, seed=42, include_spec=True
    )
    assert meta["include_spec"] is True
    assert meta["canonical_ast_overlap_count"] == 0
    assert all("\nspec:\n" in r["prompt"] for r in train_rows)
    assert all("\nspec:\n" in r["prompt"] for r in val_rows)

    panel = build_unseen_code_diff_veto_panel(seed=42)
    assert len(panel) == 24
    # Matched valid/invalid pairs carry the exact same symbol_spec from buggy_body.
    for idx in range(0, 24, 2):
        assert panel[idx].symbol_spec
        assert panel[idx].symbol_spec == panel[idx + 1].symbol_spec
        p_valid = format_waymark_patch_prompt(
            schema_header=panel[idx].schema_header,
            path=panel[idx].path,
            symbol=panel[idx].symbol,
            user_prompt=panel[idx].user_prompt,
            ir_ssa=panel[idx].ir_ssa,
            patch_handle=panel[idx].patch_handle,
            symbol_spec=panel[idx].symbol_spec,
            unified_diff=panel[idx].unified_diff,
            include_diff=True,
        )
        assert "\nspec:\n" in p_valid


def test_scaled_exec_extractor_doctest_unittest_parallel_and_hunk_corpus(
    tmp_path: Path,
) -> None:
    # Build a synthetic local JSONL containing doctest, unittest.TestCase, and 25-line assert modules.
    doctest_mod = (
        "def weighted_clamp_score(vals: list[int], cap: int) -> int:\n"
        '    """Sum positive values capped at cap.\n'
        "    >>> weighted_clamp_score([2, 5, 9], 6)\n"
        "    13\n"
        "    >>> weighted_clamp_score([-3, 4], 5)\n"
        "    4\n"
        '    """\n'
        "    acc = 0\n"
        "    for v in vals:\n"
        "        if v > 0:\n"
        "            acc += min(v, cap)\n"
        "    return acc\n"
    )
    unittest_mod = (
        "import unittest\n\n"
        "def tiered_rebate_cents(subtotal: int, tier: int) -> int:\n"
        '    """Compute tiered rebate in cents."""\n'
        "    if subtotal <= 0:\n"
        "        return 0\n"
        "    if tier >= 2:\n"
        "        return (subtotal * 15) // 100\n"
        "    if tier == 1:\n"
        "        return (subtotal * 8) // 100\n"
        "    return (subtotal * 2) // 100\n\n"
        "class TestTieredRebate(unittest.TestCase):\n"
        "    def test_tiers(self) -> None:\n"
        "        self.assertEqual(tiered_rebate_cents(200, 2), 30)\n"
        "        self.assertEqual(tiered_rebate_cents(200, 1), 16)\n"
        "        self.assertEqual(tiered_rebate_cents(200, 0), 4)\n"
        'if __name__ == "__main__":\n'
        "    unittest.main()\n"
    )
    src_jsonl = tmp_path / "sample_py.jsonl"
    src_jsonl.write_text(
        "\n".join(json.dumps({"text": t}) for t in (doctest_mod, unittest_mod)) + "\n",
        encoding="utf-8",
    )

    pairs_1, stats_1 = extract_exec_verified_python_repairs(
        [src_jsonl], seed=42, timeout_s=15.0, workers=1
    )
    pairs_2, stats_2 = extract_exec_verified_python_repairs(
        [src_jsonl], seed=42, timeout_s=15.0, workers=2
    )
    assert stats_1["unique_exec_functions"] == 2
    assert stats_2["unique_exec_functions"] == 2
    assert stats_1["check_kind_counts"] == {"doctest": 1, "unittest": 1}
    assert [p.pair_id for p in pairs_1] == [p.pair_id for p in pairs_2]

    out_exec = tmp_path / "exec_hunk_out"
    m_exec = compile_exec_verified_bugfix_corpus(
        [src_jsonl],
        out_exec,
        seed=42,
        timeout_s=15.0,
        workers=2,
        hunk_fraction=1.0,
        exec_repeat=1,
    )
    assert m_exec["exec_target_format_counts"].get("hunk", 0) > 0
    assert m_exec["canonical_ast_overlap_count"] == 0

    out_synth = tmp_path / "synth_hunk_out"
    m_synth = compile_code_synth_corpus(
        out_synth, examples=120, seed=42, hunk_fraction=0.8
    )
    assert m_synth["target_format_counts"].get("hunk", 0) > 0
    assert m_synth["target_format_counts"].get("patch", 0) > 0
    assert m_synth["canonical_ast_overlap_count"] == 0


def test_zero_domain_strings_in_core_ir_and_exec_extractor() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "klab"
    targets = [
        root / "ir" / "code_airlock.py",
        root / "ir" / "code_synthesizer.py",
        root / "ir" / "workflow.py",
        root / "ir" / "backends.py",
        root / "ir" / "openapi.py",
        root / "ir" / "waypath.py",
        root / "ir" / "foraging.py",
        root / "corpus" / "exec_verified_bugfix.py",
    ]
    forbidden = (
        "apply_discount",
        "clamp_discount_pct",
        "mean_latency_ms",
        "chembl",
        "pubmed",
        "biotech-bench",
        "lab-repo",
        "ops-deploy",
    )
    for fp in targets:
        text = fp.read_text(encoding="utf-8").lower()
        for needle in forbidden:
            assert needle not in text, f"domain string {needle!r} leaked into {fp.name}"
