from __future__ import annotations

import inspect
import json
import types
from pathlib import Path
from typing import Any

import pytest

from klab.corpus.code_diff_waymark import (
    _make_guard_replacement_triples,
    append_code_diff_waymark_to_logic_corpus,
    build_unseen_code_diff_veto_panel,
    compile_code_diff_waymark_rows,
)
from klab.corpus.code_synth_corpus import (
    CodeSynthTaskSpec,
    canonical_python_ast_digest,
    compile_code_synth_corpus,
)
from klab.corpus.exec_verified_bugfix import (
    compile_exec_verified_bugfix_corpus,
    extract_exec_verified_python_repairs,
    load_exec_verified_pairs_jsonl,
)
from klab.corpus.real_bugfix_corpus import _extract_row_ast_digests
from klab.ir import (
    CodeAirlockBackend,
    ExecutionError,
    apply_hunk_blocks_to_span,
    build_line_range_hunk_payload,
    build_localized_line_range_hunk_payload,
    build_minimal_hunk_payload,
    classify_python_defect_class,
    encode_hunk_payload,
    extract_fenced_patch_or_hunk,
    extract_hunk_base_blob_sha256,
    extract_symbol_spec,
    fit_waymark_patch_prompt_to_budget,
    format_code_synth_hunk_target,
    format_code_synth_prompt,
    format_numbered_symbol_source,
    format_waymark_patch_prompt,
    is_hunk_payload,
    materialize_seed_git_repo,
    parse_hunk_blocks,
    parse_hunk_operations,
    run_code_patch_synthesis,
    strip_numbered_symbol_source,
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
    assert len(res.passing_candidates) == 2
    assert res.passing_candidates[0].round_index == 0
    assert res.passing_candidates[0].selected is False
    assert res.passing_candidates[1].round_index == 1
    assert res.passing_candidates[1].selected is True
    assert res.passing_candidates[1].payload_kind == "hunk"
    assert "WAYMARK_VETO" in seen_synth_prompts[1]
    assert (
        "low_accept: p_accept=0.0100 < min_p_accept=0.1000 (p_structural=0.9500)"
        in seen_synth_prompts[1]
    )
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
    assert meta["missing_spec_count"] == 0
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


def test_propose_patch_rejects_symbol_boundary_violation_hunk_and_full_patch(
    tmp_path: Path,
) -> None:
    """B1 regression: hunk and full-body PROPOSE_PATCH cannot add sibling methods outside target symbol."""
    repo = materialize_seed_git_repo(
        {
            "src/mod/__init__.py": "",
            "src/mod/box.py": (
                "class CounterBox:\n"
                "    def score(self, x: int) -> int:\n"
                '        """Double x."""\n'
                "        return x + 1\n\n"
                "    def keep(self) -> int:\n"
                "        return 7\n"
            ),
            "tests/test_box.py": (
                "from mod.box import CounterBox\n\n"
                "def test_box() -> None:\n"
                "    assert CounterBox().score(4) == 8\n"
                "    assert CounterBox().keep() == 7\n"
            ),
        },
        tmp_path / "box_repo",
        overwrite=True,
    )
    be = CodeAirlockBackend(
        repo_root=repo,
        toolchain="python",
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=True,
    )

    # 1. Hunk keeping the return line and appending a new sibling method at class indentation -> rejected!
    evil_hunk = encode_hunk_payload(
        "<<<OLD\n"
        "        return x + 1\n"
        "===\n"
        "        return x * 2\n\n"
        "    def smuggled_sibling(self) -> int:\n"
        "        return 99\n"
        ">>>"
    )
    h_hunk = be.payload_store.put(evil_hunk)
    with pytest.raises(ExecutionError) as exc_h:
        be.propose("PROPOSE_PATCH", ("src/mod/box.py", "CounterBox.score", h_hunk))
    assert exc_h.value.code == "SYMBOL_BOUNDARY_VIOLATION"

    # 2. Full-body patch attempting the same sibling injection -> also rejected!
    evil_full = (
        "    def score(self, x: int) -> int:\n"
        '        """Double x."""\n'
        "        return x * 2\n\n"
        "    def smuggled_sibling(self) -> int:\n"
        "        return 99\n"
    )
    h_full = be.payload_store.put(evil_full)
    with pytest.raises(ExecutionError) as exc_f:
        be.propose("PROPOSE_PATCH", ("src/mod/box.py", "CounterBox.score", h_full))
    assert exc_f.value.code == "SYMBOL_BOUNDARY_VIOLATION"

    # 3. Clean hunk editing only CounterBox.score -> succeeds!
    clean_hunk = encode_hunk_payload(
        "<<<OLD\n        return x + 1\n===\n        return x * 2\n>>>"
    )
    h_ok = be.payload_store.put(clean_hunk)
    diff = be.propose("PROPOSE_PATCH", ("src/mod/box.py", "CounterBox.score", h_ok))
    assert diff["field"] == "CounterBox.score"


def test_exec_verified_doctest_preserves_native_bool_int_semantics(
    tmp_path: Path,
) -> None:
    """B2 regression: native doctest rejects True vs 1; extractor must never certify broken gold."""
    broken_bool_int = (
        "def zeta_value(x: int) -> int:\n"
        '    """Check zero flag.\n'
        "    >>> zeta_value(0)\n"
        "    True\n"
        "    >>> zeta_value(2)\n"
        "    False\n"
        '    """\n'
        "    return 1 if x == 0 else 0\n"
    )
    valid_doctest = (
        "def double_step(n: int) -> int:\n"
        '    """Return twice n plus 1.\n'
        "    >>> double_step(3)\n"
        "    7\n"
        "    >>> double_step(0)\n"
        "    1\n"
        '    """\n'
        "    return n * 2 + 1\n"
    )
    src_jsonl = tmp_path / "doctest_bool_int.jsonl"
    src_jsonl.write_text(
        "\n".join(json.dumps({"text": t}) for t in (broken_bool_int, valid_doctest))
        + "\n",
        encoding="utf-8",
    )

    pairs, stats = extract_exec_verified_python_repairs(
        [src_jsonl], seed=42, timeout_s=15.0, workers=1
    )
    assert stats["unique_exec_functions"] == 1
    assert {p.symbol for p in pairs} == {"double_step"}
    assert "zeta_value" not in {p.symbol for p in pairs}
    assert stats["check_kind_counts"] == {"doctest": 1}


def test_compile_code_synth_hunk_fraction_preserves_prompts_modes_and_gold_bodies(
    tmp_path: Path,
) -> None:
    """B3 regression: --hunk-fraction changes ONLY target format, preserving prompts, modes, splits, and gold bodies."""
    out_patch = tmp_path / "synth_p0"
    out_hunk = tmp_path / "synth_p8"
    m0 = compile_code_synth_corpus(out_patch, examples=120, seed=42, hunk_fraction=0.0)
    m8 = compile_code_synth_corpus(out_hunk, examples=120, seed=42, hunk_fraction=0.8)

    assert m0["mode_counts"] == m8["mode_counts"]
    assert m0["category_counts"] == m8["category_counts"]
    assert m8["target_format_counts"].get("hunk", 0) > 0
    assert m8["target_format_counts"].get("patch", 0) > 0

    for split_file in ("code_synth.train.jsonl", "code_synth.validation.jsonl"):
        r0 = [
            json.loads(ln)
            for ln in (out_patch / split_file).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        r8 = [
            json.loads(ln)
            for ln in (out_hunk / split_file).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert [row["prompt"] for row in r0] == [row["prompt"] for row in r8]

        for row0, row8 in zip(r0, r8, strict=True):
            kind0, gold0 = extract_fenced_patch_or_hunk(row0["target"])
            assert kind0 == "patch"
            kind8, body8 = extract_fenced_patch_or_hunk(row8["target"])
            if kind8 == "patch":
                assert body8.rstrip("\n") == gold0.rstrip("\n")
            else:
                # Extract the source block from prompt (stripping L<n>| prefixes) and
                # verify hunk decodes to the exact gold body.
                prompt_text = row8["prompt"]
                src_block = strip_numbered_symbol_source(
                    prompt_text.split("\nsource:\n", 1)[1].split("\ntests:\n", 1)[0]
                )
                applied = apply_hunk_blocks_to_span(src_block, body8)
                assert applied.rstrip("\n") == gold0.rstrip("\n")


def test_extract_symbol_spec_handles_indented_methods_classes_and_absent_symbol(
    tmp_path: Path,
) -> None:
    """NB1 regression: dedent GET_SYMBOL methods, match classes/qualified targets, never substitute unrelated fn."""
    full_src = (
        "class CounterBox:\n"
        '    """Tracks integer scores."""\n\n'
        "    def score(self, x: int) -> int:\n"
        '        """Double x cleanly."""\n'
        "        return x * 2\n\n"
        "def other(a: int) -> int:\n"
        '    """Unrelated helper."""\n'
        "    return a + 1\n"
    )
    repo = materialize_seed_git_repo(
        {"src/mod/box.py": full_src}, tmp_path / "spec_repo", overwrite=True
    )
    be = CodeAirlockBackend(repo_root=repo, toolchain="python", checks=("syntax",))
    get_out = be.call("GET_SYMBOL", ("src/mod/box.py", "CounterBox.score"))
    # Strip leading "path:start-end\n" header returned by GET_SYMBOL.
    method_snippet = get_out.split("\n", 1)[1]

    spec_indented = extract_symbol_spec(method_snippet, "CounterBox.score")
    assert spec_indented.startswith("def score(self, x: int) -> int:")
    assert "Double x cleanly." in spec_indented

    spec_qualified = extract_symbol_spec(full_src, "CounterBox.score")
    assert spec_qualified == spec_indented

    spec_cls = extract_symbol_spec(full_src, "CounterBox")
    assert spec_cls.startswith("class CounterBox:")
    assert "Tracks integer scores." in spec_cls

    # Absent symbol MUST return empty string, never substituting `other`.
    assert extract_symbol_spec(full_src, "missing_symbol") == ""
    assert extract_symbol_spec(method_snippet, "CounterBox.other") == ""


def test_policy3_structural_vs_low_accept_feedback_and_pool_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NB2 regression: distinguish structural veto from low_accept and retain earlier passing pool on retry failure."""
    repo = _seed_demo_repo(tmp_path)
    be = CodeAirlockBackend(
        repo_root=repo,
        toolchain="python",
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=True,
    )
    seen_prompts: list[str] = []

    def _gen(prompt: str, k: int, round_idx: int) -> list[str]:
        seen_prompts.append(prompt)
        if round_idx == 0:
            return [
                format_code_synth_hunk_target(
                    "<<<OLD\n"
                    "    scaled = amount * (1.0 + rate / 100.0)\n"
                    "===\n"
                    "    scaled = amount * (1.0 - rate / 100.0)\n"
                    ">>>"
                )
            ]
        # Malformed second candidate (missing fence)
        return ["not a fenced patch or hunk"]

    monkeypatch.setattr(
        "klab.probes.concordance.score_waymark_candidates",
        lambda waymark_loaded, prompts, **kwargs: [
            {
                "p_structural": 0.80,
                "p_accept": 0.70,
                "prompt_tokens": 100,
                "diff_truncated": False,
            }
            for _ in prompts
        ],
    )
    dummy_wm = types.SimpleNamespace(identity={"checkpoint_sha256": "deadbeef"})
    cal = WaymarkCalibration(
        checkpoint_identity="deadbeef",
        temperature=1.0,
        veto_threshold=0.90,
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
    assert res.status == "PATCH_FENCE_INVALID"
    assert res.rounds_used == 2
    assert (
        "structural_veto: p_structural=0.8000 < threshold=0.9000 (p_accept=0.7000)"
        in seen_prompts[1]
    )
    assert "spec/guard incomplete" not in seen_prompts[1]
    # Earlier round's vetoed passing candidate record is preserved on final result.
    assert len(res.passing_candidates) == 1
    assert res.passing_candidates[0].round_index == 0
    assert res.passing_candidates[0].selected is False
    assert res.passing_candidates[0].p_structural == pytest.approx(0.80)
    assert res.passing_candidates[0].p_accept == pytest.approx(0.70)


def test_compile_logic_cli_code_diff_include_spec_flag() -> None:
    """NB3 regression: expose explicit --code-diff-include-spec / --no-code-diff-include-spec on compile-logic."""
    from klab.cli.main import build_parser

    parser = build_parser()
    args_default = parser.parse_args(
        [
            "corpus",
            "compile-logic",
            "--output",
            "/tmp/out",
            "--include-code-diff-waymark",
        ]
    )
    assert args_default.code_diff_include_spec is True

    args_off = parser.parse_args(
        [
            "corpus",
            "compile-logic",
            "--output",
            "/tmp/out",
            "--include-code-diff-waymark",
            "--no-code-diff-include-spec",
        ]
    )
    assert args_off.code_diff_include_spec is False


def test_standalone_exec_verified_groups_split_by_gold_ast_digest(
    tmp_path: Path,
) -> None:
    """NB4 regression: standalone extraction groups train/val by gold canonical AST digest (0 cross-split leakage)."""
    mod_a = (
        "def running_weighted_total(items: list[int], scale: int, floor_val: int) -> int:\n"
        '    """Accumulate scaled items above floor_val."""\n'
        "    acc = 0\n"
        "    for idx, val in enumerate(items):\n"
        "        if val >= floor_val:\n"
        "            acc += (val - floor_val) * scale + idx\n"
        "    return acc\n\n"
        "assert running_weighted_total([1, 5, 8], 2, 4) == 13\n"
        "assert running_weighted_total([0, 2], 3, 5) == 0\n"
        "assert running_weighted_total([4, 6], 1, 4) == 3\n"
    )
    src_single = tmp_path / "single_fn.jsonl"
    src_single.write_text(json.dumps({"text": mod_a}) + "\n", encoding="utf-8")

    # 1 function with multiple mutants -> all rows stay in train, 0 cross-split overlap!
    out_single = tmp_path / "out_single"
    m_single = compile_exec_verified_bugfix_corpus(
        [src_single], out_single, seed=42, timeout_s=15.0, exec_repeat=1
    )
    assert m_single["canonical_ast_overlap_count"] == 0
    assert m_single["records"]["validation"] == 0
    assert m_single["records"]["train"] >= 2

    # 2 distinct functions -> 1 group in train, 1 group in val, 0 shared symbols/digests!
    mod_b = (
        "def tiered_surcharge(subtotal: int, tier: int) -> int:\n"
        '    """Compute tiered surcharge in integer cents."""\n'
        "    if subtotal <= 0:\n"
        "        return 0\n"
        "    if tier >= 2:\n"
        "        return (subtotal * 15) // 100\n"
        "    if tier == 1:\n"
        "        return (subtotal * 8) // 100\n"
        "    return (subtotal * 2) // 100\n\n"
        "assert tiered_surcharge(200, 2) == 30\n"
        "assert tiered_surcharge(200, 1) == 16\n"
        "assert tiered_surcharge(200, 0) == 4\n"
    )
    src_two = tmp_path / "two_fns.jsonl"
    src_two.write_text(
        "\n".join(json.dumps({"text": m}) for m in (mod_a, mod_b)) + "\n",
        encoding="utf-8",
    )
    out_two = tmp_path / "out_two"
    m_two = compile_exec_verified_bugfix_corpus(
        [src_two], out_two, seed=42, timeout_s=15.0, exec_repeat=1
    )
    assert m_two["canonical_ast_overlap_count"] == 0
    assert m_two["records"]["train"] >= 2
    assert m_two["records"]["validation"] >= 2
    tr_syms = {
        json.loads(ln)["prompt"].split("\nsymbol: ", 1)[1].splitlines()[0]
        for ln in (out_two / "code_synth.train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    }
    va_syms = {
        json.loads(ln)["prompt"].split("\nsymbol: ", 1)[1].splitlines()[0]
        for ln in (out_two / "code_synth.validation.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    }
    assert tr_syms.isdisjoint(va_syms)


def test_line_numbered_prompt_and_line_range_hunk_abi_and_safety(
    tmp_path: Path,
) -> None:
    """Rung 35 Gate 1.1: L1| numbering, <<<Lstart-Lend / <<<Ln / <<<Ln+, deletion, bottom-up multi-hunk, & strict errors."""
    buggy = (
        "def compute_net(amount: float, rate: float) -> float:\n"
        '    """Return net value after subtracting rate percentage."""\n'
        "    if amount < 0.0:\n"
        '        raise ValueError("negative amount")\n'
        "    unused = 1\n"
        "    scaled = amount * (1.0 + rate / 100.0)\n"
        "    return round(scaled, 2)\n"
    )
    numbered = format_numbered_symbol_source(buggy)
    assert (
        numbered.splitlines()[0]
        == "L1| def compute_net(amount: float, rate: float) -> float:"
    )
    assert numbered.splitlines()[4] == "L5|     unused = 1"
    assert numbered.splitlines()[6] == "L7|     return round(scaled, 2)"
    assert strip_numbered_symbol_source(numbered) == buggy.rstrip("\n")

    prompt_num = format_code_synth_prompt(
        path="src/mod/calc.py",
        symbol="compute_net",
        symbol_source=buggy,
        helper_source="MAX_RATE = 50.0",
        user_prompt="Fix compute_net.",
        number_symbol_lines=True,
    )
    assert "\nhelpers:\nMAX_RATE = 50.0\nsource:\nL1| def compute_net(" in prompt_num
    prompt_raw = format_code_synth_prompt(
        path="src/mod/calc.py",
        symbol="compute_net",
        symbol_source=buggy,
        user_prompt="Fix compute_net.",
        number_symbol_lines=False,
    )
    assert "\nsource:\ndef compute_net(" in prompt_raw

    # Multi-hunk bottom-up application: delete L5, replace L6, insert after L4 (out-of-order input)
    multi_hunk = (
        "<<<L6\n"
        "===\n"
        "    scaled = amount * (1.0 - rate / 100.0)\n"
        ">>>\n"
        "<<<L4+\n"
        "===\n"
        "    if rate < 0.0:\n"
        '        raise ValueError("negative rate")\n'
        ">>>\n"
        "<<<L5-L5\n"
        "===\n"
        ">>>"
    )
    rebuilt = apply_hunk_blocks_to_span(buggy, multi_hunk)
    assert "unused = 1" not in rebuilt
    assert 'raise ValueError("negative rate")' in rebuilt
    assert "scaled = amount * (1.0 - rate / 100.0)" in rebuilt

    # <<<L0+ inserts cleanly at top
    with_top = apply_hunk_blocks_to_span(buggy, "<<<L0+\n===\n# top comment\n>>>")
    assert with_top.splitlines()[0] == "# top comment"
    assert (
        with_top.splitlines()[1]
        == "def compute_net(amount: float, rate: float) -> float:"
    )

    # Deterministic builder round-trips exact multi-region edits
    fixed = (
        "def compute_net(amount: float, rate: float) -> float:\n"
        '    """Return net value after subtracting rate percentage."""\n'
        "    if amount < 0.0:\n"
        '        raise ValueError("negative amount")\n'
        "    if rate < 0.0:\n"
        '        raise ValueError("negative rate")\n'
        "    scaled = amount * (1.0 - rate / 100.0)\n"
        "    return round(scaled, 2)\n"
    )
    built = build_line_range_hunk_payload(buggy, fixed)
    assert "<<<L" in built and "<<<OLD" not in built
    assert apply_hunk_blocks_to_span(buggy, built) == fixed

    # Mixed <<<OLD + <<<L fails closed with HUNK_FORMAT_INVALID
    with pytest.raises(ExecutionError) as exc_mix:
        apply_hunk_blocks_to_span(
            buggy,
            "<<<OLD\n    unused = 1\n===\n>>>\n<<<L6\n===\n    scaled = amount\n>>>",
        )
    assert exc_mix.value.code == "HUNK_FORMAT_INVALID"

    # Out-of-range line fails closed with HUNK_LINE_OUT_OF_RANGE
    for bad_range in (
        "<<<L0\n===\n    pass\n>>>",
        "<<<L8\n===\n    pass\n>>>",
        "<<<L5-L3\n===\n    pass\n>>>",
        "<<<L9+\n===\n    pass\n>>>",
    ):
        with pytest.raises(ExecutionError) as exc_oor:
            apply_hunk_blocks_to_span(buggy, bad_range)
        assert exc_oor.value.code == "HUNK_LINE_OUT_OF_RANGE"

    # Overlapping ranges fail closed with HUNK_OVERLAPPING_RANGE
    for bad_overlap in (
        "<<<L3-L5\n===\n    pass\n>>>\n<<<L5-L6\n===\n    pass\n>>>",
        "<<<L4+\n===\n    a = 1\n>>>\n<<<L4+\n===\n    b = 2\n>>>",
        "<<<L3-L6\n===\n    pass\n>>>\n<<<L4+\n===\n    a = 1\n>>>",
    ):
        with pytest.raises(ExecutionError) as exc_ov:
            apply_hunk_blocks_to_span(buggy, bad_overlap)
        assert exc_ov.value.code == "HUNK_OVERLAPPING_RANGE"

    # Public CodeAirlockBackend.propose enforces both line-range hunks AND symbol boundary!
    repo = _seed_demo_repo(tmp_path)
    be = CodeAirlockBackend(
        repo_root=repo,
        toolchain="python",
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=True,
    )
    ok_hunk = encode_hunk_payload(
        "<<<L7\n===\n    scaled = amount * (1.0 - rate / 100.0)\n>>>"
    )
    h_ok = be.payload_store.put(ok_hunk)
    diff = be.propose("PROPOSE_PATCH", ("src/mod/calc.py", "compute_net", h_ok))
    assert diff["field"] == "compute_net"

    # Out-of-range hunk through public propose attaches NormalizedStepFeedback
    oor_hunk = encode_hunk_payload("<<<L99\n===\n    return 0.0\n>>>")
    h_oor = be.payload_store.put(oor_hunk)
    with pytest.raises(ExecutionError) as exc_pub_oor:
        be.propose("PROPOSE_PATCH", ("src/mod/calc.py", "compute_net", h_oor))
    assert exc_pub_oor.value.code == "HUNK_LINE_OUT_OF_RANGE"
    nf = getattr(exc_pub_oor.value, "normalized_feedback", None)
    assert isinstance(nf, dict) and "HUNK_LINE_OUT_OF_RANGE" in str(nf.get("line"))


def test_code_diff_waymark_guard_replacement_contrast_zero_ast_overlap() -> None:
    """Rung 35 Gate 1.2 + PR #1017 B3: per-site guard_replacement_valid (P) vs deterministic K with 0% AST overlap."""
    train_rows, val_rows, meta = compile_code_diff_waymark_rows(
        examples=400, validation_examples=40, seed=42, include_spec=True
    )
    assert meta["canonical_ast_overlap_count"] == 0
    assert meta["missing_spec_count"] == 0
    kinds = meta["train_kind_counts"]
    assert kinds.get("guard_replacement_valid", 0) > 0
    assert kinds.get("guard_replacement_dropped", 0) == kinds.get(
        "guard_replacement_valid", 0
    )
    assert kinds.get("guard_replacement_dropped_o", 0) == 0
    # Guard-replacement contrast stays strictly on train split (val unchanged)
    val_kinds = meta["validation_kind_counts"]
    assert val_kinds.get("guard_replacement_valid", 0) == 0
    assert all("\nspec:\n" in r["prompt"] for r in train_rows)
    assert all("\nspec:\n" in r["prompt"] for r in val_rows)

    # Zero contradictory labels on identical prompts across train & val
    seen: dict[str, str] = {}
    for row in (*train_rows, *val_rows):
        p = str(row["prompt"])
        lbl = str(row["target"])
        if p in seen:
            assert seen[p] == lbl
        seen[p] = lbl

    # Multi-guard function: per-site guard_replacement_dropped deletes ONLY the replaced guard
    multi_guard_spec = CodeSynthTaskSpec(
        task_id="test_multi_guard",
        category="test",
        module_path="src/mod/multi.py",
        test_path="tests/test_multi.py",
        symbol="ratio_check",
        helper_source="",
        buggy_body=(
            "def ratio_check(items: list[float], denom: float) -> float:\n"
            '    """Return sum/denom; reject empty items or non-positive denom."""\n'
            "    if not items:\n"
            '        raise ValueError("empty")\n'
            "    if denom <= 0.0:\n"
            '        raise ValueError("denom")\n'
            "    return sum(items) * denom\n"
        ),
        fixed_body=(
            "def ratio_check(items: list[float], denom: float) -> float:\n"
            '    """Return sum/denom; reject empty items or non-positive denom."""\n'
            "    if not items:\n"
            '        raise ValueError("empty")\n'
            "    if denom <= 0.0:\n"
            '        raise ValueError("denom")\n'
            "    return sum(items) / denom\n"
        ),
        visible_test_source="def test_ok(): pass\n",
        hidden_oracle_source="def test_hid(): pass\n",
        intent_prompts=("Compute ratio.",),
        repair_feedbacks=(),
    )
    triples = _make_guard_replacement_triples(multi_guard_spec, max_triples=3)
    assert len(triples) >= 2
    # Triple 0 mutates `if not items:` -> dropped negative MUST preserve `if denom <= 0.0:`
    gr_b0, _gr_p0, gr_d0 = triples[0]
    assert "len(items) == 0" in gr_b0
    assert "len(items) == 0" not in gr_d0
    assert "if denom <= 0.0:" in gr_d0
    # Triple 1 mutates `if denom <= 0.0:` -> dropped negative MUST preserve `if not items:`
    gr_b1, _gr_p1, gr_d1 = triples[1]
    assert "denom == 0.0" in gr_b1 or "not items" in gr_b1
    assert "if not items:" in gr_d1
    assert 'raise ValueError("denom")' not in gr_d1


def test_pr1017_b1_real_bugfix_extract_row_ast_digests_numbered_hunk_and_fail_closed() -> (
    None
):
    """PR #1017 B1: _extract_row_ast_digests handles L1| numbered source, helpers:, and <|hunk|> targets."""
    helper = "def helper_scale(v: float) -> float:\n    return v * 2.0\n"
    buggy = (
        "def score_item(x: float) -> float:\n"
        "    if x < 0.0:\n"
        "        return 0.0\n"
        "    return helper_scale(x) + 1.0\n"
    )
    fixed = (
        "def score_item(x: float) -> float:\n"
        "    if x < 0.0:\n"
        "        return 0.0\n"
        "    return helper_scale(x) - 1.0\n"
    )
    hunk_payload = build_line_range_hunk_payload(buggy, fixed)
    row = {
        "prompt": format_code_synth_prompt(
            path="src/mod/score.py",
            symbol="score_item",
            symbol_source=buggy,
            helper_source=helper,
            user_prompt="Fix score_item.",
            number_symbol_lines=True,
        ),
        "target": f"{format_code_synth_hunk_target(hunk_payload)}<|end|>\n",
    }
    digests = _extract_row_ast_digests(row)
    assert canonical_python_ast_digest(helper) in digests
    assert canonical_python_ast_digest(buggy) in digests
    assert canonical_python_ast_digest(fixed) in digests

    # Malformed <|code_context|> row fails loudly rather than silently returning set()
    with pytest.raises(ValueError, match="failed to parse|zero AST digests"):
        _extract_row_ast_digests(
            {
                "prompt": "<|code_context|>\npath: a.py\nsymbol: f\nsource:\nL1| def broken(:\n<|ingress|>\nFix\n<|program|>\n",
                "target": "<|patch|>\ndef broken(:\n<|/patch|><|end|>\n",
            }
        )


def test_pr1017_b2_line_hunk_stale_source_context_rejected(tmp_path: Path) -> None:
    """PR #1017 B2: line-range hunks bind to GET_SYMBOL blob SHA-256 and fail closed on file drift."""
    repo = _seed_demo_repo(tmp_path)
    be = CodeAirlockBackend(
        repo_root=repo,
        toolchain="python",
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=True,
    )
    be.call("GET_SYMBOL", ("src/mod/calc.py", "compute_net"))
    base_sha = str(be.last_read_blob_sha256["src/mod/calc.py"])
    assert len(base_sha) == 64

    hunk_payload = encode_hunk_payload(
        "<<<L7\n===\n    scaled = amount * (1.0 - rate / 100.0)\n>>>",
        base_blob_sha256=base_sha,
    )
    assert extract_hunk_base_blob_sha256(hunk_payload) == base_sha

    # Modify file between GET_SYMBOL and propose so L7 no longer points to the same line
    target_file = repo / "src/mod/calc.py"
    target_file.write_text("# shifted line\n" + target_file.read_text(encoding="utf-8"))
    h_stale = be.payload_store.put(hunk_payload)
    with pytest.raises(ExecutionError) as exc_stale:
        be.propose("PROPOSE_PATCH", ("src/mod/calc.py", "compute_net", h_stale))
    assert exc_stale.value.code == "STALE_SOURCE_CONTEXT"

    # Also test end-to-end inside run_code_patch_synthesis (concurrent modification during generation)
    repo2 = _seed_demo_repo(tmp_path / "r2")
    be2 = CodeAirlockBackend(
        repo_root=repo2,
        toolchain="python",
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=True,
    )

    def _mutating_gen(_prompt: str, _k: int, _round_idx: int) -> list[str]:
        # Simulate external edit while the model was generating line coordinates
        p = repo2 / "src/mod/calc.py"
        p.write_text("# external edit\n" + p.read_text(encoding="utf-8"))
        return [
            "<|hunk|>\n<<<L7\n===\n    scaled = amount * (1.0 - rate / 100.0)\n>>>\n<|/hunk|>"
        ]

    res = run_code_patch_synthesis(
        backend=be2,
        path="src/mod/calc.py",
        symbol="compute_net",
        user_prompt="Fix compute_net.",
        candidate_generator=_mutating_gen,
        max_repair_rounds=2,
        rerank_k=1,
    )
    assert res.status == "STALE_SOURCE_CONTEXT"
    assert res.attempts[0].error_code == "STALE_SOURCE_CONTEXT"
    assert len(res.attempts) == 1  # fail closed immediately without retrying stale base

    # Positive control: unchanged file with matching snapshot SHA-256 succeeds
    repo3 = _seed_demo_repo(tmp_path / "r3")
    be3 = CodeAirlockBackend(
        repo_root=repo3,
        toolchain="python",
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=True,
    )
    res_ok = run_code_patch_synthesis(
        backend=be3,
        path="src/mod/calc.py",
        symbol="compute_net",
        user_prompt="Fix compute_net.",
        candidate_generator=lambda _p, _k, _r: [
            "<|hunk|>\n<<<L7\n===\n    scaled = amount * (1.0 - rate / 100.0)\n>>>\n<|/hunk|>"
        ],
        max_repair_rounds=1,
        rerank_k=1,
    )
    assert res_ok.status == "PLAN_READY"


def test_pr1017_nb1_and_nb2_unnumbered_helper_parity_and_huge_line_int() -> None:
    """PR #1017 NB1 & NB2: unnumbered helper prompt stays legacy-compatible and huge line ints raise ExecutionError."""
    # NB1: number_symbol_lines=False places helper_source inside source: with zero helpers: header
    p_unnum = format_code_synth_prompt(
        path="src/mod/calc.py",
        symbol="compute_net",
        symbol_source="def compute_net(x: float) -> float:\n    return x\n",
        helper_source="RATE = 0.1\n",
        user_prompt="Fix compute_net.",
        number_symbol_lines=False,
    )
    assert "\nhelpers:\n" not in p_unnum
    assert "\nsource:\nRATE = 0.1\n\ndef compute_net(" in p_unnum

    # NB2: 5,000-digit line coordinate fails closed with ExecutionError(PATCH_FENCE_INVALID), not raw ValueError
    huge_hunk = f"<<<L{'1' * 5000}\n===\n    return 0\n>>>"
    with pytest.raises(ExecutionError) as exc_huge:
        parse_hunk_operations(huge_hunk)
    assert exc_huge.value.code == "PATCH_FENCE_INVALID"


def test_rung36_localized_hunk_headers_and_blob_sha_binding(tmp_path: Path) -> None:
    """Rung 36 Gate 1: # locate:/# defect: headers allowed strictly before first hunk, ignored at apply, preserve STALE_SOURCE_CONTEXT."""
    buggy = (
        "def compute_net(amount: float, rate: float) -> float:\n"
        '    """Return net value after subtracting rate percentage; rejects negative amount."""\n'
        "    if amount < 0.0:\n"
        '        raise ValueError("negative amount")\n'
        "    if rate < 0.0:\n"
        '        raise ValueError("negative rate")\n'
        "    scaled = amount * (1.0 + rate / 100.0)\n"
        "    return round(scaled, 2)\n"
    )
    fixed = buggy.replace("1.0 + rate", "1.0 - rate")
    assert classify_python_defect_class(buggy, fixed) == "operator_or_condition"
    loc_payload = build_localized_line_range_hunk_payload(
        buggy, fixed, symbol="compute_net"
    )
    assert loc_payload.startswith(
        "# locate: L7 compute_net\n# defect: operator_or_condition\n<<<L7\n"
    )
    assert apply_hunk_blocks_to_span(buggy, loc_payload) == fixed

    # Reject # locate: appearing AFTER a hunk block has started
    trailing_header = (
        "<<<L7\n===\n    scaled = amount * (1.0 - rate / 100.0)\n>>>\n"
        "# locate: L7 compute_net\n"
    )
    with pytest.raises(ExecutionError) as exc_trail:
        parse_hunk_operations(trailing_header)
    assert exc_trail.value.code == "PATCH_FENCE_INVALID"

    # Preserve STALE_SOURCE_CONTEXT snapshot SHA-256 binding when localized headers are present
    repo = _seed_demo_repo(tmp_path)
    be = CodeAirlockBackend(
        repo_root=repo,
        toolchain="python",
        checks=("syntax", "pytest"),
        allow_unsandboxed_checks=True,
    )
    be.call("GET_SYMBOL", ("src/mod/calc.py", "compute_net"))
    base_sha = be.last_read_blob_sha256["src/mod/calc.py"]
    encoded = encode_hunk_payload(loc_payload, base_blob_sha256=base_sha)
    assert extract_hunk_base_blob_sha256(encoded) == base_sha
    h_ok = be.payload_store.put(encoded)
    diff = be.propose("PROPOSE_PATCH", ("src/mod/calc.py", "compute_net", h_ok))
    assert diff["field"] == "compute_net"

    # Drifting file still fails closed with STALE_SOURCE_CONTEXT
    p = repo / "src/mod/calc.py"
    p.write_text("# drift\n" + p.read_text(encoding="utf-8"))
    with pytest.raises(ExecutionError) as exc_stale:
        be.propose("PROPOSE_PATCH", ("src/mod/calc.py", "compute_net", h_ok))
    assert exc_stale.value.code == "STALE_SOURCE_CONTEXT"


def test_rung36_multi_hunk_exec_bugfix_and_real_python_code_diff_waymark(
    tmp_path: Path,
) -> None:
    """Rung 36 Gate 1: 2-site multi-hunk verification + real-Python code_diff_waymark bounded <=8x repetition & combined val."""
    # Construct 3 structurally distinct >=15-line stdlib-only Python modules with inline asserts
    modules: list[str] = []
    for k in range(3):
        fn_name = f"segment_score_v{k}"
        extra_branch = "\n".join(
            f"    if bonus == {j + 4}:\n        total += {j + 1}" for j in range(k)
        )
        extra_block = f"{extra_branch}\n" if extra_branch else ""
        modules.append(
            f"def {fn_name}(values: list[int], threshold: int, scale: int) -> int:\n"
            f'    """Accumulate scaled excess above threshold with non-negative clamp ({k})."""\n'
            f"    if not values:\n"
            f"        return 0\n"
            f"    if scale <= 0:\n"
            f'        raise ValueError("scale must be positive")\n'
            f"    total = 0\n"
            f"    bonus = 0\n"
            f"    for idx, val in enumerate(values):\n"
            f"        delta = val - threshold\n"
            f"        if delta > 0:\n"
            f"            total += delta * scale\n"
            f"        else:\n"
            f"            bonus += 1\n"
            f"        if idx > 1 and val >= threshold:\n"
            f"            total += 2\n"
            f"    if bonus > 2:\n"
            f"        total += 1\n"
            f"{extra_block}"
            f"    return total\n\n"
            f"assert {fn_name}([10, 2, 12, 1, 1], 5, 2) == 27\n"
            f"assert {fn_name}([], 5, 2) == 0\n"
        )
    src_jsonl = tmp_path / "real_py.jsonl"
    src_jsonl.write_text(
        "".join(json.dumps({"text": m}) + "\n" for m in modules), encoding="utf-8"
    )

    pairs, stats = extract_exec_verified_python_repairs(
        [src_jsonl],
        seed=42,
        max_mutants_per_fn=3,
        min_lines=10,
        max_lines=40,
        include_multi_hunk=True,
    )
    assert stats["unique_exec_functions"] == 3
    assert stats["multi_hunk_pairs"] >= 1
    assert any(p.hunk_count >= 2 for p in pairs)

    # Compile with export_pairs_path + localize_hunks=True
    export_path = tmp_path / "exported_pairs.jsonl"
    exec_out = tmp_path / "exec_corp"
    exec_manifest = compile_exec_verified_bugfix_corpus(
        [src_jsonl],
        exec_out,
        seed=42,
        max_mutants_per_fn=3,
        min_lines=10,
        max_lines=40,
        hunk_fraction=1.0,
        hunk_style="line",
        localize_hunks=True,
        include_multi_hunk=True,
        export_pairs_path=export_path,
    )
    assert exec_manifest["localize_hunks"] is True
    assert export_path.is_file()
    reloaded = load_exec_verified_pairs_jsonl(export_path)
    assert len(reloaded) == len(pairs)
    train_lines = (
        (exec_out / "code_synth.train.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert any("# locate: L" in ln and "# defect: " in ln for ln in train_lines)

    # Ingest real-Python pairs into code_diff_waymark with bounded <=8x repetition
    cd_tr, cd_va, cd_meta = compile_code_diff_waymark_rows(
        examples=5000,
        validation_examples=60,
        seed=42,
        include_spec=True,
        exec_verified_pairs_path=export_path,
        max_repeats_per_spec=8,
    )
    assert cd_meta["canonical_ast_overlap_count"] == 0
    assert cd_meta["real_train_specs"] >= 2
    assert cd_meta["real_validation_specs"] >= 1
    assert cd_meta["max_spec_repeats"] <= 8
    assert len(cd_tr) <= (cd_meta["train_specs"] * 8)
    assert any("src/realmod/" in str(r["prompt"]) for r in cd_tr)
    assert any("src/realmod/" in str(r["prompt"]) for r in cd_va)

    # Verify append_code_diff_waymark_to_logic_corpus preserves waymark_gate.validation.jsonl
    # bit-for-bit AND emits waymark_gate.combined_validation.jsonl
    logic_dir = tmp_path / "logic_mini"
    logic_dir.mkdir()
    base_row = {
        "format_version": 2,
        "loss_mode": "decision_kl",
        "prompt": '<|schema|>\ntable t [ro] ( id:TEXT, v:REAL )\n<|ingress|>\nGet v for K1\n<|ir|>\nr0 = LOOKUP(table= t, key_col= id, key_val=" K1", fields=[ v ])\nEMIT(r0)\n<|gate|>\n',
        "target": "P",
        "decision_target": [0.0] * 15 + [1.0],
        "decision_weight": 1.0,
    }
    tr_p = logic_dir / "waymark_gate.train.jsonl"
    va_p = logic_dir / "waymark_gate.validation.jsonl"
    tr_p.write_text((json.dumps(base_row) + "\n") * 20, encoding="utf-8")
    va_p.write_text((json.dumps(base_row) + "\n") * 12, encoding="utf-8")
    orig_val_bytes = va_p.read_bytes()
    (logic_dir / "manifest.json").write_text(
        json.dumps({"waymark_gate_bits": 4, "files": {}, "records": {}}),
        encoding="utf-8",
    )
    app_manifest = append_code_diff_waymark_to_logic_corpus(
        logic_dir,
        examples=400,
        validation_examples=20,
        seed=42,
        exec_verified_pairs_path=export_path,
        max_repeats_per_spec=8,
    )
    assert va_p.read_bytes() == orig_val_bytes
    comb_p = logic_dir / "waymark_gate.combined_validation.jsonl"
    assert comb_p.is_file()
    assert "waymark_gate.combined_validation.jsonl" in app_manifest["files"]
    assert app_manifest["code_diff_waymark"]["max_spec_repeats"] <= 8
    comb_lines = comb_p.read_text(encoding="utf-8").splitlines()
    comb_prompts = [json.loads(ln)["prompt"] for ln in comb_lines]
    assert len(comb_prompts) >= 16
    assert any("diff:\n" in p for p in comb_prompts)
    assert any("table t [ro]" in p for p in comb_prompts)
