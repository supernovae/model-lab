"""Tests for execution-verified real-Python AST-mutation bug-fix extractor (Rung 33 Gate 2.2)."""

from __future__ import annotations

import json
from pathlib import Path

from klab.corpus.exec_verified_bugfix import (
    compile_exec_verified_bugfix_corpus,
    extract_exec_verified_python_repairs,
)


def test_exec_verified_bugfix_extracts_verified_mutants_and_blocks_unsafe_or_overlapping(
    tmp_path: Path,
) -> None:
    src_jsonl = tmp_path / "sample_py.jsonl"
    docs = [
        # 1. Clean self-contained function with top-level asserts (passes gold, AST mutant fails!)
        {
            "text": (
                "def compute_span_delta(low_v: int, high_v: int, pad_v: int) -> int:\n"
                '    """Return padded span width."""\n'
                "    if high_v < low_v:\n"
                "        return 0\n"
                "    return (high_v - low_v) + pad_v\n\n"
                "assert compute_span_delta(3, 10, 2) == 9\n"
                "assert compute_span_delta(10, 3, 2) == 0\n"
                "assert compute_span_delta(0, 5, 1) == 6\n"
            )
        },
        # 2. Clean function with pytest def test_*
        {
            "text": (
                "def count_above_cut(nums: list[int], cut: int) -> int:\n"
                '    """Count elements strictly greater than cut."""\n'
                "    total = 0\n"
                "    for val in nums:\n"
                "        if val > cut:\n"
                "            total += 1\n"
                "    return total\n\n"
                "def test_count_above_cut() -> None:\n"
                "    assert count_above_cut([1, 5, 9, 2], 4) == 2\n"
                "    assert count_above_cut([1, 2], 5) == 0\n"
            )
        },
        # 3. Unsafe module using subprocess -> MUST be rejected without executing
        {
            "text": (
                "import subprocess\n"
                "def bad_fn(x: int) -> int:\n"
                "    subprocess.run(['echo', str(x)])\n"
                "    return x + 1\n\n"
                "assert bad_fn(1) == 2\n"
                "assert bad_fn(2) == 3\n"
            )
        },
        # 4. Failing gold assertions -> MUST be skipped
        {
            "text": (
                "def broken_gold(a: int, b: int) -> int:\n"
                "    return a + b\n\n"
                "assert broken_gold(2, 3) == 999\n"
                "assert broken_gold(1, 1) == 2\n"
            )
        },
    ]
    src_jsonl.write_text(
        "\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8"
    )

    pairs, stats = extract_exec_verified_python_repairs(
        [src_jsonl], seed=42, timeout_s=15.0
    )
    assert stats["unique_exec_functions"] == 2
    assert stats["canonical_ast_overlap_count"] == 0
    assert {p.symbol for p in pairs} == {"compute_span_delta", "count_above_cut"}
    assert all(p.assertion_delta for p in pairs)

    out_dir = tmp_path / "compiled"
    manifest = compile_exec_verified_bugfix_corpus(
        [src_jsonl], out_dir, seed=42, exec_repeat=1, timeout_s=15.0
    )
    assert manifest["lexicon_violations"] == 0
    assert manifest["canonical_ast_overlap_count"] == 0
    assert manifest["records"]["train"] > 0
    assert (out_dir / "code_synth.train.jsonl").is_file()
    assert (out_dir / "code_synth.validation.jsonl").is_file()
    first_row = json.loads(
        (out_dir / "code_synth.train.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert first_row["format_version"] == 2
    assert first_row["loss_mode"] == "target_only"
    assert "<|code_context|>" in first_row["prompt"]
    assert "<|patch|>" in first_row["target"]

    # Also test blending with code_synth + lexical replay (verifying exact row schema & counts)
    synth_dir = tmp_path / "mini_synth"
    synth_dir.mkdir()
    synth_rows = [
        {
            "format_version": 2,
            "loss_mode": "target_only",
            "prompt": "<|code_context|>\npath: src/a.py\n<|ingress|>\nFix a\n<|ir|>\n",
            "target": "<|patch|>\ndef a(): return 1\n<|/patch|>",
        },
        {
            "format_version": 2,
            "loss_mode": "target_only",
            "prompt": "old replay lead",
            "target": "old replay tail",
        },
    ]
    (synth_dir / "code_synth.train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in synth_rows) + "\n", encoding="utf-8"
    )
    (synth_dir / "code_synth.validation.jsonl").write_text(
        json.dumps(synth_rows[0]) + "\n", encoding="utf-8"
    )
    replay_jsonl = tmp_path / "replay.jsonl"
    replay_jsonl.write_text(
        "\n".join(
            json.dumps(
                {
                    "text": (
                        f"def helper_{i}(values: list[int], scale: int) -> int:\n"
                        f"    # Deterministic accumulator helper number {i} for replay testing.\n"
                        f"    return sum(v * scale for v in values) + {i}\n"
                    )
                }
            )
            for i in range(12)
        )
        + "\n",
        encoding="utf-8",
    )
    blend_dir = tmp_path / "blended"
    m_blend = compile_exec_verified_bugfix_corpus(
        [src_jsonl],
        blend_dir,
        seed=42,
        exec_repeat=1,
        timeout_s=15.0,
        blend_code_synth_dir=synth_dir,
        lexical_replay_path=replay_jsonl,
        lexical_replay_fraction=0.35,
    )
    assert m_blend["records"]["synth_train_rows"] == 1
    assert m_blend["records"]["lexical_replay_rows"] >= 1
    assert (
        m_blend["records"]["train"]
        == m_blend["records"]["synth_train_rows"]
        + m_blend["records"]["exec_repeated_rows"]
        + m_blend["records"]["lexical_replay_rows"]
    )
