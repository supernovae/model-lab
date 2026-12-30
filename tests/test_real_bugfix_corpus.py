"""Tests for Real-World Python Bug-Fix Corpus Extractor & Blender (Lobe 4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from klab.corpus.code_synth_corpus import (
    CODE_AIRLOCK_RESERVED_AST_DIGESTS,
    HELD_OUT_CODE_ORACLE_SUITE,
    canonical_python_ast_digest,
    compile_code_synth_corpus,
)
from klab.corpus.real_bugfix_corpus import (
    compile_real_bugfix_corpus,
    extract_real_python_bugfix_pairs,
)
from klab.ir.code_synthesizer import extract_fenced_patch_body


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


def _make_clean_commit(idx: int) -> dict[str, object]:
    """Build distinct synthetic commit rows with unique canonical AST structures."""
    if idx % 3 == 0:
        old_body = (
            f"def compute_metric_{idx}(vals: list[float], bias: float) -> float:\n"
            f"    acc = bias\n"
            f"    for x in vals:\n"
            f"        acc += x * {idx + 1}\n"
            f"    return round(acc, 4)\n"
        )
        new_body = (
            f"def compute_metric_{idx}(vals: list[float], bias: float) -> float:\n"
            f"    if not vals:\n"
            f"        return bias\n"
            f"    acc = bias\n"
            f"    for x in vals:\n"
            f"        acc += x * {idx + 1}\n"
            f"    return round(acc / len(vals), 4)\n"
        )
    elif idx % 3 == 1:
        old_body = (
            f"def filter_records_{idx}(items: list[int], low: int, high: int) -> list[int]:\n"
            f"    out = []\n"
            f"    for v in items:\n"
            f"        if v > low and v < high:\n"
            f"            out.append(v)\n"
            f"    return out\n"
        )
        new_body = (
            f"def filter_records_{idx}(items: list[int], low: int, high: int) -> list[int]:\n"
            f"    out = []\n"
            f"    for v in items:\n"
            f"        if low <= v <= high:\n"
            f"            out.append(v + {idx})\n"
            f"    return sorted(out)\n"
        )
    else:
        old_body = (
            f"def merge_counts_{idx}(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:\n"
            f"    merged = dict(left)\n"
            f"    for k, v in right.items():\n"
            f"        merged[k] = v\n"
            f"    return merged\n"
        )
        new_body = (
            f"def merge_counts_{idx}(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:\n"
            f"    merged = dict(left)\n"
            f"    for k, v in right.items():\n"
            f"        merged[k] = merged.get(k, 0) + v + {idx}\n"
            f"    return merged\n"
        )
    return {
        "old_file": f"pkg_{idx}/ops.py",
        "new_file": f"pkg_{idx}/ops.py",
        "subject": f"Fix edge-case handling in helper variant {idx}",
        "old_contents": old_body,
        "new_contents": new_body,
    }


def test_real_bugfix_extractor_filters_and_enforces_zero_ast_overlap(
    tmp_path: Path,
) -> None:
    """Verify AST-valid extraction, comment/syntax/zero-ID/held-out/reserved refusals,
    and 0% canonical-AST overlap across train, validation, held-out, and reserved packs."""
    held0 = HELD_OUT_CODE_ORACLE_SUITE[0]
    rows: list[dict[str, object]] = [_make_clean_commit(i) for i in range(18)]

    # 1. Comment/docstring-only commit MUST be rejected
    rows.append(
        {
            "old_file": "src/util/doc_only.py",
            "new_file": "src/util/doc_only.py",
            "subject": "Clarify docstring on doc_only_fn",
            "old_contents": (
                "def doc_only_fn(x: int) -> int:\n"
                '    """Old docstring."""\n'
                "    return x + 1\n"
            ),
            "new_contents": (
                "def doc_only_fn(x: int) -> int:\n"
                '    """New docstring."""\n'
                "    # inline comment\n"
                "    return x + 1\n"
            ),
        }
    )
    # 2. Invalid syntax MUST be rejected
    rows.append(
        {
            "old_file": "src/util/broken.py",
            "new_file": "src/util/broken.py",
            "subject": "Fix syntax issue in broken_fn",
            "old_contents": "def broken_fn(x):\n    return (x + 1\n",
            "new_contents": "def broken_fn(x):\n    return x + 1\n",
        }
    )
    # 3. Zero-identity persona leak in subject MUST be rejected
    rows.append(
        {
            "old_file": "src/util/chatty.py",
            "new_file": "src/util/chatty.py",
            "subject": "As an AI assistant I fixed the return value in chatty_fn",
            "old_contents": "def chatty_fn(a: int, b: int) -> int:\n    return a - b\n",
            "new_contents": "def chatty_fn(a: int, b: int) -> int:\n    return a + b\n",
        }
    )
    # 4. Canonical-AST clone of frozen HELD_OUT_CODE_ORACLE_SUITE[0] with renamed symbol MUST be rejected
    renamed_held0 = held0.fixed_body.replace(held0.symbol, "disguised_clone_fn")
    rows.append(
        {
            "old_file": "src/util/disguised.py",
            "new_file": "src/util/disguised.py",
            "subject": "Fix spread calculation in disguised_clone_fn",
            "old_contents": held0.buggy_body.replace(
                held0.symbol, "disguised_clone_fn"
            ),
            "new_contents": renamed_held0,
        }
    )
    # 5. Reserved code-airlock symbol MUST be rejected
    rows.append(
        {
            "old_file": "src/custom/pricing_copy.py",
            "new_file": "src/custom/pricing_copy.py",
            "subject": "Fix apply_discount formula on negative rate",
            "old_contents": "def apply_discount(a: float, b: float) -> float:\n    return a * b\n",
            "new_contents": "def apply_discount(a: float, b: float) -> float:\n    return a - b\n",
        }
    )
    # 6. Multi-function change MUST be rejected
    rows.append(
        {
            "old_file": "src/util/multi.py",
            "new_file": "src/util/multi.py",
            "subject": "Update two helper functions together",
            "old_contents": (
                "def f_one(x: int) -> int:\n    return x + 1\n\n"
                "def f_two(y: int) -> int:\n    return y + 2\n"
            ),
            "new_contents": (
                "def f_one(x: int) -> int:\n    return x + 2\n\n"
                "def f_two(y: int) -> int:\n    return y + 3\n"
            ),
        }
    )

    src_jsonl = _write_jsonl(tmp_path / "commits.jsonl", rows)
    pairs, stats = extract_real_python_bugfix_pairs([src_jsonl])
    assert stats["skipped_non_logic_edit"] == 1
    assert stats["skipped_parse_error"] == 1
    assert stats["skipped_zero_identity"] == 1
    assert stats["skipped_forbidden_overlap"] == 2
    assert stats["skipped_not_single_function"] == 1
    assert len(pairs) == 18

    # Standalone compile verifies 0% train/val/held-out/reserved canonical-AST overlap
    out_dir = tmp_path / "real_out"
    manifest = compile_real_bugfix_corpus(
        [src_jsonl], out_dir, seed=42, validation_fraction=0.2
    )
    assert manifest["canonical_ast_overlap_count"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["records"]["train"] > 0
    assert manifest["records"]["validation"] > 0

    held_digests = {
        canonical_python_ast_digest(h.fixed_body) for h in HELD_OUT_CODE_ORACLE_SUITE
    }
    forbidden = held_digests | CODE_AIRLOCK_RESERVED_AST_DIGESTS
    split_digs: dict[str, set[str]] = {"train": set(), "validation": set()}
    for split in ("train", "validation"):
        for ln in (
            (out_dir / f"code_synth.{split}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ):
            rec = json.loads(ln)
            body = extract_fenced_patch_body(rec["target"])
            assert body is not None
            split_digs[split].add(canonical_python_ast_digest(body))
    assert not (split_digs["train"] & split_digs["validation"])
    assert not ((split_digs["train"] | split_digs["validation"]) & forbidden)

    # Blended compile with core_family_weight=2.0 synthetic corpus (including plain lexical
    # replay rows) also enforces 0% canonical-AST overlap without choking on non-patch rows
    replay_file = _write_jsonl(
        tmp_path / "replay.jsonl",
        [
            {
                "text": (
                    f"Calibration telemetry record {i}: voltage rail nominal at 12.40 V, "
                    "thermal margin steady across all four sensor channels during steady-state run."
                )
            }
            for i in range(40)
        ],
    )
    synth_dir = tmp_path / "synth_w2"
    synth_manifest = compile_code_synth_corpus(
        synth_dir,
        examples=240,
        seed=42,
        core_family_weight=2.0,
        lexical_replay_path=replay_file,
        lexical_replay_fraction=0.10,
    )
    assert synth_manifest["canonical_ast_overlap_count"] == 0
    assert synth_manifest["core_family_weight"] == 2.0

    blend_dir = tmp_path / "blended"
    blend_manifest = compile_real_bugfix_corpus(
        [src_jsonl],
        blend_dir,
        seed=42,
        blend_code_synth_dir=synth_dir,
        real_fraction=0.5,
    )
    assert blend_manifest["kind"] == "blended_code_synth_and_real_bugfix"
    assert blend_manifest["canonical_ast_overlap_count"] == 0
    assert blend_manifest["records"]["train"] > synth_manifest["records"]["train"]

    # Zero domain-vertical strings in real_bugfix_corpus.py
    src_text = (
        (
            Path(__file__).resolve().parent.parent
            / "src"
            / "klab"
            / "corpus"
            / "real_bugfix_corpus.py"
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
        assert word not in src_text, f"forbidden domain string {word!r}"


def test_real_bugfix_missing_source_and_bad_weight_fail_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_real_python_bugfix_pairs([tmp_path / "does_not_exist.jsonl"])
    with pytest.raises(ValueError, match="core_family_weight"):
        compile_code_synth_corpus(
            tmp_path / "bad_w", examples=120, core_family_weight=0.0
        )
