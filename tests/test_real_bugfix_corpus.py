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
    pad = "\n".join(f"    pad_{k} = {k + 1}" for k in range(idx // 3))
    pad_block = f"{pad}\n" if pad else ""
    if idx % 3 == 0:
        old_body = (
            f"def compute_metric_{idx}(vals: list[float], bias: float) -> float:\n"
            f"{pad_block}"
            f"    acc = bias\n"
            f"    for x in vals:\n"
            f"        acc += x * {idx + 1}\n"
            f"    return round(acc, 4)\n"
        )
        new_body = (
            f"def compute_metric_{idx}(vals: list[float], bias: float) -> float:\n"
            f"{pad_block}"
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
            f"{pad_block}"
            f"    out = []\n"
            f"    for v in items:\n"
            f"        if v > low and v < high:\n"
            f"            out.append(v)\n"
            f"    return out\n"
        )
        new_body = (
            f"def filter_records_{idx}(items: list[int], low: int, high: int) -> list[int]:\n"
            f"{pad_block}"
            f"    out = []\n"
            f"    for v in items:\n"
            f"        if low <= v <= high:\n"
            f"            out.append(v + {idx})\n"
            f"    return sorted(out)\n"
        )
    else:
        old_body = (
            f"def merge_counts_{idx}(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:\n"
            f"{pad_block}"
            f"    merged = dict(left)\n"
            f"    for k, v in right.items():\n"
            f"        merged[k] = v\n"
            f"    return merged\n"
        )
        new_body = (
            f"def merge_counts_{idx}(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:\n"
            f"{pad_block}"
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
    # Item 4: max_tokens without tokenizer_path must fail loudly rather than silently ignore
    dummy = _write_jsonl(tmp_path / "dummy.jsonl", [_make_clean_commit(0)])
    with pytest.raises(ValueError, match="tokenizer_path"):
        extract_real_python_bugfix_pairs([dummy], max_tokens=50)


def test_pr1000_review_regressions_dedupe_outside_edit_subsample_and_quotas(
    tmp_path: Path,
) -> None:
    """Regressions for PR #1000 review notes:
    1) --real-fraction subsamples when pool > target and logs measured fraction + max_real_repeat_count,
    2) vendored copies under different paths deduplicate by (buggy_ast_digest, fixed_ast_digest),
    3) edits touching imports/constants/classes outside the function are rejected,
    4) stratified core_family_weight retains 100% of train specs when count >= len(train_specs)."""
    # Build 15 structurally distinct pairs (using distinct AST shapes) + 10 vendored dupes
    # + 2 commits that modify imports/classes outside the changed function.
    rows: list[dict[str, object]] = []
    for i in range(15):
        extra_stmts = "\n".join(f"    acc += {k + 1}" for k in range(i))
        old_b = (
            f"def distinct_fn_{i}(x: int, y: int) -> int:\n"
            f"    acc = x - y\n"
            f"{extra_stmts}\n"
            f"    return acc\n"
        )
        new_b = (
            f"def distinct_fn_{i}(x: int, y: int) -> int:\n"
            f"    acc = x + y\n"
            f"{extra_stmts}\n"
            f"    return acc\n"
        )
        rows.append(
            {
                "old_file": f"pkg/mod_{i}.py",
                "new_file": f"pkg/mod_{i}.py",
                "subject": f"Fix arithmetic operator in distinct_fn_{i}",
                "old_contents": old_b,
                "new_contents": new_b,
            }
        )
    # 10 vendored copies of row 0 under different paths -> MUST dedupe to 1!
    for v in range(10):
        dup = dict(rows[0])
        dup["old_file"] = f"vendor/copy_{v}/mod_0.py"
        dup["new_file"] = f"vendor/copy_{v}/mod_0.py"
        rows.append(dup)
    # Commit that ALSO adds an import + module constant -> MUST be rejected!
    rows.append(
        {
            "old_file": "pkg/ext_dep.py",
            "new_file": "pkg/ext_dep.py",
            "subject": "Use bisect and LIMIT constant inside lookup_slot",
            "old_contents": (
                "def lookup_slot(arr: list[int], val: int) -> int:\n"
                "    return len(arr) + val\n"
            ),
            "new_contents": (
                "import bisect\n"
                "LIMIT = 100\n\n"
                "def lookup_slot(arr: list[int], val: int) -> int:\n"
                "    return min(LIMIT, bisect.bisect_left(arr, val))\n"
            ),
        }
    )
    # Commit that ALSO edits a class method -> MUST be rejected!
    rows.append(
        {
            "old_file": "pkg/with_cls.py",
            "new_file": "pkg/with_cls.py",
            "subject": "Update helper function and Box class method together",
            "old_contents": (
                "class Box:\n"
                "    def val(self) -> int:\n"
                "        return 1\n\n"
                "def scale_box(n: int) -> int:\n"
                "    return n * 2\n"
            ),
            "new_contents": (
                "class Box:\n"
                "    def val(self) -> int:\n"
                "        return 2\n\n"
                "def scale_box(n: int) -> int:\n"
                "    return n * 3\n"
            ),
        }
    )

    src = _write_jsonl(tmp_path / "review_cases.jsonl", rows)
    pairs, stats = extract_real_python_bugfix_pairs([src])
    assert len(pairs) == 15
    assert stats["skipped_duplicate_pair"] == 10
    assert stats["skipped_not_single_function"] == 2

    # Subsampling test: 108 synth rows + 13 real train pairs at real_fraction=0.05 -> target=6 < 13!
    synth_dir = tmp_path / "synth_small"
    compile_code_synth_corpus(synth_dir, examples=120, seed=42, validation_fraction=0.1)
    blend_low = compile_real_bugfix_corpus(
        [src],
        tmp_path / "blend_low",
        seed=42,
        validation_fraction=0.15,
        blend_code_synth_dir=synth_dir,
        real_fraction=0.05,
    )
    assert blend_low["requested_real_fraction"] == 0.05
    assert abs(blend_low["real_fraction"] - 0.05) < 0.015
    assert blend_low["max_real_repeat_count"] == 1

    # Water-filling core_family_weight keeps 100% of train targets AND hits requested ratio
    m_w1 = compile_code_synth_corpus(
        tmp_path / "synth_w1", examples=1200, seed=42, core_family_weight=1.0
    )
    m_w3 = compile_code_synth_corpus(
        tmp_path / "synth_w3", examples=1200, seed=42, core_family_weight=3.0
    )
    m_w025 = compile_code_synth_corpus(
        tmp_path / "synth_w025", examples=1200, seed=42, core_family_weight=0.25
    )
    assert m_w3["uniqueness"]["unique_train_targets"] == m_w3["train_families"]
    assert m_w025["uniqueness"]["unique_train_targets"] == m_w025["train_families"]
    base_share = m_w1["realized_core_train_share"]
    exp_w3 = (3.0 * base_share) / (3.0 * base_share + (1.0 - base_share))
    exp_w025 = (0.25 * base_share) / (0.25 * base_share + (1.0 - base_share))
    assert abs(m_w3["realized_core_train_share"] - exp_w3) < 0.01
    assert abs(m_w025["realized_core_train_share"] - exp_w025) < 0.01


def test_real_bugfix_blend_excludes_numbered_line_hunk_val_overlap(
    tmp_path: Path,
) -> None:
    """PR #1017 B1 public blend regression: both line-hunk (numbered) and old-style blends enforce 0 AST overlap."""
    from klab.corpus.real_bugfix_corpus import _extract_row_ast_digests
    from klab.ir.code_airlock import strip_numbered_symbol_source

    # Compile a numbered line-hunk synthetic corpus AND an unnumbered old-style synthetic corpus
    synth_line = tmp_path / "synth_line"
    compile_code_synth_corpus(
        synth_line,
        examples=160,
        seed=42,
        validation_fraction=0.1,
        hunk_fraction=0.85,
        hunk_style="line",
    )
    synth_old = tmp_path / "synth_old"
    compile_code_synth_corpus(
        synth_old,
        examples=160,
        seed=42,
        validation_fraction=0.1,
        hunk_fraction=0.5,
        hunk_style="old",
    )

    # Plant a real commit whose old_contents shares an exact canonical AST with a numbered
    # validation source row in synth_line — must be excluded from train during blend!
    val_rows = [
        json.loads(ln)
        for ln in (synth_line / "code_synth.validation.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    sample_prompt = next(
        r["prompt"] for r in val_rows if "\nsource:\nL1| " in r["prompt"]
    )
    raw_src = sample_prompt.split("\nsource:\n", 1)[1].split("\ntests:\n", 1)[0].strip()
    unnum_val_fn = strip_numbered_symbol_source(raw_src).strip()
    planted_digest = canonical_python_ast_digest(unnum_val_fn)
    planted_commit = {
        "old_file": "src/planted_overlap.py",
        "new_file": "src/planted_overlap.py",
        "subject": "Fix planted validation-overlapping function logic",
        "old_contents": unnum_val_fn + "\n",
        "new_contents": unnum_val_fn.replace("return ", "return 1 + ", 1) + "\n",
    }

    commits = [_make_clean_commit(i) for i in range(24)] + [planted_commit]
    src_jsonl = _write_jsonl(tmp_path / "commits_with_overlap.jsonl", commits)

    for tag, sdir in (("line", synth_line), ("old", synth_old)):
        out_dir = tmp_path / f"blend_{tag}"
        manifest = compile_real_bugfix_corpus(
            [src_jsonl],
            out_dir,
            seed=42,
            blend_code_synth_dir=sdir,
            real_fraction=0.5,
        )
        assert manifest["canonical_ast_overlap_count"] == 0
        train_digs: set[str] = set()
        val_digs: set[str] = set()
        for row in [
            json.loads(ln)
            for ln in (out_dir / "code_synth.train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]:
            train_digs.update(_extract_row_ast_digests(row))
        for row in [
            json.loads(ln)
            for ln in (out_dir / "code_synth.validation.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]:
            val_digs.update(_extract_row_ast_digests(row))
        assert train_digs and val_digs
        assert not (train_digs & val_digs)
        assert planted_digest in val_digs
        assert planted_digest not in train_digs
