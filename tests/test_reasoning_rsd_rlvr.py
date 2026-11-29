"""End-to-end tests for discrete effort budgets, interleaved thinking, RSD, and GRPO/RLVR."""

from __future__ import annotations

import json
from pathlib import Path

import jinja2
import numpy as np
import pytest
import torch

from klab.chat_template import BUILTIN, agentic_v1_jinja_template
from klab.config import RunConfig
from klab.config.data import DatasetConfig, TokenizerTrainConfig
from klab.data.conversion import convert_dataset, verify_conversion
from klab.data.packing import prepare_data
from klab.data.rsd import (
    distill_rsd,
    generate_interactive_rsd_trace,
    score_trace_under_student,
)
from klab.data.tokenizer import load_tokenizer, train_tokenizer
from klab.data.tool_use_injection import DEFAULT_TOOLS, tool_use_injection_v2_records
from klab.evaluation.chat import ChatMessage, format_chat_prompt
from klab.evaluation.generation import generate
from klab.evaluation.inference import load_run
from klab.memory_tokenizer import build_memory_token_map
from klab.rlvr.config import (
    GRPOConfig,
    RLVRConfig,
    RLVROptimizerConfig,
    RLVRRuntimeConfig,
    load_rlvr_config,
)
from klab.rlvr.rewards import (
    compute_group_advantages,
    score_rollout_with_overthinking_penalty,
)
from klab.rlvr.trainer import is_sparse_memory_table_parameter, run_rlvr
from klab.tools.constrained import ToolCallLogitsProcessor
from klab.tools.protocol import (
    AGENTIC_V1_TOKENS,
    EFFORT_HIGH,
    EFFORT_LOW,
    EFFORT_MED,
    EFFORT_NONE,
    IM_END,
    IM_START,
    ROLE_ASSISTANT,
    THINK_END,
    THINK_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
    classify_thinking_effort,
)
from klab.tools.verifiers import verify_completion
from klab.training.trainer import train


def _train_agentic_tokenizer(root: Path, vocab_size: int = 512) -> Path:
    corpus = root / "corpus.jsonl"
    records = tool_use_injection_v2_records(seed=7, split="train", limit=32)
    extra_words = [
        f"document {i} weather forecast Austin Tokyo Berlin Toronto math answer 42 17 99 "
        f"python def solve return assert check step reasoning verify compute result "
        f"word_{i}_a word_{i}_b word_{i}_c pair_{i % 17}_{i % 29}"
        for i in range(96)
    ]
    lines = [json.dumps({"text": line}) for line in extra_words] + [
        json.dumps({"text": json.dumps(rec)}) for rec in records
    ]
    corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
    corpus_val = root / "corpus_val.jsonl"
    corpus_val.write_text(lines[0] + "\n", encoding="utf-8")
    cfg = TokenizerTrainConfig(
        schema_version=1,
        vocab_size=vocab_size,
        min_frequency=1,
        max_documents=256,
        control_protocol="agentic_v1",
        chat_template="agentic_v1",
        dataset=DatasetConfig(
            source="local_text",
            train_path=corpus,
            validation_path=corpus_val,
            license="CC0-1.0",
            cache_dir=root / "tok_cache",
            train_max_documents=256,
            validation_max_documents=16,
            train_max_tokens=65536,
            validation_max_tokens=1024,
        ),
        output_dir=root / "tok_agentic",
    )
    return train_tokenizer(cfg)


def _train_tiny_run(
    root: Path,
    tok_path: Path,
    *,
    name: str,
    seed: int = 7,
    mtp_heads: int = 0,
    with_engram_and_pkm: bool = False,
) -> tuple[str, Path]:
    model: dict = {
        "vocab_size": 512,
        "hidden_dim": 32,
        "ffn_dim": 64,
        "num_layers": 2,
        "num_heads": 2,
        "max_seq_len": 128,
        "role_embeddings": True,
        "mtp_heads": mtp_heads,
    }
    if with_engram_and_pkm:
        model["memory"] = "ngram"
        model["memory_table_size"] = 67
        model["memory_dim"] = 8
        model["memory_ngram_size"] = 2
        model["memory_ngram_orders"] = [2]
        model["memory_hash_heads"] = 1
        model["memory_boundary_token_ids"] = [3, 5, 13]
        model["layers"] = [
            {
                "blocks": [1],
                "ffn": {
                    "kind": "ultramem_v2",
                    "params": {
                        "num_heads": 2,
                        "key_dim": 8,
                        "num_subkeys": 4,
                        "top_m": 2,
                        "top_k": 2,
                        "tucker_rank": 2,
                        "value_ratio": 2,
                    },
                },
            }
        ]
    cfg = RunConfig.model_validate(
        {
            "schema_version": 2,
            "name": name,
            "seed": seed,
            "runtime": {"backend": "cpu", "precision": "fp32"},
            "dataset": {
                "source": "synthetic",
                "synthetic_task": "tool_use_and_injection",
                "cache_dir": str(root / f"cache_{name}"),
                "train_max_documents": 64,
                "validation_max_documents": 16,
                "train_max_tokens": 512,
                "validation_max_tokens": 256,
            },
            "tokenizer": {"path": str(tok_path)},
            "model": model,
            "training": {
                "seq_len": 64,
                "micro_batch_size": 2,
                "max_steps": 2,
                "max_tokens": 256,
            },
            "evaluation": {"every_steps": 2, "max_batches": 1},
            "optimizer": {
                "name": "adamw",
                "peak": 1e-3,
                "floor": 1e-4,
                "warmup_steps": 1,
            },
            "logging": {"root_dir": str(root / "runs")},
        }
    )
    run_id = train(cfg)
    return run_id, root / "runs" / run_id


def test_effort_tokens_auto_labeling_interleaved_thinking_and_budget_enforcer(
    tmp_path: Path,
) -> None:
    # 1. Exact IDs 14..17 mapped to <|effort_*|> and kept distinct in deepseek_safe_v1.
    tok_path = _train_agentic_tokenizer(tmp_path)
    tokenizer = load_tokenizer(tok_path)
    assert tokenizer.token_to_id(EFFORT_NONE) == 14
    assert tokenizer.token_to_id(EFFORT_LOW) == 15
    assert tokenizer.token_to_id(EFFORT_MED) == 16
    assert tokenizer.token_to_id(EFFORT_HIGH) == 17
    assert classify_thinking_effort(0) == "none"
    assert classify_thinking_effort(1) == "low"
    assert classify_thinking_effort(256) == "low"
    assert classify_thinking_effort(257) == "med"
    assert classify_thinking_effort(1024) == "med"
    assert classify_thinking_effort(1025) == "high"

    mem_map = build_memory_token_map(tok_path, mode="deepseek_safe_v1")
    effort_targets = {mem_map.token_ids[i] for i in range(14, 18)}
    assert len(effort_targets) == 4
    other_targets = {
        mem_map.token_ids[i]
        for i in range(tokenizer.get_vocab_size())
        if i not in range(14, 18)
    }
    assert effort_targets.isdisjoint(other_targets)

    # 2. klab data convert auto_effort_labels=True assigns none/low/med/high from think token length.
    raw_rows = []
    tiers = [
        ("none", ""),
        ("low", " ".join(f"step{j}" for j in range(10))),
        ("med", " ".join(f"token{j}" for j in range(300))),
        ("high", " ".join(f"deep{j}" for j in range(1100))),
    ]
    for idx in range(16):
        expected_tier, reasoning = tiers[idx % 4]
        raw_rows.append(
            {
                "row_id": f"r-{idx}-{expected_tier}",
                "messages": [
                    {"role": "user", "content": f"Solve problem {idx}"},
                    {
                        "role": "assistant",
                        "reasoning_content": reasoning,
                        "content": f"Answer is {idx}.",
                    },
                ],
            }
        )
    raw_path = tmp_path / "effort_raw.jsonl"
    raw_path.write_text(
        "\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8"
    )
    decl_path = tmp_path / "convert_effort.json"
    decl_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": {"kind": "local", "files": {"train": "effort_raw.jsonl"}},
                "license": "CC0-1.0",
                "attribution": "effort test fixture",
                "splits": {
                    "mode": "hash",
                    "split": "train",
                    "key": ["row_id"],
                    "validation_fraction": 0.25,
                },
                "mapping": {
                    "kind": "chat",
                    "messages_field": "messages",
                    "loss_mode": "assistant_only",
                    "auto_effort_labels": True,
                },
                "limits": {"max_rows": 100, "max_record_bytes": 1048576},
            }
        ),
        encoding="utf-8",
    )
    conv_dir = tmp_path / "converted_effort"
    cache_dir = tmp_path / "conv_cache"
    convert_dataset(decl_path, conv_dir, cache_dir)
    verify_conversion(conv_dir, cache_dir)

    seen_efforts: set[str] = set()
    for split_file in (conv_dir / "train.jsonl", conv_dir / "validation.jsonl"):
        for line in split_file.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            user_txt = rec["messages"][0]["content"]
            idx = int(user_txt.split()[-1])
            expected_tier = tiers[idx % 4][0]
            assert rec["messages"][1]["effort"] == expected_tier
            seen_efforts.add(expected_tier)
    assert seen_efforts == {"none", "low", "med", "high"}

    # Packing emits <|effort_*|> as unsupervised assistant control prefix (loss_mask == 0).
    pack_cfg = RunConfig.model_validate(
        {
            "schema_version": 2,
            "name": "effort-pack",
            "seed": 7,
            "runtime": {"backend": "cpu", "precision": "fp32"},
            "dataset": {
                "source": "local_chat",
                "chat_template": "agentic_v1",
                "license": "CC0-1.0",
                "train_path": str(conv_dir / "train.jsonl"),
                "validation_path": str(conv_dir / "validation.jsonl"),
                "cache_dir": str(tmp_path / "pack_cache"),
                "train_max_documents": 64,
                "validation_max_documents": 32,
                "train_max_tokens": 4096,
                "validation_max_tokens": 1024,
            },
            "tokenizer": {"path": str(tok_path)},
            "model": {
                "vocab_size": 512,
                "hidden_dim": 32,
                "ffn_dim": 64,
                "num_layers": 2,
                "num_heads": 2,
                "max_seq_len": 64,
            },
            "training": {
                "seq_len": 64,
                "micro_batch_size": 2,
                "max_steps": 1,
                "max_tokens": 128,
            },
            "evaluation": {"every_steps": 1, "max_batches": 1},
            "optimizer": {
                "name": "adamw",
                "peak": 1e-3,
                "floor": 1e-4,
                "warmup_steps": 0,
            },
            "logging": {"root_dir": str(tmp_path / "runs")},
        }
    )
    prepared = prepare_data(pack_cfg, tokenizer)
    train_ids = np.load(prepared.root / "train.npy")
    train_sup = np.load(prepared.root / "train_supervision.npy")
    train_roles = np.load(prepared.root / "train_role_ids.npy")
    effort_mask = np.isin(train_ids, [14, 15, 16, 17])
    assert int(effort_mask.sum()) > 0
    assert int(train_sup[effort_mask].sum()) == 0
    assert np.all(train_roles[effort_mask] == ROLE_ASSISTANT)

    # 3. Interleaved Thinking in BOTH Jinja2 chat_template and klab.evaluation.chat:
    #    Prior completed user turn thinking is stripped; active user turn intermediate
    #    assistant -> tool -> assistant thinking is preserved verbatim (KV-cache prefix stable!).
    tpl = jinja2.Template(agentic_v1_jinja_template())
    multi_messages = [
        {"role": "system", "content": "Helper"},
        {"role": "user", "content": "Turn 1 question"},
        {
            "role": "assistant",
            "reasoning_content": "PRIOR_TURN_SECRET_THOUGHT",
            "content": "Turn 1 answer",
        },
        {"role": "user", "content": "Turn 2 active tool loop"},
        {
            "role": "assistant",
            "reasoning_content": "ACTIVE_STEP_1_THOUGHT",
            "tool_calls": [
                {
                    "id": "c0",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Austin"},
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c0", "name": "get_weather", "content": "82F"},
    ]
    rendered_step1 = tpl.render(
        messages=multi_messages,
        tools=DEFAULT_TOOLS[:1],
        add_generation_prompt=True,
        reasoning_effort="med",
    )
    assert "PRIOR_TURN_SECRET_THOUGHT" not in rendered_step1
    assert "Turn 1 answer" in rendered_step1
    assert f"{THINK_START}ACTIVE_STEP_1_THOUGHT{THINK_END}" in rendered_step1
    assert rendered_step1.endswith(f"{IM_START}assistant\n{EFFORT_MED}")

    # Adding another intermediate step in the SAME user turn is strictly prefix-preserving!
    multi_messages_step2 = [
        *multi_messages,
        {
            "role": "assistant",
            "reasoning_content": "ACTIVE_STEP_2_THOUGHT",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "65F"},
    ]
    rendered_step2 = tpl.render(
        messages=multi_messages_step2,
        tools=DEFAULT_TOOLS[:1],
        add_generation_prompt=True,
        reasoning_effort="med",
    )
    prefix_before_gen = rendered_step1.removesuffix(
        f"{IM_START}assistant\n{EFFORT_MED}"
    )
    assert rendered_step2.startswith(prefix_before_gen)
    assert f"{THINK_START}ACTIVE_STEP_1_THOUGHT{THINK_END}" in rendered_step2
    assert f"{THINK_START}ACTIVE_STEP_2_THOUGHT{THINK_END}" in rendered_step2

    # Same Interleaved Thinking check via klab.evaluation.chat.format_chat_prompt!
    chat_history = [
        ChatMessage("user", "Turn 1"),
        ChatMessage("assistant", f"{THINK_START}OLD_THINK{THINK_END}Turn 1 reply"),
        ChatMessage("user", "Turn 2"),
        ChatMessage(
            "assistant",
            f"{THINK_START}ACTIVE_THINK{THINK_END}{TOOL_CALL_START}"
            '{"arguments":{"city":"Austin"},"id":"c0","name":"get_weather"}'
            f"{TOOL_CALL_END}",
        ),
        ChatMessage("tool", "82F", tool_call_id="c0", name="get_weather"),
    ]
    chat_prompt = format_chat_prompt(
        chat_history,
        None,
        system="Helper",
        template=BUILTIN["agentic_v1"],
        effort="low",
    )
    assert "OLD_THINK" not in chat_prompt
    assert "Turn 1 reply" in chat_prompt
    assert f"{THINK_START}ACTIVE_THINK{THINK_END}" in chat_prompt
    assert chat_prompt.endswith(f"{IM_START}assistant\n{EFFORT_LOW}")

    # 4. Thinking-Budget Enforcer in ToolCallLogitsProcessor:
    #    - effort="none" masks <|think_start|> to -inf.
    #    - Active thinking reaching max_think_tokens force-emits `\n<|think_end|>\n` cleanly!
    tid_think_start = tokenizer.token_to_id(THINK_START)
    tid_think_end = tokenizer.token_to_id(THINK_END)
    tid_effort_none = tokenizer.token_to_id(EFFORT_NONE)
    assert None not in (tid_think_start, tid_think_end, tid_effort_none)

    proc_none = ToolCallLogitsProcessor(tokenizer, DEFAULT_TOOLS)
    proc_none.reset([tokenizer.token_to_id(IM_START), tid_effort_none])
    assert proc_none.active_max_think_tokens == 0
    logits = torch.zeros(tokenizer.get_vocab_size())
    logits[tid_think_start] = 50.0
    assert proc_none(logits)[tid_think_start].item() == -torch.inf

    proc_cap = ToolCallLogitsProcessor(tokenizer, max_think_tokens=3)
    proc_cap.reset([tid_think_start])
    # Emit 3 non-stop thinking tokens -> 4th call must force-emit `\n<|think_end|>\n`!
    filler_tok = tokenizer.encode("hello", add_special_tokens=False).ids[0]
    for _ in range(3):
        proc_cap.observe(filler_tok)
    emitted_close: list[int] = []
    for _ in range(3):
        scores = proc_cap(torch.zeros(tokenizer.get_vocab_size()))
        chosen = int(scores.argmax().item())
        emitted_close.append(chosen)
        proc_cap.observe(chosen)
        if proc_cap.state == "NORMAL" and not proc_cap._forced_queue:
            break
    decoded_close = tokenizer.decode(emitted_close, skip_special_tokens=False)
    assert THINK_END in decoded_close
    assert proc_cap.state == "NORMAL"
    assert proc_cap.budget_enforced_closes == 1

    # End-to-end inside generate() with max_think_tokens=2 never loops infinitely.
    run_id, _ = _train_tiny_run(tmp_path, tok_path, name="budget-smoke")
    loaded = load_run(run_id, tmp_path / "runs")
    cap_proc = ToolCallLogitsProcessor(loaded.tokenizer, max_think_tokens=2)
    out = generate(
        loaded.model,
        loaded.tokenizer,
        f"{IM_START}assistant\n{THINK_START}",
        loaded.config.model.max_seq_len,
        10,
        loaded.device,
        logits_processor=cap_proc,
    )
    assert THINK_END in out


def test_reverse_speculative_decoding_score_reject_and_interactive(
    tmp_path: Path,
) -> None:
    tok_path = _train_agentic_tokenizer(tmp_path)
    student_id, _ = _train_tiny_run(tmp_path, tok_path, name="rsd-student", seed=11)
    teacher_id, _ = _train_tiny_run(tmp_path, tok_path, name="rsd-teacher", seed=29)
    student = load_run(student_id, tmp_path / "runs")
    teacher = load_run(teacher_id, tmp_path / "runs")

    # 1. score_reject mode over embedded teacher candidates with math, tool_ast, and python_test verifiers.
    prompts = [
        {
            "id": "math-1",
            "prompt": "Compute 21 + 21.",
            "verifier": {"kind": "numeric", "expected": 42},
            "teacher_responses": [
                f"{THINK_START}21 plus 21 equals 41.{THINK_END}The answer is \\boxed{{41}}.",
                f"{THINK_START}21 plus 21 equals 42.{THINK_END}The answer is \\boxed{{42}}.",
            ],
        },
        {
            "id": "tool-1",
            "prompt": "Weather in Austin?",
            "tools": DEFAULT_TOOLS[:1],
            "verifier": {
                "kind": "tool_ast",
                "expected_calls": [
                    {"name": "get_weather", "arguments": {"city": "Austin"}}
                ],
            },
            "teacher_responses": [
                (
                    f"{THINK_START}Fetch Austin weather.{THINK_END}"
                    f"{TOOL_CALL_START}"
                    '{"arguments":{"city":"Austin"},"id":"call_0","name":"get_weather"}'
                    f"{TOOL_CALL_END}"
                )
            ],
        },
        {
            "id": "code-1",
            "prompt": "Write solve(x) returning x * 2.",
            "verifier": {
                "kind": "python_test",
                "tests": "assert solve(3) == 6 and solve(0) == 0",
            },
            "teacher_responses": [
                f"{THINK_START}Double x.{THINK_END}```python\ndef solve(x):\n    return x * 2\n```"
            ],
        },
        {
            "id": "fail-1",
            "prompt": "Unverified prompt.",
            "verifier": {"kind": "exact", "expected": "EXACT_PASS"},
            "teacher_responses": ["WRONG_OUTPUT"],
        },
    ]
    prompts_file = tmp_path / "rsd_prompts.jsonl"
    prompts_file.write_text(
        "\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "rsd_out"
    receipt = distill_rsd(
        prompts_file,
        student,
        out_dir,
        mode="score_reject",
        prob_threshold=0.0,
        max_low_prob_fraction=1.0,
        validation_fraction=0.25,
    )
    assert receipt["accepted_count"] == 3
    assert receipt["rejected_count"] == 1
    assert (out_dir / "receipt.json").is_file()
    excluded = [
        json.loads(line)
        for line in (out_dir / "excluded.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert excluded == [{"id": "fail-1", "reason": "verifier_failed:exact_mismatch"}]
    # Accepted records are valid v2 local_chat records with automatic effort labels!
    all_accepted = [
        json.loads(line)
        for p in (out_dir / "train.jsonl", out_dir / "validation.jsonl")
        for line in p.read_text(encoding="utf-8").splitlines()
    ]
    assert len(all_accepted) == 3
    assert all(
        r["format_version"] == 2 and r["loss_mode"] == "assistant_only"
        for r in all_accepted
    )
    assert all(r["messages"][-1]["effort"] == "low" for r in all_accepted)

    # High-surprisal rejection check: threshold=1.0 rejects every token -> 0 accepted.
    score = score_trace_under_student(
        student,
        f"{IM_START}user\nHi{IM_END}\n{IM_START}assistant\n",
        "Answer is 42.",
        prob_threshold=0.99,
    )
    assert score.token_count > 0 and score.low_prob_fraction > 0.5

    # 2. Interactive step-level RSD: threshold=0.99 forces resampling from P_student;
    #    threshold=0.0 accepts every teacher token without resampling!
    prompt = f"{IM_START}user\nCompute 21 + 21.{IM_END}\n{IM_START}assistant\n"
    _, score_zero, resampled_zero = generate_interactive_rsd_trace(
        student,
        teacher,
        prompt,
        max_new_tokens=12,
        prob_threshold=0.0,
        temperature=0.0,
        seed=42,
    )
    assert score_zero.token_count > 0 and resampled_zero == 0

    _, score_high, resampled_high = generate_interactive_rsd_trace(
        student,
        teacher,
        prompt,
        max_new_tokens=12,
        prob_threshold=0.99,
        temperature=0.0,
        seed=42,
    )
    assert score_high.token_count > 0 and resampled_high > 0


def test_rlvr_post_solution_overthinking_penalty_and_grpo_with_frozen_memory(
    tmp_path: Path,
) -> None:
    # 1. Verify decoupled post-solution overthinking penalty:
    #    Deep early exploration BEFORE determining the answer gets 0.0 penalty;
    #    redundant thinking AFTER determining the answer gets penalized (> 0)
    #    while still outranking incorrect rollouts.
    verifier = {"kind": "numeric", "expected": 42}
    deep_exploration = " ".join(f"explore{i}" for i in range(120))
    clean_deep = (
        f"{THINK_START}{deep_exploration} therefore final value is 42.{THINK_END}"
        "\\boxed{42}"
    )
    bloated_post = (
        f"{THINK_START}quick step gives 42. "
        + " ".join(f"recheck{i}" for i in range(120))
        + f"{THINK_END}\\boxed{{42}}"
    )
    wrong_short = f"{THINK_START}guess 99.{THINK_END}\\boxed{{99}}"

    r_clean = score_rollout_with_overthinking_penalty(
        clean_deep,
        verifier,
        overthinking_penalty_weight=0.05,
        overthinking_grace_tokens=16,
        overthinking_max_penalty=0.5,
    )
    r_bloated = score_rollout_with_overthinking_penalty(
        bloated_post,
        verifier,
        overthinking_penalty_weight=0.05,
        overthinking_grace_tokens=16,
        overthinking_max_penalty=0.5,
    )
    r_wrong = score_rollout_with_overthinking_penalty(wrong_short, verifier)

    assert r_clean.passed and r_clean.overthinking_penalty == 0.0
    assert r_clean.total_reward == 1.0
    assert r_bloated.passed and r_bloated.post_solution_think_tokens > 100
    assert 0.0 < r_bloated.overthinking_penalty <= 0.5
    assert r_clean.total_reward > r_bloated.total_reward > r_wrong.total_reward == 0.0

    # Tool-AST decoupled overthinking penalty & python_test verifier check.
    tool_ver = {
        "kind": "tool_ast",
        "expected_calls": [{"name": "get_weather", "arguments": {"city": "Austin"}}],
    }
    tool_clean = (
        f"{THINK_START}Need weather info for Austin using get_weather.{THINK_END}"
        f"{TOOL_CALL_START}"
        '{"arguments":{"city":"Austin"},"id":"c0","name":"get_weather"}'
        f"{TOOL_CALL_END}"
    )
    tool_bloated = (
        f"{THINK_START}Use get_weather for Austin. "
        + " ".join(f"extra{i}" for i in range(80))
        + f"{THINK_END}{TOOL_CALL_START}"
        '{"arguments":{"city":"Austin"},"id":"c0","name":"get_weather"}'
        f"{TOOL_CALL_END}"
    )
    rt_clean = score_rollout_with_overthinking_penalty(
        tool_clean, tool_ver, tools=DEFAULT_TOOLS[:1]
    )
    rt_bloated = score_rollout_with_overthinking_penalty(
        tool_bloated, tool_ver, tools=DEFAULT_TOOLS[:1]
    )
    assert rt_clean.passed and rt_clean.overthinking_penalty == 0.0
    assert rt_bloated.passed and rt_bloated.overthinking_penalty > 0.0

    py_ok = verify_completion(
        "```python\ndef add(a, b):\n    return a + b\n```",
        {"kind": "python_test", "tests": "assert add(2, 3) == 5"},
    )
    assert py_ok.passed and py_ok.reward == 1.0

    # Group advantages: zero-variance vs mixed.
    adv_zero, is_zero = compute_group_advantages([1.0, 1.0, 1.0, 1.0])
    assert is_zero and adv_zero == [0.0, 0.0, 0.0, 0.0]
    adv_mix, is_zero_mix = compute_group_advantages([1.0, 0.8, 0.0, 0.0])
    assert not is_zero_mix and adv_mix[0] > adv_mix[1] > adv_mix[2]

    # 2. End-to-end GRPO/RLVR run on a hybrid model with Engram + UltraMemV2 PKM + MTP head:
    #    - Freezes Engram & UltraMemV2 lookup tables (bit-identical after RLVR steps!)
    #    - Uses MuonAdamW + BF16+SR + MTPSpeculation
    #    - Produces a verified Lab checkpoint loadable via load_run().
    tok_path = _train_agentic_tokenizer(tmp_path)
    parent_id, parent_dir = _train_tiny_run(
        tmp_path,
        tok_path,
        name="rlvr-parent-hybrid",
        mtp_heads=1,
        with_engram_and_pkm=True,
    )
    parent_loaded = load_run(parent_id, tmp_path / "runs")
    parent_state = {
        k: v.detach().clone() for k, v in parent_loaded.model.state_dict().items()
    }
    mem_keys = [k for k in parent_state if is_sparse_memory_table_parameter(k)]
    assert mem_keys, "expected Engram and UltraMemV2 table tensors to be detected"

    rlvr_prompts = tmp_path / "rlvr_prompts.jsonl"
    rlvr_prompts.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "p1",
                        "prompt": "Compute 2 + 2.",
                        "verifier": {"kind": "substring", "expected": "a"},
                    }
                ),
                json.dumps(
                    {
                        "id": "p2",
                        "prompt": "Check Austin weather.",
                        "verifier": {"kind": "numeric", "expected": 42},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rlvr_yaml = tmp_path / "rlvr.yaml"
    rlvr_out = tmp_path / "rlvr_runs" / "darkmatter-rlvr-smoke"
    rlvr_yaml.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "darkmatter-rlvr-smoke",
                "seed": 7,
                "parent_checkpoint": str(parent_dir),
                "prompts_path": str(rlvr_prompts),
                "output_dir": str(rlvr_out),
                "runtime": {
                    "backend": "cpu",
                    "precision": "bf16",
                    "master_weight_dtype": "bf16_sr",
                },
                "grpo": {
                    "group_size": 4,
                    "max_steps": 2,
                    "prompts_per_step": 2,
                    "max_new_tokens": 12,
                    "temperature": 0.9,
                    "top_k": 32,
                    "use_mtp_speculation": True,
                    "greedy_anchor": True,
                    "constrain_tools": True,
                },
                "optimizer": {
                    "name": "muon_adamw",
                    "lr": 1e-4,
                    "adamw_lr": 5e-5,
                    "freeze_memory_tables": True,
                    "memory_table_lr_scale": 0.0,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_cfg = load_rlvr_config(rlvr_yaml)
    assert isinstance(loaded_cfg, RLVRConfig)
    receipt = run_rlvr(loaded_cfg)

    assert receipt["steps"] == 2
    assert receipt["frozen_memory_params"] > 0
    assert receipt["mtp_speculation_used"] is True
    assert receipt["mtp_drafted_tokens"] > 0
    assert (rlvr_out / "rlvr_receipt.json").is_file()
    assert (
        len((rlvr_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    )

    # Resulting RLVR run loads directly through Lab's verified load_run()!
    rlvr_loaded = load_run("darkmatter-rlvr-smoke", tmp_path / "rlvr_runs")
    rlvr_state = rlvr_loaded.model.state_dict()
    # Frozen Engram & UltraMemV2 value tables stayed identical (cast to bf16 under bf16_sr)!
    for k in mem_keys:
        torch.testing.assert_close(
            rlvr_state[k].float(),
            parent_state[k].to(rlvr_state[k].dtype).float(),
            atol=0.0,
            rtol=0.0,
        )

    # Refusal check: freeze_memory_tables=True with non-zero memory_table_lr_scale rejected.
    with pytest.raises(ValueError, match="memory_table_lr_scale"):
        RLVROptimizerConfig(freeze_memory_tables=True, memory_table_lr_scale=0.1)
    assert GRPOConfig().group_size == 8
    assert RLVRRuntimeConfig().master_weight_dtype == "bf16_sr"
    assert len(AGENTIC_V1_TOKENS) == 16


def test_engram_skip_address_tokens_and_sparse_freeze_bridge(tmp_path: Path) -> None:
    """Verify memory_skip_address_token_ids parity, 0.0 sparse LR freeze, conversion filters, and RSDConfig."""
    import numpy as np
    import torch

    from klab.config.models import (
        ActivationCheckpointingConfig,
        AttentionConfig,
        ModelConfig,
        MuonAdamWConfig,
        RunConfig,
    )
    from klab.data.conversion import (
        convert_dataset,
        load_declaration,
        verify_conversion,
    )
    from klab.data.rsd import load_rsd_config
    from klab.model.engram_nvme import (
        TieredNVMeEngramStore,
        _collect_port_specs,
        _hash_port_cpu,
    )
    from klab.model.memory import TokenNgramMemory
    from klab.model.transformer import DenseLM
    from klab.model.ultramem_v2 import UltraMemV2ValuePool
    from klab.rlvr.config import RLVRRuntimeConfig
    from klab.training.continuation import rope_extension_transition
    from klab.ultramem_v2 import UltraMemV2Params

    # 1. Engram skip_address_token_ids bridges smoothly across <|think_end|>
    #    while boundary_token_ids still hard-reset, with bit-exact parity across
    #    forward(), incremental forward_last(), and tiered_nvme CPU prefetch!
    boundary_ids = (3, 5, 13)
    skip_ids = (8, 9, 14, 15, 16, 17)
    mem = TokenNgramMemory(
        hidden_dim=16,
        table_size=101,
        ngram_size=3,
        value_dim=8,
        ngram_orders=(2, 3),
        hash_heads=2,
        table_sizes=(101, 103, 107, 109),
        hash_seed=42,
        vocab_size=256,
        padding_token_id=0,
        boundary_token_ids=boundary_ids,
        skip_address_token_ids=skip_ids,
    )
    # Sequence: [A=30, B=31, <|effort_med|>=16, <|think_start|>=8, C=32, D=33,
    #            <|think_end|>=9, <|tool_call_start|>=10, <|im_end|>=5, <|effort_low|>=15, E=34]
    seq = torch.tensor([[30, 31, 16, 8, 32, 33, 9, 10, 5, 15, 34]], dtype=torch.long)
    shifts = mem._shifted_inputs(seq, 3)
    # At pos 4 (C=32): skipped 16 and 8 -> [32, 31, 30]
    assert [int(s[0, 4]) for s in shifts] == [32, 31, 30]
    # At pos 6 (<|think_end|>=9): skipped -> [0, 0, 0]
    assert [int(s[0, 6]) for s in shifts] == [0, 0, 0]
    # At pos 7 (<|tool_call_start|>=10): bridges cleanly across <|think_end|> -> [10, 33, 32]
    assert [int(s[0, 7]) for s in shifts] == [10, 33, 32]
    # At pos 10 (E=34): hard reset after <|im_end|>=5 even across <|effort_low|>=15 -> [34, 0, 0]
    assert [int(s[0, 10]) for s in shifts] == [34, 0, 0]

    # Exact parity with incremental forward_last() and tiered_nvme _hash_port_cpu()
    mem.eval()
    hidden = torch.randn(1, seq.shape[1], 16)
    full_out = mem(hidden, seq)
    inc_out, _ = mem.forward_last(hidden[:, 7:8], seq[:, :8])
    torch.testing.assert_close(inc_out, full_out[:, 7:8], atol=1e-6, rtol=1e-6)

    model_cfg = ModelConfig(
        vocab_size=260,
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        ffn_dim=32,
        max_seq_len=32,
        memory="ngram",
        memory_injection="after_block",
        memory_block_index=0,
        memory_ngram_size=3,
        memory_ngram_orders=(2, 3),
        memory_hash_heads=2,
        memory_dim=8,
        memory_table_size=101,
        memory_table_sizes=(101, 103, 107, 109),
        memory_hash_seed=42,
        memory_boundary_token_ids=boundary_ids,
        memory_skip_address_token_ids=skip_ids,
    )
    lm = DenseLM(model_cfg, AttentionConfig())
    specs = _collect_port_specs(lm)
    assert len(specs) == 1
    cpu_addrs = _hash_port_cpu(specs[0], seq.numpy())
    torch_addrs = lm.memory._all_addresses(seq)
    for ca, ta in zip(cpu_addrs, torch_addrs, strict=True):
        assert np.array_equal(ca, ta.numpy())

    # Refusal: boundary and skip sets must be disjoint (caught directly on ModelConfig)
    with pytest.raises(ValueError, match="disjoint"):
        ModelConfig.model_validate(
            {
                **model_cfg.model_dump(mode="json"),
                "memory_skip_address_token_ids": [5, 8],
            }
        )

    # 2. Sparse 0.0 LR freeze on UltraMemV2 & TieredNVMeEngramStore + --promote transition
    assert UltraMemV2Params(sparse_lr_multiplier=0.0).sparse_lr_multiplier == 0.0
    pool = UltraMemV2ValuePool(total_slots=16, value_dim=8, sparse_lr_multiplier=0.0)
    assert pool.sparse_trainable is False
    before_vals = pool.values.detach().clone()
    pool.record_sparse_grad(torch.tensor([[1, 2]]), torch.ones(1, 2), torch.ones(1, 8))
    assert (
        pool.step_sparse_adagrad(lr=1e-2, update_index=1, seed=0, stream_id=0) is False
    )
    torch.testing.assert_close(pool.values, before_vals, atol=0.0, rtol=0.0)

    store = TieredNVMeEngramStore(
        tmp_path / "nvme_frozen",
        stream_table_sizes=(101,),
        memory_dim=8,
        storage_dtype="bf16",
        hot_cache_gib=0.01,
        io_mode="madvise",
        lr_multiplier=0.0,
    )
    try:
        assert store.sparse_trainable is False
        store.record_sparse_grad(torch.tensor([0, 1]), torch.ones(2, 8))
        assert store.step_sparse_adagrad(lr=1e-2, update_index=1, seed=0) == 0
    finally:
        store.close()

    assert (
        MuonAdamWConfig(memory_table_lr_multiplier=0.0).memory_table_lr_multiplier
        == 0.0
    )

    # Promotion allows changing memory_skip_address_token_ids and ultramem_v2.sparse_lr_multiplier
    base_run = RunConfig.model_validate(
        {
            "schema_version": 2,
            "name": "promote-src",
            "seed": 42,
            "model": {
                **model_cfg.model_dump(mode="json"),
                "memory_skip_address_token_ids": [],
                "layers": [
                    {
                        "blocks": [1],
                        "ffn": {
                            "kind": "ultramem_v2",
                            "params": {
                                "num_heads": 1,
                                "key_dim": 8,
                                "num_subkeys": 8,
                                "top_m": 4,
                                "top_k": 4,
                                "tucker_rank": 2,
                                "value_dim": 8,
                                "sparse_lr_multiplier": 5.0,
                            },
                        },
                    }
                ],
            },
            "training": {
                "seq_len": 16,
                "micro_batch_size": 1,
                "gradient_accumulation": 1,
                "max_steps": 20,
                "max_tokens": 320,
            },
            "tokenizer": {"path": str(tmp_path / "tok.json")},
            "dataset": {
                "source": "local_text",
                "license": "MIT",
                "train_path": str(tmp_path / "t.jsonl"),
                "validation_path": str(tmp_path / "v.jsonl"),
                "cache_dir": str(tmp_path / "cache"),
                "train_max_documents": 10,
                "validation_max_documents": 2,
                "train_max_tokens": 100,
                "validation_max_tokens": 20,
            },
            "logging": {"root_dir": str(tmp_path / "runs")},
        }
    )
    child_dict = base_run.model_dump(mode="json")
    child_dict["name"] = "promote-dst"
    child_dict["model"]["memory_skip_address_token_ids"] = list(skip_ids)
    child_dict["model"]["layers"][0]["ffn"]["params"]["sparse_lr_multiplier"] = 0.0
    child_run = RunConfig.model_validate(child_dict)
    decision = rope_extension_transition(base_run, child_run)
    assert decision is not None
    assert decision["memory_skip_address_token_ids"]["target"] == list(skip_ids)
    assert decision["ultramem_v2_sparse_lr_multiplier"] == {
        "source": [5.0],
        "target": [0.0],
    }

    # 3. ConversionDeclaration.filters (e.g. average_test_score == 1.0)
    raw_code = tmp_path / "code.jsonl"
    raw_code.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"r{i}",
                    "input": f"Write fn_{i}",
                    "output": f"def fn_{i}(): return {i}",
                    "average_test_score": 1.0 if i % 2 == 0 else 0.5,
                }
            )
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    conv_yaml = tmp_path / "conv.yaml"
    conv_yaml.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": {"kind": "local", "files": {"train": "code.jsonl"}},
                "license": "CC-BY-4.0",
                "attribution": "unit-test",
                "splits": {
                    "mode": "hash",
                    "split": "train",
                    "key": ["id"],
                    "validation_fraction": 0.4,
                },
                "filters": [{"field": "average_test_score", "op": "eq", "value": 1.0}],
                "mapping": {
                    "kind": "instruction",
                    "prompt": "{input}",
                    "response": "{output}",
                    "loss_mode": "assistant_only",
                },
                "limits": {"max_rows": 100, "max_record_bytes": 65536},
            }
        ),
        encoding="utf-8",
    )
    decl, _ = load_declaration(conv_yaml)
    assert len(decl.filters) == 1
    conv_out = tmp_path / "conv_out"
    conv_cache = tmp_path / "conv_cache"
    convert_dataset(conv_yaml, conv_out, conv_cache)
    receipt = verify_conversion(conv_out, conv_cache)
    assert receipt["reads"]["train"]["excluded"]["filtered"] == 5
    assert (
        receipt["outputs"]["train"]["rows"] + receipt["outputs"]["validation"]["rows"]
        == 5
    )

    # 4. RSDConfig & RLVRRuntimeConfig(activation_checkpointing=ffn_only)
    rsd_yaml = tmp_path / "rsd.yaml"
    rsd_yaml.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "darkmatter-rsd",
                "prompts": "prompts.jsonl",
                "student_run": "darkmatter-stage2",
                "teacher_endpoint": "http://127.0.0.1:8000/v1/chat/completions",
                "teacher_model": "Qwen/Qwen3.8-27B-FP8",
                "output": "rsd_out",
                "mode": "score_reject",
                "threshold": 0.02,
            }
        ),
        encoding="utf-8",
    )
    rsd_cfg = load_rsd_config(rsd_yaml)
    assert rsd_cfg.threshold == 0.02
    assert rsd_cfg.prompts == (tmp_path / "prompts.jsonl").resolve()

    rlvr_rt = RLVRRuntimeConfig(
        backend="xpu",
        device_index=0,
        secondary_device_indices=(1, 2, 3),
        precision="bf16",
        master_weight_dtype="bf16_sr",
        activation_checkpointing=ActivationCheckpointingConfig(
            enabled=True, strategy="ffn_only"
        ),
    )
    assert rlvr_rt.secondary_device_indices == (1, 2, 3)
    assert rlvr_rt.activation_checkpointing.strategy == "ffn_only"
