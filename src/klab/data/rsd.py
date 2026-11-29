"""Reverse Speculative Decoding (RSD) student-aligned trace generator.

Implements Kim et al., "In Their Own Words" (arXiv:2509.22230), preventing
high-surprisal teacher tokens from degrading a small student backbone during
distillation/SFT:

1. ``score_reject`` mode scores candidate teacher reasoning/tool traces under
   the local ``klab`` Student's exact probability distribution
   ``P_student(y_t | context)`` and keeps only verifier-passing trajectories
   whose low-probability token fraction stays within budget (choosing the most
   student-aligned verified trace per prompt).
2. ``interactive`` mode runs step-level Reverse Speculative Decoding between a
   Teacher and the local ``klab`` Student: at each step, tokens proposed by the
   Teacher with ``P_student(y_t | context) < prob_threshold`` (default ``0.02``)
   are rejected and resampled directly from ``P_student``, keeping only
   verifier-passing trajectories via rejection sampling.

Outputs an atomically published, verified ``local_chat`` directory containing
``train.jsonl``, ``validation.jsonl`` (v2 records with automatic ``<|effort_*|>``
labels and STI sanitization), ``excluded.jsonl``, and a sealed ``receipt.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from klab.canonical import canonical_digest, canonical_json, reject_duplicate_keys
from klab.documents import read_document
from klab.progress import ProgressReporter
from klab.result_publication import sync_directory
from klab.runtime_advisories import (
    evaluate_rsd_advisories,
    phase_status_path_for_output,
    write_phase_status,
)
from klab.safe_io import rename_noreplace, write_canonical_json
from klab.tools.parser import parse_assistant_output
from klab.tools.protocol import (
    EFFORT_LEVELS,
    IM_END,
    IM_START,
    TOOL_RESPONSE_END,
    TOOL_RESPONSE_START,
    TOOLS_END,
    TOOLS_START,
    canonical_tool_schema_json,
    classify_thinking_effort,
    effort_token,
    estimate_thinking_tokens,
    strip_invisible_unicode_tags,
)
from klab.tools.verifiers import verify_completion
from klab.training.manifest import sha256_file, source_identity

if TYPE_CHECKING:
    import torch

    from klab.evaluation.inference import LoadedRun

FORMAT = "klab_rsd_distill_v1"
RECEIPT = "receipt.json"
_SPLIT_DOMAIN = "klab-rsd-split-v1"


@dataclass(frozen=True)
class TraceScore:
    """Student probability statistics for one candidate completion."""

    token_count: int
    mean_prob: float
    min_prob: float
    low_prob_tokens: int
    low_prob_fraction: float
    mean_nll: float


@dataclass(frozen=True)
class RSDPromptItem:
    """One prompt + verifier specification read from the RSD input JSONL."""

    identifier: str
    messages: list[dict[str, Any]]
    verifier: dict[str, Any]
    tools: list[dict[str, Any]] = ()  # type: ignore[assignment]
    effort: str | None = None
    teacher_responses: tuple[str, ...] = ()


def _render_rsd_prompt(item: RSDPromptItem) -> str:
    """Render an ``agentic_v1`` prompt ending right where the assistant responds."""
    parts: list[str] = []
    messages = list(item.messages)
    has_system = bool(messages and messages[0].get("role") == "system")
    if has_system or item.tools:
        parts.append(f"{IM_START}system\n")
        if has_system:
            parts.append(str(messages[0]["content"]).strip())
        if item.tools:
            if has_system:
                parts.append("\n")
            parts.append(
                f"{TOOLS_START}{canonical_tool_schema_json(item.tools)}{TOOLS_END}"
            )
        parts.append(f"{IM_END}\n")
    start_idx = 1 if has_system else 0
    for msg in messages[start_idx:]:
        role = str(msg["role"])
        if role == "user":
            clean = strip_invisible_unicode_tags(str(msg["content"])).strip()
            parts.append(f"{IM_START}user\n{clean}{IM_END}\n")
        elif role == "assistant":
            parts.append(
                f"{IM_START}assistant\n{str(msg.get('content', '')).strip()}{IM_END}\n"
            )
        elif role == "tool":
            payload = json.dumps(
                {
                    "content": strip_invisible_unicode_tags(
                        str(msg["content"])
                    ).strip(),
                    "id": str(msg.get("tool_call_id", "")),
                    "name": str(msg.get("name", "")),
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            parts.append(
                f"{IM_START}tool\n{TOOL_RESPONSE_START}{payload}{TOOL_RESPONSE_END}{IM_END}\n"
            )
    prefix = f"{IM_START}assistant\n"
    if item.effort is not None:
        prefix += effort_token(item.effort)
    parts.append(prefix)
    return "".join(parts)


def load_rsd_prompts(path: Path) -> list[RSDPromptItem]:
    """Read and strictly validate a JSONL prompt/verifier file for RSD."""
    items: list[RSDPromptItem] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            row = json.loads(stripped, object_pairs_hook=reject_duplicate_keys)
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_no}: prompt row must be a JSON object")
            identifier = str(row.get("id") or f"prompt-{line_no}")
            if "messages" in row:
                messages = row["messages"]
                if not isinstance(messages, list) or not messages:
                    raise ValueError(
                        f"{path}:{line_no}: messages must be a non-empty list"
                    )
            elif "prompt" in row and isinstance(row["prompt"], str):
                messages = []
                if isinstance(row.get("system"), str) and row["system"].strip():
                    messages.append(
                        {"role": "system", "content": row["system"].strip()}
                    )
                messages.append({"role": "user", "content": row["prompt"]})
            else:
                raise ValueError(
                    f"{path}:{line_no}: row requires either 'messages' or 'prompt'"
                )
            verifier = row.get("verifier")
            if not isinstance(verifier, dict) or not verifier.get("kind"):
                raise ValueError(
                    f"{path}:{line_no}: row requires a verifier object with 'kind'"
                )
            tools = row.get("tools") or []
            if not isinstance(tools, list):
                raise TypeError(f"{path}:{line_no}: tools must be a list")
            effort = row.get("effort")
            if effort is not None and effort not in EFFORT_LEVELS:
                raise ValueError(
                    f"{path}:{line_no}: effort must be one of {EFFORT_LEVELS}"
                )
            raw_candidates = row.get("teacher_responses") or ()
            if isinstance(raw_candidates, str):
                raw_candidates = (raw_candidates,)
            if not isinstance(raw_candidates, (list, tuple)) or not all(
                isinstance(c, str) for c in raw_candidates
            ):
                raise ValueError(
                    f"{path}:{line_no}: teacher_responses must be a list of strings"
                )
            items.append(
                RSDPromptItem(
                    identifier=identifier,
                    messages=list(messages),
                    verifier=dict(verifier),
                    tools=list(tools),
                    effort=effort,
                    teacher_responses=tuple(raw_candidates),
                )
            )
    if not items:
        raise ValueError(f"no prompts found in {path}")
    return items


def score_trace_under_student(
    student: LoadedRun,
    prompt: str,
    completion: str,
    *,
    prob_threshold: float = 0.02,
) -> TraceScore:
    """Compute exact ``P_student(y_t | prompt, y_{<t})`` over a candidate trace."""
    import torch
    from torch.nn import functional

    if student.engine is not None:
        raise ValueError("klab data distill-rsd requires a PyTorch student checkpoint")
    tokenizer = student.tokenizer
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    comp_ids = tokenizer.encode(completion, add_special_tokens=False).ids
    if not comp_ids:
        return TraceScore(0, 0.0, 0.0, 0, 1.0, float("inf"))
    if not prompt_ids:
        bos = tokenizer.token_to_id("<bos>")
        prompt_ids = [bos if bos is not None else 0]

    max_seq = int(student.config.model.max_seq_len)
    full_ids = prompt_ids + comp_ids
    if len(full_ids) > max_seq:
        # Keep the full completion if it fits, truncating only oldest prompt context.
        keep_prompt = max(1, max_seq - len(comp_ids))
        prompt_ids = prompt_ids[-keep_prompt:]
        comp_ids = comp_ids[: max_seq - len(prompt_ids)]
        full_ids = prompt_ids + comp_ids

    was_training = student.model.training
    student.model.eval()
    try:
        with torch.inference_mode():
            inp = torch.tensor([full_ids], dtype=torch.long, device=student.device)
            logits = student.model(inp)[0]  # [T, V]
            start = len(prompt_ids) - 1
            pred_logits = logits[start : start + len(comp_ids)].float()
            targets = torch.tensor(comp_ids, dtype=torch.long, device=student.device)
            log_probs = functional.log_softmax(pred_logits, dim=-1)
            tok_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            tok_probs = tok_log_probs.exp()
            probs_list = tok_probs.detach().cpu().tolist()
            nll = float((-tok_log_probs).mean().item())
    finally:
        student.model.train(was_training)

    count = len(probs_list)
    low_count = sum(1 for p in probs_list if p < prob_threshold)
    return TraceScore(
        token_count=count,
        mean_prob=sum(probs_list) / count,
        min_prob=min(probs_list),
        low_prob_tokens=low_count,
        low_prob_fraction=low_count / count,
        mean_nll=nll,
    )


def generate_interactive_rsd_trace(
    student: LoadedRun,
    teacher: LoadedRun,
    prompt: str,
    *,
    max_new_tokens: int = 256,
    prob_threshold: float = 0.02,
    temperature: float = 0.7,
    top_k: int = 50,
    seed: int = 0,
    tools: Sequence[dict[str, Any]] = (),
    effort: str | None = None,
) -> tuple[str, TraceScore, int]:
    """Step-level Reverse Speculative Decoding between local Teacher and Student.

    At every decode step:
    - Teacher proposes next token ``y_t ~ P_teacher(· | context)``.
    - Student evaluates ``p_s = P_student(y_t | context)``.
    - If ``p_s < prob_threshold``, ``y_t`` is rejected and resampled directly
      from ``P_student(· | context)`` so the reasoning stays in the Student's
      own token distribution ("in their own words").

    Returns ``(completion_text, student_trace_score, resampled_token_count)``.
    """
    import torch
    from torch.nn import functional

    from klab.tools.constrained import ToolCallLogitsProcessor

    if student.engine is not None or teacher.engine is not None:
        raise ValueError("interactive RSD requires PyTorch student and teacher runs")
    if student.identity["tokenizer_sha256"] != teacher.identity["tokenizer_sha256"]:
        raise ValueError(
            "interactive RSD requires matching student and teacher tokenizers; "
            "use score_reject mode with an external teacher endpoint for distinct tokenizers"
        )

    tokenizer = student.tokenizer
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not prompt_ids:
        bos = tokenizer.token_to_id("<bos>")
        prompt_ids = [bos if bos is not None else 0]
    max_seq = min(
        int(student.config.model.max_seq_len), int(teacher.config.model.max_seq_len)
    )
    if len(prompt_ids) >= max_seq:
        prompt_ids = prompt_ids[-(max_seq - 1) :]
    steps_budget = min(max_new_tokens, max(0, max_seq - len(prompt_ids)))
    if steps_budget == 0:
        return "", TraceScore(0, 0.0, 0.0, 0, 1.0, float("inf")), 0

    blocked_ids = {
        tid
        for name in ("<pad>", "<bos>", "<unk>")
        if (tid := tokenizer.token_to_id(name)) is not None
    }
    stop_ids = {
        tid
        for name in ("<eos>", IM_END)
        if (tid := tokenizer.token_to_id(name)) is not None
    }
    processor = ToolCallLogitsProcessor(tokenizer, tools, effort=effort)
    processor.reset(prompt_ids)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    def _sample(logits_1d: torch.Tensor) -> tuple[int, torch.Tensor]:
        scores = processor(logits_1d.float().clone())
        for bid in blocked_ids:
            if 0 <= bid < scores.numel():
                scores[bid] = -torch.inf
        probs = functional.softmax(scores, dim=-1)
        if temperature <= 0.0:
            return int(scores.argmax().item()), probs
        scaled = scores / temperature
        if top_k > 0:
            limit = min(top_k, scaled.numel())
            cutoff = torch.topk(scaled, limit).values[-1]
            scaled[scaled < cutoff] = -torch.inf
        sample_probs = functional.softmax(scaled, dim=-1).cpu()
        tok = int(torch.multinomial(sample_probs, 1, generator=gen).item())
        return tok, probs

    s_was_train = student.model.training
    t_was_train = teacher.model.training
    student.model.eval()
    teacher.model.eval()
    generated: list[int] = []
    probs_taken: list[float] = []
    log_probs_taken: list[float] = []
    resampled = 0

    try:
        with torch.inference_mode():
            s_in = torch.tensor([prompt_ids], dtype=torch.long, device=student.device)
            t_in = torch.tensor([prompt_ids], dtype=torch.long, device=teacher.device)
            cap = min(max_seq, len(prompt_ids) + steps_budget)
            s_logits, s_cache = student.model.forward_cached(s_in, cache_capacity=cap)
            t_logits, t_cache = teacher.model.forward_cached(t_in, cache_capacity=cap)
            s_last = s_logits[0, -1]
            t_last = t_logits[0, -1]

            for _ in range(steps_budget):
                teacher_tok, _ = _sample(t_last)
                # Evaluate P_student(y_t | context) under the same FSM constraints.
                s_scores = processor(s_last.float().clone())
                for bid in blocked_ids:
                    if 0 <= bid < s_scores.numel():
                        s_scores[bid] = -torch.inf
                s_log_probs = functional.log_softmax(s_scores, dim=-1)
                s_probs = s_log_probs.exp()
                p_teacher_under_student = float(s_probs[teacher_tok].item())

                if p_teacher_under_student < prob_threshold:
                    # High-surprisal teacher token: reject and resample from P_student!
                    chosen_tok, _ = _sample(s_last)
                    resampled += 1
                else:
                    chosen_tok = teacher_tok

                if chosen_tok in stop_ids:
                    break
                chosen_prob = float(s_probs[chosen_tok].item())
                chosen_lp = float(s_log_probs[chosen_tok].item())
                generated.append(chosen_tok)
                probs_taken.append(chosen_prob)
                log_probs_taken.append(chosen_lp)
                processor.observe(chosen_tok)

                if len(generated) == steps_budget:
                    break
                s_next = torch.tensor(
                    [[chosen_tok]], dtype=torch.long, device=student.device
                )
                t_next = torch.tensor(
                    [[chosen_tok]], dtype=torch.long, device=teacher.device
                )
                s_step, s_cache = student.model.forward_cached(s_next, cache=s_cache)
                t_step, t_cache = teacher.model.forward_cached(t_next, cache=t_cache)
                s_last = s_step[0, -1]
                t_last = t_step[0, -1]
    finally:
        student.model.train(s_was_train)
        teacher.model.train(t_was_train)

    text = tokenizer.decode(generated, skip_special_tokens=False)
    if not probs_taken:
        return text, TraceScore(0, 0.0, 0.0, 0, 1.0, float("inf")), resampled
    count = len(probs_taken)
    low = sum(1 for p in probs_taken if p < prob_threshold)
    score = TraceScore(
        token_count=count,
        mean_prob=sum(probs_taken) / count,
        min_prob=min(probs_taken),
        low_prob_tokens=low,
        low_prob_fraction=low / count,
        mean_nll=-sum(log_probs_taken) / count,
    )
    return text, score, resampled


def _query_teacher_endpoint(
    endpoint: str,
    model_name: str,
    item: RSDPromptItem,
    *,
    api_key: str | None = None,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    samples: int = 1,
    timeout: float = 60.0,
) -> list[str]:
    """Request candidate completions from an OpenAI-compatible teacher endpoint."""
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": item.messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "n": samples,
    }
    if item.tools:
        payload["tools"] = item.tools
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    results: list[str] = []
    for choice in data.get("choices", ()):
        msg = choice.get("message") or {}
        parts: list[str] = []
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            parts.append(f"<|think_start|>{reasoning.strip()}<|think_end|>")
        for idx, call in enumerate(msg.get("tool_calls") or ()):
            fn = (
                call.get("function") if isinstance(call.get("function"), dict) else call
            )
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except ValueError:
                    raw_args = {}
            call_json = json.dumps(
                {
                    "arguments": raw_args,
                    "id": str(call.get("id") or f"call_{idx}"),
                    "name": str(fn.get("name", "")),
                },
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            parts.append(f"<|tool_call_start|>{call_json}<|tool_call_end|>")
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(content.strip())
        if parts:
            results.append("".join(parts))
    return results


def _build_local_chat_v2_record(
    item: RSDPromptItem, completion: str, tokenizer: Any
) -> dict[str, Any]:
    """Convert an accepted RSD trajectory into a verified ``local_chat`` v2 record."""
    parsed = parse_assistant_output(completion)
    think_tokens = estimate_thinking_tokens(parsed.reasoning or "", tokenizer=tokenizer)
    effort_label = item.effort or classify_thinking_effort(think_tokens)
    assistant_msg: dict[str, Any] = {"role": "assistant", "effort": effort_label}
    if parsed.reasoning:
        assistant_msg["reasoning_content"] = parsed.reasoning
    if parsed.tool_calls:
        assistant_msg["tool_calls"] = [call.to_dict() for call in parsed.tool_calls]
        assistant_msg["content"] = parsed.content or None
    else:
        assistant_msg["content"] = parsed.content

    clean_messages: list[dict[str, Any]] = []
    for msg in item.messages:
        role = str(msg["role"])
        if role in {"user", "tool"}:
            cleaned = {
                **msg,
                "content": strip_invisible_unicode_tags(str(msg["content"])).strip(),
            }
            clean_messages.append(cleaned)
        else:
            clean_messages.append(dict(msg))
    clean_messages.append(assistant_msg)
    record: dict[str, Any] = {
        "format_version": 2,
        "loss_mode": "assistant_only",
        "messages": clean_messages,
    }
    if item.tools:
        record["tools"] = item.tools
    return record


def _split_for_id(identifier: str, validation_fraction: float) -> str:
    digest = hashlib.sha256(f"{_SPLIT_DOMAIN}:{identifier}".encode()).digest()
    pos = int.from_bytes(digest[:8], "big") / 2**64
    return "validation" if pos < validation_fraction else "train"


def distill_rsd(
    prompts_path: Path,
    student: LoadedRun,
    output_dir: Path,
    *,
    teacher: LoadedRun | None = None,
    teacher_endpoint: str | None = None,
    teacher_model: str = "teacher",
    teacher_api_key: str | None = None,
    mode: str = "auto",
    prob_threshold: float = 0.02,
    max_low_prob_fraction: float = 0.25,
    samples_per_prompt: int = 4,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int = 50,
    seed: int = 42,
    validation_fraction: float = 0.1,
) -> dict[str, Any]:
    """Run Reverse Speculative Decoding and publish a verified ``local_chat`` dataset."""
    if not 0.0 <= prob_threshold <= 1.0:
        raise ValueError("prob_threshold must be in [0, 1]")
    if not 0.0 <= max_low_prob_fraction <= 1.0:
        raise ValueError("max_low_prob_fraction must be in [0, 1]")
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1")
    if mode not in {"auto", "interactive", "score_reject"}:
        raise ValueError("mode must be one of 'auto', 'interactive', 'score_reject'")

    output = Path(output_dir).resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite RSD output directory: {output}")

    resolved_mode = (
        ("interactive" if teacher is not None else "score_reject")
        if mode == "auto"
        else mode
    )
    if resolved_mode == "interactive" and teacher is None:
        raise ValueError(
            "interactive RSD mode requires a local --teacher-run checkpoint"
        )

    items = load_rsd_prompts(prompts_path)
    accepted_records: list[tuple[str, dict[str, Any], TraceScore, int]] = []
    excluded_rows: list[dict[str, Any]] = []

    total_resampled_tokens = 0
    total_generated_tokens = 0
    high_surprisal_reject_count = 0
    total_prompts = len(items)
    status_path = phase_status_path_for_output(output)
    phase_started = time.monotonic()
    student_ident = getattr(student, "identity", None)
    student_run_id = (
        str(student_ident["run_id"])
        if isinstance(student_ident, dict) and student_ident.get("run_id") is not None
        else str(getattr(student, "run_id", output.name))
    )
    reporter = ProgressReporter(
        "distill_rsd",
        operation_id=output.name,
        run_id=student_run_id,
        completed_work=0,
        total_work=total_prompts,
        unit="prompts",
    )

    def _publish_rsd_status(state: str, completed_prompts: int) -> None:
        elapsed = max(time.monotonic() - phase_started, 1e-9)
        rate = completed_prompts / elapsed if completed_prompts > 0 else None
        rem = max(total_prompts - completed_prompts, 0)
        eta = (
            0.0 if state == "COMPLETE" else (rem / rate if rate and rate > 0 else None)
        )
        accepted_n = len(accepted_records)
        accept_rate = accepted_n / completed_prompts if completed_prompts > 0 else None
        advisories = evaluate_rsd_advisories(
            completed_prompts=completed_prompts,
            accepted_count=accepted_n,
            high_surprisal_reject_count=high_surprisal_reject_count,
        )
        write_phase_status(
            status_path,
            {
                "schema_version": 1,
                "phase": "distill_rsd",
                "run_id": output.name,
                "student_run_id": student_run_id,
                "mode": resolved_mode,
                "state": state,
                "observed_at_utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "elapsed_seconds": round(elapsed, 3),
                "completed_work": completed_prompts,
                "total_work": total_prompts,
                "unit": "prompts",
                "eta_seconds": round(eta, 2) if eta is not None else None,
                "telemetry_summary": {
                    "accepted_count": accepted_n,
                    "rejected_count": len(excluded_rows),
                    "accept_rate": round(accept_rate, 4)
                    if accept_rate is not None
                    else None,
                    "high_surprisal_reject_count": high_surprisal_reject_count,
                    "prompts_per_second": round(rate, 4) if rate is not None else None,
                },
                "advisories": advisories,
            },
        )

    _publish_rsd_status("RUNNING", 0)
    try:
        for item_idx, item in enumerate(items):
            prompt_text = _render_rsd_prompt(item)
            best_candidate: tuple[str, TraceScore, int] | None = None
            last_reason = "no_teacher_candidates"

            if resolved_mode == "interactive":
                assert teacher is not None
                for s_idx in range(samples_per_prompt):
                    completion, score, resampled = generate_interactive_rsd_trace(
                        student,
                        teacher,
                        prompt_text,
                        max_new_tokens=max_new_tokens,
                        prob_threshold=prob_threshold,
                        temperature=temperature,
                        top_k=top_k,
                        seed=seed + item_idx * 997 + s_idx,
                        tools=item.tools,
                        effort=item.effort,
                    )
                    total_resampled_tokens += resampled
                    total_generated_tokens += score.token_count
                    ver = verify_completion(completion, item.verifier, tools=item.tools)
                    if not ver.passed:
                        last_reason = f"verifier_failed:{ver.reason}"
                        continue
                    if score.low_prob_fraction > max_low_prob_fraction:
                        last_reason = "high_surprisal"
                        continue
                    if (
                        best_candidate is None
                        or score.mean_prob > best_candidate[1].mean_prob
                    ):
                        best_candidate = (completion, score, resampled)
            else:
                candidates = list(item.teacher_responses)
                if not candidates and teacher_endpoint:
                    candidates = _query_teacher_endpoint(
                        teacher_endpoint,
                        teacher_model,
                        item,
                        api_key=teacher_api_key,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        samples=samples_per_prompt,
                    )
                for completion in candidates:
                    ver = verify_completion(completion, item.verifier, tools=item.tools)
                    if not ver.passed:
                        last_reason = f"verifier_failed:{ver.reason}"
                        continue
                    score = score_trace_under_student(
                        student, prompt_text, completion, prob_threshold=prob_threshold
                    )
                    total_generated_tokens += score.token_count
                    if score.low_prob_fraction > max_low_prob_fraction:
                        last_reason = "high_surprisal"
                        continue
                    if (
                        best_candidate is None
                        or score.mean_prob > best_candidate[1].mean_prob
                    ):
                        best_candidate = (completion, score, 0)

            if best_candidate is None:
                if last_reason == "high_surprisal":
                    high_surprisal_reject_count += 1
                excluded_rows.append({"id": item.identifier, "reason": last_reason})
            else:
                comp_text, score, resampled = best_candidate
                record = _build_local_chat_v2_record(item, comp_text, student.tokenizer)
                accepted_records.append((item.identifier, record, score, resampled))

            done_prompts = item_idx + 1
            reporter.update(
                completed_work=done_prompts,
                total_work=total_prompts,
                raw_counters={
                    "completed_prompts": done_prompts,
                    "accepted_prompts": len(accepted_records),
                },
                emit=False,
            )
            _publish_rsd_status("RUNNING", done_prompts)
    except BaseException:
        _publish_rsd_status("FAILED", len(accepted_records) + len(excluded_rows))
        reporter.close(failed=True, state="FAILED")
        raise
    _publish_rsd_status("COMPLETE", total_prompts)
    reporter.close(state="COMPLETE")

    # Deterministic train/validation split ensuring train is non-empty when >=1 accepted.
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for identifier, record, _, _ in accepted_records:
        if _split_for_id(identifier, validation_fraction) == "validation":
            val_rows.append(record)
        else:
            train_rows.append(record)
    if not train_rows and val_rows:
        train_rows.append(val_rows.pop(0))
    elif len(train_rows) >= 2 and not val_rows and validation_fraction > 0:
        val_rows.append(train_rows.pop())

    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.with_name(f".{output.name}.work")
    work.mkdir(exist_ok=False)
    try:
        for fname, rows in (
            ("train.jsonl", train_rows),
            ("validation.jsonl", val_rows),
            ("excluded.jsonl", excluded_rows),
        ):
            with (work / fname).open("wb") as handle:
                for row in rows:
                    handle.write(canonical_json(row) + b"\n")
                handle.flush()
                os.fsync(handle.fileno())

        mean_student_prob = (
            sum(score.mean_prob for _, _, score, _ in accepted_records)
            / len(accepted_records)
            if accepted_records
            else 0.0
        )
        mean_low_prob_frac = (
            sum(score.low_prob_fraction for _, _, score, _ in accepted_records)
            / len(accepted_records)
            if accepted_records
            else 0.0
        )
        teacher_source: dict[str, Any]
        if teacher is not None:
            teacher_source = {"kind": "klab_run", "identity": teacher.identity}
        elif teacher_endpoint is not None:
            teacher_source = {
                "kind": "openai_endpoint",
                "endpoint": teacher_endpoint,
                "model": teacher_model,
            }
        else:
            teacher_source = {"kind": "embedded_candidates"}

        body: dict[str, Any] = {
            "format": FORMAT,
            "output_kind": "local_chat",
            "mode": resolved_mode,
            "prompts_sha256": sha256_file(prompts_path),
            "student_identity": student.identity,
            "teacher_source": teacher_source,
            "prob_threshold": prob_threshold,
            "max_low_prob_fraction": max_low_prob_fraction,
            "prompts_total": len(items),
            "accepted_count": len(accepted_records),
            "rejected_count": len(excluded_rows),
            "train_rows": len(train_rows),
            "validation_rows": len(val_rows),
            "mean_student_prob": mean_student_prob,
            "mean_low_prob_fraction": mean_low_prob_frac,
            "resampled_tokens": total_resampled_tokens,
            "total_scored_tokens": total_generated_tokens,
            "resampled_token_fraction": (
                total_resampled_tokens / total_generated_tokens
                if total_generated_tokens > 0
                else 0.0
            ),
            "outputs": {
                name: {
                    "path": f"{name}.jsonl",
                    "rows": len(rows),
                    "sha256": sha256_file(work / f"{name}.jsonl"),
                }
                for name, rows in (
                    ("train", train_rows),
                    ("validation", val_rows),
                    ("excluded", excluded_rows),
                )
            },
            "lab_source_sha256": source_identity()["sha256"],
        }
        receipt = {**body, "receipt_sha256": canonical_digest(body)}
        write_canonical_json(work / RECEIPT, receipt, exclusive=True)
        sync_directory(work)
        rename_noreplace(work, output)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    sync_directory(output.parent)
    return {**receipt, "output": str(output)}


class RSDConfig(BaseModel):
    """Strict YAML/JSON declaration for ``klab data distill-rsd --config``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str = Field(default="rsd-distill", min_length=1)
    prompts: Path
    student_run: str = Field(min_length=1)
    student_checkpoint: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    runs_dir: Path | None = Field(default=None, exclude_if=lambda value: value is None)
    teacher_run: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    teacher_checkpoint: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    teacher_endpoint: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    teacher_model: str = "teacher"
    teacher_api_key_env: str = "OPENAI_API_KEY"
    output: Path
    mode: Literal["auto", "interactive", "score_reject"] = "auto"
    threshold: float = Field(default=0.02, gt=0.0, le=1.0)
    max_low_prob_fraction: float = Field(default=0.25, ge=0.0, le=1.0)
    samples_per_prompt: int = Field(default=4, ge=1)
    max_new_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.7, ge=0.0)
    top_k: int = Field(default=50, ge=0)
    seed: int = Field(default=42, ge=0)
    validation_fraction: float = Field(default=0.1, ge=0.0, lt=1.0)
    backend: Literal["auto", "metal", "mps", "cuda", "rocm", "xpu", "cpu"] | None = (
        Field(default=None, exclude_if=lambda value: value is None)
    )


def load_rsd_config(path: str | Path) -> RSDConfig:
    """Read a strict RSD YAML/JSON declaration and resolve relative paths."""
    source = Path(path).resolve()
    cfg = RSDConfig.model_validate(read_document(source))
    base = source.parent
    updates: dict[str, Any] = {
        "prompts": cfg.prompts
        if cfg.prompts.is_absolute()
        else (base / cfg.prompts).resolve(),
        "output": cfg.output
        if cfg.output.is_absolute()
        else (base / cfg.output).resolve(),
    }
    if cfg.runs_dir is not None:
        updates["runs_dir"] = (
            cfg.runs_dir
            if cfg.runs_dir.is_absolute()
            else (base / cfg.runs_dir).resolve()
        )
    return cfg.model_copy(update=updates)


def register_distill_rsd(data_commands: Any, runs_dir_default: Any) -> None:
    """Register ``klab data distill-rsd`` on the ``klab data`` subparser."""
    parser = data_commands.add_parser(
        "distill-rsd",
        help="Generate student-aligned verified local_chat traces via Reverse Speculative Decoding (arXiv:2509.22230)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        metavar="FILE",
        help="Optional YAML/JSON RSD declaration (CLI flags override config fields)",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        metavar="FILE",
        help="JSONL prompt and verifier file (optional embedded teacher_responses)",
    )
    parser.add_argument(
        "--student-run",
        metavar="RUN_ID",
        help="Local klab student run ID used to score/resample tokens",
    )
    parser.add_argument(
        "--student-checkpoint",
        help="Student checkpoint pointer or generation path (default: latest)",
    )
    parser.add_argument(
        "--teacher-run",
        metavar="RUN_ID",
        help="Optional local klab teacher run ID for interactive step-level RSD",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        help="Teacher checkpoint pointer or generation path (default: latest)",
    )
    parser.add_argument(
        "--teacher-endpoint",
        help="Optional OpenAI-compatible /v1/chat/completions teacher URL",
    )
    parser.add_argument(
        "--teacher-model",
        default=None,
        help="Model identifier sent to --teacher-endpoint",
    )
    parser.add_argument(
        "--teacher-api-key-env",
        default=None,
        help="Environment variable holding bearer token for --teacher-endpoint",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        help="Run directory for local student/teacher checkpoints",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="DIR",
        help="New output directory for verified local_chat JSONL splits and receipt",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "interactive", "score_reject"),
        default=None,
        help="RSD mode: interactive (step-level resampling) or score_reject (surprisal filtering)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum P_student(y_t | context) before rejecting/resampling a teacher token (default: 0.02)",
    )
    parser.add_argument(
        "--max-low-prob-fraction",
        type=float,
        default=None,
        help="Maximum allowed fraction of tokens below --threshold (default: 0.25)",
    )
    parser.add_argument(
        "--samples-per-prompt",
        type=int,
        default=None,
        help="Candidate rollouts per prompt for rejection sampling (default: 4)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=None)
    parser.add_argument(
        "--backend", choices=("auto", "metal", "mps", "cuda", "rocm", "xpu", "cpu")
    )
    rt = parser.add_mutually_exclusive_group()
    rt.add_argument("--runtime-profile", type=Path)
    rt.add_argument("--runtime", metavar="ID")
    parser.add_argument("--json", action="store_true")
    parser.set_defaults(handler=_run_distill_rsd, _runs_dir_default=runs_dir_default)


def _run_distill_rsd(args: Any) -> None:
    from klab.evaluation.inference import load_run

    cfg = load_rsd_config(args.config) if args.config is not None else None
    prompts = args.prompts or (cfg.prompts if cfg else None)
    student_run = args.student_run or (cfg.student_run if cfg else None)
    output = args.output or (cfg.output if cfg else None)
    if prompts is None or student_run is None or output is None:
        raise SystemExit(
            "klab data distill-rsd requires --prompts, --student-run, and --output "
            "(or a --config YAML/JSON declaration supplying them)"
        )
    runs_dir = (
        Path(args.runs_dir)
        if args.runs_dir is not None
        else (
            cfg.runs_dir
            if cfg and cfg.runs_dir is not None
            else Path(args._runs_dir_default)
        )
    )
    student_checkpoint = (
        args.student_checkpoint
        if args.student_checkpoint is not None
        else (cfg.student_checkpoint if cfg else None)
    )
    teacher_run = (
        args.teacher_run
        if args.teacher_run is not None
        else (cfg.teacher_run if cfg else None)
    )
    teacher_checkpoint = (
        args.teacher_checkpoint
        if args.teacher_checkpoint is not None
        else (cfg.teacher_checkpoint if cfg else None)
    )
    teacher_endpoint = (
        args.teacher_endpoint
        if args.teacher_endpoint is not None
        else (cfg.teacher_endpoint if cfg else None)
    )
    teacher_model = (
        args.teacher_model
        if args.teacher_model is not None
        else (cfg.teacher_model if cfg else "teacher")
    )
    teacher_api_key_env = (
        args.teacher_api_key_env
        if args.teacher_api_key_env is not None
        else (cfg.teacher_api_key_env if cfg else "OPENAI_API_KEY")
    )
    mode = args.mode if args.mode is not None else (cfg.mode if cfg else "auto")
    threshold = (
        args.threshold
        if args.threshold is not None
        else (cfg.threshold if cfg else 0.02)
    )
    max_low_prob_fraction = (
        args.max_low_prob_fraction
        if args.max_low_prob_fraction is not None
        else (cfg.max_low_prob_fraction if cfg else 0.25)
    )
    samples_per_prompt = (
        args.samples_per_prompt
        if args.samples_per_prompt is not None
        else (cfg.samples_per_prompt if cfg else 4)
    )
    max_new_tokens = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else (cfg.max_new_tokens if cfg else 256)
    )
    temperature = (
        args.temperature
        if args.temperature is not None
        else (cfg.temperature if cfg else 0.7)
    )
    top_k = args.top_k if args.top_k is not None else (cfg.top_k if cfg else 50)
    seed = args.seed if args.seed is not None else (cfg.seed if cfg else 42)
    validation_fraction = (
        args.validation_fraction
        if args.validation_fraction is not None
        else (cfg.validation_fraction if cfg else 0.1)
    )
    backend = (
        args.backend if args.backend is not None else (cfg.backend if cfg else None)
    )

    student = load_run(
        student_run,
        runs_dir,
        student_checkpoint,
        backend,
        authorization=getattr(args, "runtime_authorization", None),
        hash_training_state=False,
        hash_run_data=False,
    )
    teacher = None
    if teacher_run is not None:
        teacher = load_run(
            teacher_run,
            runs_dir,
            teacher_checkpoint,
            backend,
            authorization=getattr(args, "runtime_authorization", None),
            hash_training_state=False,
            hash_run_data=False,
        )
    api_key = (
        os.environ.get(teacher_api_key_env)
        if teacher_endpoint and teacher_api_key_env
        else None
    )
    receipt = distill_rsd(
        prompts,
        student,
        output,
        teacher=teacher,
        teacher_endpoint=teacher_endpoint,
        teacher_model=teacher_model,
        teacher_api_key=api_key,
        mode=mode,
        prob_threshold=threshold,
        max_low_prob_fraction=max_low_prob_fraction,
        samples_per_prompt=samples_per_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        validation_fraction=validation_fraction,
    )
    if args.json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
    else:
        print(
            f"RSD complete ({receipt['mode']}): accepted {receipt['accepted_count']}/"
            f"{receipt['prompts_total']} prompts -> {receipt['output']} "
            f"(mean P_student={receipt['mean_student_prob']:.4f}, "
            f"resampled={receipt['resampled_token_fraction']:.2%})"
        )
