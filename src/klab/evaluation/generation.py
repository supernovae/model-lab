from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from tokenizers import Tokenizer

from klab.data.byte_hash import table_address, token_bytes
from klab.engines.mlx import MLXEngine, preserve_rng_state
from klab.evaluation.speculation import Drafter, DraftModelSpeculation, verify_sample


def _addresses_from_ids(
    tokenizer: Tokenizer, ids: Sequence[int], table_size: int, ngram_size: int
) -> list[int]:
    source = bytearray()
    addresses: list[int] = []
    for token_id in ids:
        source.extend(token_bytes(tokenizer, token_id))
        addresses.append(table_address(bytes(source[-ngram_size:]), table_size))
    return addresses


def _prompt_byte_addresses(
    tokenizer: Tokenizer, prompt: str, ids: list[int], table_size: int, ngram_size: int
) -> list[int]:
    """Build causal addresses from raw tokenizer bytes, including split Unicode tokens."""
    if not prompt:
        return [0]
    encoding = tokenizer.encode(prompt, add_special_tokens=False)
    if encoding.ids != ids:
        raise ValueError("prompt IDs must come from the supplied tokenizer")
    addresses = _addresses_from_ids(tokenizer, ids, table_size, ngram_size)
    if b"".join(token_bytes(tokenizer, token_id) for token_id in ids) != prompt.encode(
        "utf-8"
    ):
        raise ValueError("tokenizer byte encoding does not reproduce the prompt")
    return addresses


def _validate_generation_options(
    *,
    max_seq_len: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    seed: int,
    stop_sequences: Sequence[str],
) -> None:
    if (
        isinstance(max_seq_len, bool)
        or not isinstance(max_seq_len, int)
        or max_seq_len <= 0
    ):
        raise ValueError("max_seq_len must be a positive integer")
    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens < 0
    ):
        raise ValueError("max_new_tokens must be a non-negative integer")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("temperature must be finite and non-negative")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
        or (temperature == 0 and top_p != 1)
    ):
        raise ValueError("top_p must be in (0, 1] and requires sampling")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if isinstance(stop_sequences, str) or any(
        not isinstance(stop, str) or not stop for stop in stop_sequences
    ):
        raise ValueError("stop_sequences must contain only non-empty strings")


def _token_distribution(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    blocked_ids: set[int],
    logits_processor: Any = None,
) -> torch.Tensor:
    if logits_processor is None:
        scores = (
            logits.detach().float().clone()
            if logits.device.type == "cpu"
            else logits.detach().float().cpu()
        )
    else:
        scores = logits.float().clone()
    if not torch.isfinite(scores).all():
        raise ValueError("generation logits must be finite")
    if logits_processor is not None:
        scores = logits_processor(scores)
    for token_id in blocked_ids:
        if 0 <= token_id < scores.numel():
            scores[token_id] = -torch.inf
    if not torch.isfinite(scores).any():
        raise ValueError("generation has no permitted output tokens")
    if temperature == 0:
        return scores
    scores.div_(temperature)
    if top_k:
        limit = min(top_k, scores.numel())
        cutoff = torch.topk(scores, limit).values[-1]
        scores[scores < cutoff] = -torch.inf
    if top_p < 1:
        ordered, order = torch.sort(scores, descending=True, stable=True)
        masses = torch.softmax(ordered, dim=0)
        # Include the token that first reaches the threshold.
        prior = torch.cat((masses.new_zeros(1), masses.cumsum(dim=0)[:-1]))
        ordered[prior >= top_p] = -torch.inf
        scores[order] = ordered
    return torch.softmax(scores, dim=0).cpu()


def _next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float = 1.0,
    blocked_ids: set[int],
    generator: torch.Generator,
    logits_processor: Any = None,
) -> int:
    outcome = _token_distribution(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        blocked_ids=blocked_ids,
        logits_processor=logits_processor,
    )
    if temperature == 0:
        return int(outcome.argmax())
    return int(torch.multinomial(outcome, 1, generator=generator))


def _cache_capability(model: torch.nn.Module) -> tuple[bool, str | None]:
    """Duck-type the cache API so existing inference-only modules still work."""
    capability = getattr(model, "incremental_cache_capability", None)
    cached_forward = getattr(model, "forward_cached", None)
    if not callable(cached_forward):
        return False, "model does not expose incremental KV-cache decoding"
    if capability is None:
        return True, None
    return bool(capability.supported), capability.reason


def _mlx_next_token(
    engine: MLXEngine,
    logits: Any,
    *,
    temperature: float,
    top_k: int,
    blocked_ids: set[int],
    key: Any,
) -> tuple[int, Any]:
    """Select one native MLX token without materializing a logits vector on CPU."""
    mx = engine._mx
    assert mx is not None
    finite = mx.all(mx.isfinite(logits))
    mx.eval(finite)
    if not bool(finite):
        raise ValueError("generation logits must be finite")
    scores = logits.astype(mx.float32)
    for token_id in blocked_ids:
        if 0 <= token_id < scores.shape[0]:
            scores = mx.where(
                mx.arange(scores.shape[0]) == token_id, -float("inf"), scores
            )
    permitted = mx.any(mx.isfinite(scores))
    mx.eval(permitted)
    if not bool(permitted):
        raise ValueError("generation has no permitted output tokens")
    if temperature == 0:
        token = mx.argmax(scores)
        mx.eval(token)
        return int(token), key
    scores = scores / temperature
    if top_k:
        limit = min(top_k, scores.shape[0])
        cutoff = mx.min(mx.topk(scores, k=limit))
        scores = mx.where(scores < cutoff, -float("inf"), scores)
    next_key, sample_key = mx.random.split(key)
    token = mx.random.categorical(scores[None, :], key=sample_key)[0]
    mx.eval(token)
    return int(token), next_key


def generate(
    model: Any,
    tokenizer: Tokenizer,
    prompt: str,
    max_seq_len: int,
    max_new_tokens: int,
    device: torch.device | str,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    stop_sequences: Sequence[str] = (),
    stop_token_ids: Sequence[int] = (),
    strict_context: bool = False,
    use_cache: bool = True,
    engine: MLXEngine | None = None,
    speculation: Drafter | None = None,
    logits_processor: Any = None,
    skip_special_tokens: bool | None = None,
) -> str:
    """Continue ``prompt`` using locally seeded sampled decoding."""
    text, _ = generate_with_token_ids(
        model,
        tokenizer,
        prompt,
        max_seq_len,
        max_new_tokens,
        device,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
        stop_sequences=stop_sequences,
        stop_token_ids=stop_token_ids,
        strict_context=strict_context,
        use_cache=use_cache,
        engine=engine,
        speculation=speculation,
        logits_processor=logits_processor,
        skip_special_tokens=skip_special_tokens,
    )
    return text


def generate_with_token_ids(
    model: Any,
    tokenizer: Tokenizer,
    prompt: str,
    max_seq_len: int,
    max_new_tokens: int,
    device: torch.device | str,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    stop_sequences: Sequence[str] = (),
    stop_token_ids: Sequence[int] = (),
    strict_context: bool = False,
    use_cache: bool = True,
    engine: MLXEngine | None = None,
    speculation: Drafter | None = None,
    logits_processor: Any = None,
    skip_special_tokens: bool | None = None,
) -> tuple[str, list[int]]:
    """Continue ``prompt`` using locally seeded sampled decoding.

    ``speculation`` drafts several tokens per cached forward and keeps only those
    the model confirms, so greedy output is unchanged while model calls drop on
    repetitive text. Only paired draft models support non-greedy speculation,
    verifying filtered proposal probabilities by rejection sampling. Every
    speculative mode requires PyTorch KV caches without byte-addressed memory.

    ``stop_token_ids`` end the reply like EOS does; a chat template names them
    when its closing marker is a single token that decoding would hide.

    Returned IDs are sampled completion tokens (not prompt or EOS), before any
    text-only stop-sequence trimming. They preserve the exact decoding trajectory
    even if decoding cannot be reversed by encoding the displayed text.
    """
    _validate_generation_options(
        max_seq_len=max_seq_len,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
        stop_sequences=stop_sequences,
    )
    if engine is not None:
        if top_p != 1:
            raise ValueError("top_p is only supported on the PyTorch backend")
        if device != "metal" or model is not engine.model:
            raise ValueError(
                "native MLX generation requires its model and device='metal'"
            )
        if logits_processor is not None:
            raise ValueError(
                "logits_processor is only supported on the PyTorch backend"
            )
    elif not isinstance(device, torch.device):
        raise TypeError("PyTorch generation requires a torch.device")
    if logits_processor is not None and speculation is not None:
        raise ValueError(
            "logits_processor cannot be combined with speculative decoding"
        )
    decode_skip_special = (
        (logits_processor is None)
        if skip_special_tokens is None
        else skip_special_tokens
    )
    mx = engine._mx if engine is not None else None
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    byte_memory = engine is None and getattr(model.config, "memory", "none") == "byte"
    if not ids:
        bos = tokenizer.token_to_id("<bos>")
        if bos is None:
            raise ValueError("tokenizer has no <bos> token")
        ids = [bos]
    if strict_context and len(ids) + max_new_tokens > max_seq_len:
        raise ValueError("prompt and requested completion exceed max_seq_len")
    if max_new_tokens == 0:
        return prompt, []

    source_bytes = bytearray(prompt.encode("utf-8")) if byte_memory else None
    addresses = (
        _prompt_byte_addresses(
            tokenizer,
            prompt,
            ids,
            model.config.memory_table_size,
            model.config.memory_ngram_size,
        )
        if byte_memory and prompt
        else [0]
        if byte_memory
        else None
    )
    blocked_ids = {
        token_id
        for name in ("<pad>", "<bos>", "<unk>")
        if (token_id := tokenizer.token_to_id(name)) is not None
    }
    eos = tokenizer.token_to_id("<eos>")
    generated: list[int] = []
    generator = None
    if engine is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
    cache_enabled = engine is None and use_cache and _cache_capability(model)[0]
    cache: Any = None
    sampled_speculation = temperature > 0 and speculation is not None
    if speculation is not None:
        if not cache_enabled or byte_memory:
            raise ValueError(
                "speculation requires PyTorch KV-cache decoding without byte-addressed memory"
            )
        if sampled_speculation:
            if not isinstance(speculation, DraftModelSpeculation):
                raise ValueError("sampling speculation requires a paired draft model")
            draft_tokenizer = speculation.tokenizer
            if draft_tokenizer is None or (
                draft_tokenizer is not tokenizer
                and draft_tokenizer.to_str() != tokenizer.to_str()
            ):
                raise ValueError(
                    "sampling speculation requires the same target and draft tokenizer"
                )
            if getattr(speculation.model.config, "memory", "none") == "byte":
                raise ValueError(
                    "sampling speculation does not support byte-addressed drafts"
                )
            for paired in (model, speculation.model):
                if (
                    getattr(paired.config, "vocab_size", tokenizer.get_vocab_size())
                    != tokenizer.get_vocab_size()
                ):
                    raise ValueError(
                        "sampling speculation requires matching tokenizer and model vocabularies"
                    )
        speculation.begin()

    def distribution(logits: torch.Tensor) -> torch.Tensor:
        return _token_distribution(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            blocked_ids=blocked_ids,
        )

    stop_ids = frozenset(stop_token_ids) | ({eos} if eos is not None else set())
    # Drafted tokens already in the cache, each with the logits (and optional
    # trunk hidden state + position for MTP self-speculation) that follow it.
    lookahead: list[tuple[int, torch.Tensor, int, torch.Tensor | None]] = []
    proposal_probs: list[torch.Tensor] = []
    # Cache length and rolling memory state before the latest speculative feed,
    # and how many of that feed's tokens the model has confirmed since.
    feed_start: tuple[int, Any, dict[str, Any]] | None = None
    confirmed = 0
    observe_hidden = (
        getattr(speculation, "observe_trunk_hidden", None)
        if speculation is not None
        else None
    )

    def speculative_logits(token: int) -> torch.Tensor:
        """Feed ``token`` plus a fresh draft; rewind any rejected draft first."""
        nonlocal cache, lookahead, feed_start, confirmed, proposal_probs
        assert speculation is not None
        resend = 1
        if lookahead:
            assert feed_start is not None
            length, history, histories = feed_start
            if history is None and not histories:
                cache.rewind(
                    length + confirmed, memory_history=None, memory_histories={}
                )
            else:
                # Rolling memory state exists only at feed boundaries: return to
                # the last one and resend the confirmed tokens with this one.
                cache.rewind(length, memory_history=history, memory_histories=histories)
                resend += confirmed
            lookahead = []
        proposal_probs = []
        remaining = max_new_tokens - len(generated)
        if cache.length + resend > cache.capacity:
            feed_start = None
            return rebuild_cache(remaining)
        limit = min(remaining - 1, cache.capacity - cache.length - resend)
        if sampled_speculation:
            assert isinstance(speculation, DraftModelSpeculation)
            assert generator is not None
            proposals = speculation.sample_draft(
                ids, limit, distribution, generator, stop_ids
            )
            draft = [token for token, _ in proposals]
            proposal_probs = [probabilities for _, probabilities in proposals]
        else:
            draft = list(speculation.draft(ids, limit))[: max(limit, 0)]
        if any(not 0 <= drafted < tokenizer.get_vocab_size() for drafted in draft):
            raise ValueError("a drafter proposed a token outside the vocabulary")
        feed_start = (cache.length, cache.memory_history, dict(cache.memory_histories))
        start_pos = cache.length
        confirmed = resend
        step_logits, cache = model.forward_cached(  # type: ignore[attr-defined]
            torch.tensor([ids[-resend:] + draft], device=device), cache=cache
        )
        step_hidden = (
            getattr(model, "_last_cached_hidden", None)
            if callable(observe_hidden)
            else None
        )
        if callable(observe_hidden) and step_hidden is not None:
            observe_hidden(start_pos, step_hidden[:, :resend])
        speculation.model_calls += 1
        speculation.drafted_tokens += len(draft)
        lookahead = [
            (
                drafted,
                step_logits[0, resend + offset],
                start_pos + resend + offset,
                (
                    step_hidden[:, resend + offset : resend + offset + 1]
                    if step_hidden is not None
                    else None
                ),
            )
            for offset, drafted in enumerate(draft)
        ]
        return step_logits[0, resend - 1]

    def full_prefix_logits() -> Any:
        active_ids = ids[-max_seq_len:]
        if engine is not None:
            assert mx is not None
            return engine.logits(mx.array([active_ids], dtype=mx.int32))[0, -1]
        input_ids = torch.tensor([active_ids], device=device)
        byte_addresses = (
            torch.tensor([addresses[-max_seq_len:]], device=device)
            if addresses is not None
            else None
        )
        options: dict[str, Any] = {"byte_addresses": byte_addresses}
        return model(input_ids, **options)[0, -1]

    def rebuild_cache(remaining_tokens: int) -> torch.Tensor:
        nonlocal cache
        active_ids = ids[-max_seq_len:]
        input_ids = torch.tensor([active_ids], device=device)
        byte_addresses = (
            torch.tensor([addresses[-max_seq_len:]], device=device)
            if addresses is not None
            else None
        )
        options: dict[str, Any] = {
            "cache_capacity": min(max_seq_len, len(active_ids) + remaining_tokens),
            "byte_addresses": byte_addresses,
        }
        logits, cache = model.forward_cached(  # type: ignore[attr-defined]
            input_ids, **options
        )
        if callable(observe_hidden):
            rebuilt_hidden = getattr(model, "_last_cached_hidden", None)
            if rebuilt_hidden is not None:
                observe_hidden(0, rebuilt_hidden)
        return logits[0, -1]

    was_training = model.training
    model.eval()
    if logits_processor is not None:
        logits_processor.reset(ids)
    try:
        with preserve_rng_state() if engine is not None else torch.inference_mode():
            key = mx.random.key(seed) if mx is not None else None
            logits = (
                rebuild_cache(max_new_tokens) if cache_enabled else full_prefix_logits()
            )
            for _ in range(max_new_tokens):
                accepted = False
                if engine is not None:
                    token, key = _mlx_next_token(
                        engine,
                        logits,
                        temperature=temperature,
                        top_k=top_k,
                        blocked_ids=blocked_ids,
                        key=key,
                    )
                elif sampled_speculation and lookahead:
                    assert generator is not None and speculation is not None
                    token, accepted = verify_sample(
                        distribution(logits),
                        proposal_probs[0],
                        lookahead[0][0],
                        generator,
                    )
                    speculation.accepted_tokens += int(accepted)
                else:
                    assert generator is not None
                    token = _next_token(
                        logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        blocked_ids=blocked_ids,
                        generator=generator,
                        logits_processor=logits_processor,
                    )
                if token == eos or token in stop_token_ids:
                    break
                generated.append(token)
                ids.append(token)
                if logits_processor is not None:
                    logits_processor.observe(token)
                if addresses is not None:
                    assert source_bytes is not None
                    source_bytes.extend(token_bytes(tokenizer, token))
                    addresses.append(
                        table_address(
                            bytes(source_bytes[-model.config.memory_ngram_size :]),
                            model.config.memory_table_size,
                        )
                    )
                if stop_sequences:
                    decoded = tokenizer.decode(
                        generated, skip_special_tokens=decode_skip_special
                    )
                    if any(stop in decoded for stop in stop_sequences):
                        break
                if len(generated) == max_new_tokens:
                    break
                if speculation is not None:
                    if lookahead and (
                        accepted if sampled_speculation else lookahead[0][0] == token
                    ):
                        _, logits, pos, hidden_slice = lookahead.pop(0)
                        if callable(observe_hidden) and hidden_slice is not None:
                            observe_hidden(pos, hidden_slice)
                        confirmed += 1
                        if sampled_speculation:
                            proposal_probs.pop(0)
                        else:
                            speculation.accepted_tokens += 1
                    else:
                        logits = speculative_logits(token)
                elif not cache_enabled:
                    logits = full_prefix_logits()
                elif cache.length >= cache.capacity:
                    logits = rebuild_cache(max_new_tokens - len(generated))
                else:
                    next_ids = torch.tensor([[token]], device=device)
                    next_addresses = (
                        torch.tensor([[addresses[-1]]], device=device)
                        if addresses is not None
                        else None
                    )
                    options: dict[str, Any] = {
                        "cache": cache,
                        "byte_addresses": next_addresses,
                    }
                    next_logits, cache = model.forward_cached(  # type: ignore[attr-defined]
                        next_ids, **options
                    )
                    logits = next_logits[0, -1]
    finally:
        model.train(was_training)

    completion = tokenizer.decode(generated, skip_special_tokens=decode_skip_special)
    for stop in stop_sequences:
        completion = completion.split(stop, 1)[0]
    return prompt + completion, generated


def generate_candidates_with_token_ids(
    model: Any,
    tokenizer: Tokenizer,
    prompt: str,
    max_seq_len: int,
    max_new_tokens: int,
    device: torch.device | str,
    *,
    specs: Sequence[tuple[float, float, int]],
    top_k: int = 0,
    stop_sequences: Sequence[str] = (),
    stop_token_ids: Sequence[int] = (),
    use_cache: bool = True,
    engine: MLXEngine | None = None,
    skip_special_tokens: bool | None = None,
) -> list[tuple[str, list[int]]]:
    """Generate ``K`` candidate continuations sharing one prompt prefill and batched decode.

    Each entry in ``specs`` is ``(temperature, top_p, seed)``. When incremental
    KV-cache decoding is supported and the prompt plus ``max_new_tokens`` fits
    within ``max_seq_len`` (without byte-addressed memory), the prompt is
    prefilled once at ``B = 1``, expanded to ``B = K``, and decoded in lockstep
    with independent per-candidate CPU RNG generators. Otherwise falls back to
    calling :func:`generate_with_token_ids` per candidate.
    """
    if not specs:
        return []
    for temp, tp, cand_seed in specs:
        _validate_generation_options(
            max_seq_len=max_seq_len,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_k=top_k,
            top_p=tp,
            seed=cand_seed,
            stop_sequences=stop_sequences,
        )
    k = len(specs)
    byte_memory = engine is None and getattr(model.config, "memory", "none") == "byte"
    cache_enabled = (
        engine is None
        and use_cache
        and not byte_memory
        and _cache_capability(model)[0]
        and isinstance(device, torch.device)
    )
    if k == 1 or max_new_tokens == 0 or not cache_enabled:
        return [
            generate_with_token_ids(
                model,
                tokenizer,
                prompt,
                max_seq_len,
                max_new_tokens,
                device,
                temperature=temp,
                top_k=top_k,
                top_p=tp,
                seed=cand_seed,
                stop_sequences=stop_sequences,
                stop_token_ids=stop_token_ids,
                use_cache=use_cache,
                engine=engine,
                skip_special_tokens=skip_special_tokens,
            )
            for temp, tp, cand_seed in specs
        ]

    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        bos = tokenizer.token_to_id("<bos>")
        if bos is None:
            raise ValueError("tokenizer has no <bos> token")
        ids = [bos]
    if len(ids) + max_new_tokens > max_seq_len:
        return [
            generate_with_token_ids(
                model,
                tokenizer,
                prompt,
                max_seq_len,
                max_new_tokens,
                device,
                temperature=temp,
                top_k=top_k,
                top_p=tp,
                seed=cand_seed,
                stop_sequences=stop_sequences,
                stop_token_ids=stop_token_ids,
                use_cache=use_cache,
                engine=engine,
                skip_special_tokens=skip_special_tokens,
            )
            for temp, tp, cand_seed in specs
        ]

    decode_skip_special = True if skip_special_tokens is None else skip_special_tokens
    blocked_ids = {
        token_id
        for name in ("<pad>", "<bos>", "<unk>")
        if (token_id := tokenizer.token_to_id(name)) is not None
    }
    eos = tokenizer.token_to_id("<eos>")
    stop_ids = frozenset(stop_token_ids) | ({eos} if eos is not None else set())
    generators = [
        torch.Generator(device="cpu").manual_seed(cand_seed)
        for _, _, cand_seed in specs
    ]
    generated: list[list[int]] = [[] for _ in range(k)]
    finished = [False] * k
    filler_token = eos if eos is not None else ids[-1]
    last_tokens = [filler_token] * k

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            capacity = min(max_seq_len, len(ids) + max_new_tokens)
            prefill_logits, cache_one = model.forward_cached(
                torch.tensor([ids], device=device), cache_capacity=capacity
            )
            first_logits = prefill_logits[0, -1].detach().float().cpu()
            for i, (temp, tp, _) in enumerate(specs):
                tok = _next_token(
                    first_logits,
                    temperature=temp,
                    top_k=top_k,
                    top_p=tp,
                    blocked_ids=blocked_ids,
                    generator=generators[i],
                )
                if tok in stop_ids:
                    finished[i] = True
                else:
                    generated[i].append(tok)
                    last_tokens[i] = tok
                    if stop_sequences:
                        decoded = tokenizer.decode(
                            generated[i], skip_special_tokens=decode_skip_special
                        )
                        if any(stop in decoded for stop in stop_sequences):
                            finished[i] = True

            if not all(finished) and max_new_tokens > 1:
                cache = cache_one.expand_batch(k)
                del cache_one
                for _ in range(1, max_new_tokens):
                    next_ids = torch.tensor(
                        [[tok] for tok in last_tokens], device=device
                    )
                    step_logits, cache = model.forward_cached(next_ids, cache=cache)
                    logits_cpu = step_logits[:, -1].detach().float().cpu()
                    for i, (temp, tp, _) in enumerate(specs):
                        if finished[i]:
                            continue
                        tok = _next_token(
                            logits_cpu[i],
                            temperature=temp,
                            top_k=top_k,
                            top_p=tp,
                            blocked_ids=blocked_ids,
                            generator=generators[i],
                        )
                        if tok in stop_ids:
                            finished[i] = True
                        else:
                            generated[i].append(tok)
                            last_tokens[i] = tok
                            if stop_sequences:
                                decoded = tokenizer.decode(
                                    generated[i],
                                    skip_special_tokens=decode_skip_special,
                                )
                                if any(stop in decoded for stop in stop_sequences):
                                    finished[i] = True
                    if all(finished):
                        break
    finally:
        model.train(was_training)

    results: list[tuple[str, list[int]]] = []
    for cand_gen in generated:
        completion = tokenizer.decode(cand_gen, skip_special_tokens=decode_skip_special)
        for stop in stop_sequences:
            completion = completion.split(stop, 1)[0]
        results.append((prompt + completion, cand_gen))
    return results
