"""Draft-and-verify greedy decoding: drafters propose, the model decides.

A drafter guesses the next few tokens cheaply. The model then scores the whole
guess in one cached forward and keeps the longest prefix it would have produced
itself, so the completion is the model's own greedy completion and only the
number of model calls changes. ``PromptLookupSpeculation`` drafts from n-gram
repeats inside the running context and needs no second model or table;
``DraftModelSpeculation`` drafts with a smaller model that shares the tokenizer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import torch
from tokenizers import Tokenizer


class Drafter(Protocol):
    """What greedy generation needs from a drafter."""

    model_calls: int
    drafted_tokens: int
    accepted_tokens: int

    def begin(self) -> None: ...

    def draft(self, ids: Sequence[int], limit: int) -> list[int]: ...


@dataclass
class PromptLookupSpeculation:
    """Draft the tokens that followed the latest earlier copy of the last n-gram.

    Counters accumulate over every generation that uses this object:
    ``model_calls`` cached forwards that verified a draft (prompt encoding and
    full-window re-encoding are not counted), ``drafted_tokens`` proposed and
    ``accepted_tokens`` confirmed by the model.
    """

    ngram: int = 3
    max_draft_tokens: int = 8
    model_calls: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    _following: dict[tuple[int, ...], int] = field(default_factory=dict, repr=False)
    _indexed: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        for name in ("ngram", "max_draft_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    def begin(self) -> None:
        """Forget the previous request's context; counters are kept."""
        self._following.clear()
        self._indexed = 0

    def draft(self, ids: Sequence[int], limit: int) -> list[int]:
        """Return at most ``limit`` proposed continuation tokens for ``ids``."""
        # Index every n-gram that already has a successor, latest copy winning.
        for end in range(max(self._indexed, self.ngram), len(ids)):
            self._following[tuple(ids[end - self.ngram : end])] = end
        self._indexed = max(self._indexed, len(ids))
        limit = min(limit, self.max_draft_tokens)
        if limit <= 0 or len(ids) < self.ngram:
            return []
        start = self._following.get(tuple(ids[-self.ngram :]))
        return [] if start is None else list(ids[start : start + limit])

    @property
    def acceptance_rate(self) -> float:
        return (
            self.accepted_tokens / self.drafted_tokens if self.drafted_tokens else 0.0
        )


class DraftModelSpeculation:
    """Draft with a smaller model's greedy or filtered sampled continuation.

    The draft model must share the target's tokenizer. It keeps its own KV
    cache across calls within one request: each call rewinds to where the
    previous call's context ended and feeds only the tokens added since, so
    a draft costs one forward per proposed token plus one for the new context.
    ``draft_model_calls`` counts those forwards; the other counters mean what
    they mean for prompt lookup.
    """

    def __init__(
        self,
        model: Any,
        device: torch.device,
        *,
        max_draft_tokens: int = 4,
        blocked_ids: Sequence[int] = (),
        tokenizer: Tokenizer | None = None,
    ) -> None:
        if (
            isinstance(max_draft_tokens, bool)
            or not isinstance(max_draft_tokens, int)
            or max_draft_tokens <= 0
        ):
            raise ValueError("max_draft_tokens must be a positive integer")
        if not callable(getattr(model, "forward_cached", None)):
            raise TypeError("draft model does not expose incremental KV-cache decoding")
        capability = getattr(model, "incremental_cache_capability", None)
        if capability is not None and not capability.supported:
            raise ValueError(
                f"draft model cannot decode incrementally: {capability.reason}"
            )
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_draft_tokens = max_draft_tokens
        self.capacity = int(model.config.max_seq_len)
        self.blocked_ids = tuple(blocked_ids)
        self.model_calls = 0
        self.drafted_tokens = 0
        self.accepted_tokens = 0
        self.draft_model_calls = 0
        self._cache: Any = None
        self._boundary: tuple[int, Any, dict[str, Any]] | None = None

    def begin(self) -> None:
        """Drop the previous request's cache; counters are kept."""
        self.model.eval()
        self._cache = None
        self._boundary = None

    def _forward(self, ids: Sequence[int], **options: Any) -> torch.Tensor:
        logits, self._cache = self.model.forward_cached(
            torch.tensor([list(ids)], device=self.device), **options
        )
        self.draft_model_calls += 1
        return logits[0, -1]

    def _greedy(self, logits: torch.Tensor) -> int:
        scores = logits.float().clone()
        for token_id in self.blocked_ids:
            if 0 <= token_id < scores.numel():
                scores[token_id] = -torch.inf
        return int(scores.argmax())

    def draft(self, ids: Sequence[int], limit: int) -> list[int]:
        """Return at most ``limit`` greedy continuation tokens."""
        return [
            token
            for token, _ in self._draft(
                ids, limit, lambda scores: (self._greedy(scores), None)
            )
        ]

    def sample_draft(
        self,
        ids: Sequence[int],
        limit: int,
        distribution: Callable[[torch.Tensor], torch.Tensor],
        generator: torch.Generator,
        stop_ids: frozenset[int],
    ) -> list[tuple[int, torch.Tensor]]:
        """Propose from q and retain the actual conditional q for verification."""

        def draw(logits):
            probabilities = distribution(logits)
            token = int(torch.multinomial(probabilities, 1, generator=generator))
            return token, probabilities

        return [
            (token, probabilities)
            for token, probabilities in self._draft(ids, limit, draw, stop_ids)
        ]

    def _draft(
        self,
        ids: Sequence[int],
        limit: int,
        choose: Callable[[torch.Tensor], tuple[int, Any]],
        stop_ids: frozenset[int] = frozenset(),
    ) -> list[tuple[int, Any]]:
        limit = min(limit, self.max_draft_tokens, self.capacity - len(ids))
        if limit <= 0:
            return []
        with torch.inference_mode():
            if self._boundary is None or len(ids) <= self._boundary[0]:
                logits = self._forward(ids, cache_capacity=self.capacity)
            else:
                length, history, histories = self._boundary
                self._cache.rewind(
                    length, memory_history=history, memory_histories=histories
                )
                logits = self._forward(ids[length:], cache=self._cache)
            cache = self._cache
            self._boundary = (
                len(ids),
                cache.memory_history,
                dict(cache.memory_histories),
            )
            proposed = []
            while True:
                token, probabilities = choose(logits)
                proposed.append((token, probabilities))
                if len(proposed) == limit or token in stop_ids:
                    return proposed
                logits = self._forward([token], cache=self._cache)


def sampled_acceptance(target: torch.Tensor, draft: torch.Tensor, token: int) -> float:
    """Conditional acceptance probability for a proposal drawn from q."""
    if target.shape != draft.shape or token < 0 or token >= len(draft):
        raise ValueError("incompatible target/draft probability vocabularies")
    q = float(draft[token])
    if not q > 0:
        raise ValueError("draft token must have positive proposal probability")
    return min(1.0, float(target[token]) / q)


def sampled_residual(target: torch.Tensor, draft: torch.Tensor) -> torch.Tensor:
    """Conditional replacement distribution after rejecting the proposal."""
    leftover = (target - draft).clamp_min(0)
    mass = leftover.sum()
    if not mass > 0:
        raise ValueError("rejected proposal leaves no target residual mass")
    return leftover / mass


def verify_sample(
    target: torch.Tensor,
    draft: torch.Tensor,
    token: int,
    generator: torch.Generator,
) -> tuple[int, bool]:
    accept = sampled_acceptance(target, draft, token)
    if (
        accept == 1.0
        or torch.rand((), dtype=torch.float64, generator=generator) < accept
    ):
        return token, True
    probabilities = sampled_residual(target, draft)
    return int(torch.multinomial(probabilities, 1, generator=generator)), False


def load_draft_model(
    target: Any,
    run_id: str,
    runs_dir: Any,
    checkpoint: str | None,
    backend: str | None,
    *,
    authorization: Any = None,
    max_draft_tokens: int = 4,
) -> tuple[DraftModelSpeculation, dict[str, Any]]:
    """Load a smaller run as a drafter for the loaded ``target``; return it and its identity.

    The draft must share the target's tokenizer and run on the PyTorch engine.
    """
    from pathlib import Path

    from klab.evaluation.inference import load_run

    drafting = load_run(
        run_id,
        Path(runs_dir),
        checkpoint,
        backend,
        authorization=authorization,
    )
    if drafting.identity["tokenizer_sha256"] != target.identity["tokenizer_sha256"]:
        raise ValueError("the draft run must use the target run's tokenizer")
    if drafting.config.model.vocab_size != target.config.model.vocab_size:
        raise ValueError(
            "the draft run must use the target run's model vocabulary size"
        )
    if drafting.engine is not None:
        raise ValueError("a draft model needs the PyTorch engine")
    return (
        DraftModelSpeculation(
            drafting.model,
            drafting.device,
            max_draft_tokens=max_draft_tokens,
            tokenizer=drafting.tokenizer,
            blocked_ids=[
                token_id
                for name in ("<pad>", "<bos>", "<unk>")
                if (token_id := target.tokenizer.token_to_id(name)) is not None
            ],
        ),
        drafting.identity,
    )


class MTPSpeculation:
    """Self-speculative drafter using the target model's built-in MTP head.

    When a model was trained with ``model.mtp_heads: 1``, its single lightweight
    decoder block predicts ``x_{t+2}`` directly from the trunk's last hidden
    state ``h_t`` and the sampled token ``x_{t+1}``, reusing the shared output
    head with zero separate draft model.
    """

    def __init__(
        self,
        model: Any,
        device: torch.device,
        *,
        blocked_ids: Sequence[int] = (),
    ) -> None:
        if getattr(model, "mtp", None) is None:
            raise ValueError(
                "MTPSpeculation requires a model trained with model.mtp_heads >= 1"
            )
        if not callable(getattr(model, "predict_mtp_cached", None)):
            raise TypeError("model does not expose predict_mtp_cached for MTP drafting")
        if model.mtp.cache_backend is None:
            raise ValueError(
                "MTP head attention does not support incremental KV caching"
            )
        self.model = model
        self.device = device
        self.max_draft_tokens = int(getattr(model.config, "mtp_heads", 1))
        self.capacity = int(model.config.max_seq_len)
        self.blocked_ids = tuple(blocked_ids)
        self.model_calls = 0
        self.drafted_tokens = 0
        self.accepted_tokens = 0
        self.mtp_calls = 0
        self._mtp_cache: Any = None
        self._trunk_hidden: list[torch.Tensor] = []
        self._synced: int = 0

    def begin(self) -> None:
        """Reset request-local MTP KV cache and observed trunk states."""
        self.model.eval()
        self._mtp_cache = None
        self._trunk_hidden.clear()
        self._synced = 0

    def observe_trunk_hidden(self, start_pos: int, hidden: torch.Tensor) -> None:
        """Record confirmed trunk hidden states starting at sequence index ``start_pos``."""
        if start_pos < len(self._trunk_hidden):
            del self._trunk_hidden[start_pos:]
        if start_pos < self._synced:
            # Context rolled over and rebuilt from position 0.
            self._mtp_cache = None
            self._synced = 0
        if start_pos != len(self._trunk_hidden):
            return
        detached = hidden.detach()
        for idx in range(detached.shape[1]):
            self._trunk_hidden.append(detached[:, idx : idx + 1, :])

    def _greedy(self, logits: torch.Tensor) -> int:
        scores = logits.float().clone()
        for token_id in self.blocked_ids:
            if 0 <= token_id < scores.numel():
                scores[token_id] = -torch.inf
        return int(scores.argmax())

    def draft(self, ids: Sequence[int], limit: int) -> list[int]:
        """Predict the next token ``x_{t+2}`` from ``(h_t, embed(x_{t+1}))``."""
        limit = min(limit, self.max_draft_tokens, self.capacity - len(ids))
        target_pairs = len(ids) - 1
        if (
            limit <= 0
            or target_pairs <= self._synced
            or target_pairs > len(self._trunk_hidden)
            or target_pairs > self.capacity
        ):
            return []
        with torch.inference_mode():
            h_chunk = torch.cat(self._trunk_hidden[self._synced : target_pairs], dim=1)
            next_ids = torch.tensor(
                [list(ids[self._synced + 1 : target_pairs + 1])],
                device=self.device,
            )
            if self._mtp_cache is None:
                self._mtp_cache = self.model.mtp.create_cache(
                    1,
                    self.capacity,
                    device=self.device,
                    dtype=h_chunk.dtype,
                )
            mtp_logits, self._mtp_cache = self.model.predict_mtp_cached(
                h_chunk, next_ids, self._mtp_cache
            )
            self._synced = target_pairs
            self.mtp_calls += 1
            return [self._greedy(mtp_logits[0, -1])]

    @property
    def acceptance_rate(self) -> float:
        return (
            self.accepted_tokens / self.drafted_tokens if self.drafted_tokens else 0.0
        )
