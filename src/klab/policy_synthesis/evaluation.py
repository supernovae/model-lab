"""Evaluate a verified Lab checkpoint on fresh simulator layouts."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from klab.canonical import canonical_digest
from klab.chat_template import BUILTIN
from klab.documents import read_document
from klab.policy_synthesis.study import (
    POLICY_EFFORT,
    Chat,
    Suite,
    layout_digests,
    simulator_digest,
    summarize,
    synthesize,
    verify_collection,
)
from klab.training.manifest import source_identity

if TYPE_CHECKING:
    from klab.evaluation.inference import InferenceRun


class PolicyEvaluation(Suite):
    collection: Path
    phase: Literal["development", "final"] = "development"
    development_suite: Path | None = None


def load_evaluation(path: Path) -> tuple[PolicyEvaluation, dict]:
    config = PolicyEvaluation.model_validate(read_document(path))
    receipt = verify_collection(path.parent / config.collection)
    if not receipt["training_inputs_ready"]:
        raise ValueError(
            "policy evaluation needs a collection with matched training and validation traces"
        )
    if receipt["simulator_sha256"] != simulator_digest():
        raise ValueError(
            "policy collection and evaluation require the same simulator implementation"
        )
    unavailable = set(receipt["layouts"])
    if config.phase == "final":
        if config.development_suite is None:
            raise ValueError(
                "final policy evaluation requires the prior development suite declaration"
            )
        previous_path = path.parent / config.development_suite
        previous = PolicyEvaluation.model_validate(read_document(previous_path))
        if previous.phase != "development" or (
            (previous_path.parent / previous.collection).resolve()
            != (path.parent / config.collection).resolve()
        ):
            raise ValueError(
                "final and development suites must name the same policy collection"
            )
        settings = ("seeds", "revisions", "max_new_tokens")
        if any(
            getattr(previous, field) != getattr(config, field) for field in settings
        ):
            raise ValueError(
                "final and development suites must use the same generation budget"
            )
        unavailable.update(layout_digests(previous))
    elif config.development_suite is not None:
        raise ValueError("development_suite is reserved for final policy evaluation")
    if unavailable & layout_digests(config):
        raise ValueError("evaluation overlaps a previously exposed simulator layout")
    return config, receipt


def evaluate_policies(
    loaded: InferenceRun, config: PolicyEvaluation, receipt: dict
) -> dict:
    from klab.data.conversations import render_conversation
    from klab.evaluation.generation import generate_with_token_ids

    tokenizer = loaded.tokenizer
    template = BUILTIN["agentic_v1"]
    missing = template.missing_special_tokens(tokenizer)
    if missing:
        raise ValueError("policy synthesis evaluation requires an agentic_v1 tokenizer")
    stop_ids = template.stop_token_ids(tokenizer)
    context = loaded.config.model.max_seq_len

    def generate(messages: Chat, seed: int) -> tuple[str, int, int]:
        # Obtain the exact v2 assistant prefix, including any configured system
        # turn and literal sanitization, using the training renderer.
        answer = "POLICY_ANSWER_PLACEHOLDER"
        rendered = render_conversation(
            {
                "format_version": 2,
                "loss_mode": "assistant_only",
                "messages": [
                    *messages,
                    {"role": "assistant", "content": answer, "effort": POLICY_EFFORT},
                ],
            },
            "policy evaluation",
            template,
        )
        prompt, _, _ = rendered.text.rpartition(answer)
        result, generated = generate_with_token_ids(
            loaded.model,
            tokenizer,
            prompt,
            context,
            config.max_new_tokens,
            loaded.device,
            temperature=0.0,
            seed=seed,
            stop_sequences=template.stop,
            stop_token_ids=stop_ids,
            strict_context=True,
            engine=loaded.engine,
            skip_special_tokens=False,
        )
        input_tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
        return result[len(prompt) :], input_tokens, len(generated)

    results = []
    for task in config.tasks:
        for seed in config.seeds:
            result, _ = synthesize(
                task,
                seed=seed,
                with_source=True,
                revisions=config.revisions,
                generate=generate,
            )
            results.append(
                {"task": task.id, "family": task.family, "seed": seed, **result}
            )
    protocol = config.model_dump(
        mode="json", exclude={"collection", "development_suite"}
    )
    return {
        "source": "policy_synthesis_eval",
        "identity": loaded.identity,
        "collection_sha256": receipt["receipt_sha256"],
        "simulator_sha256": simulator_digest(),
        "source_sha256": source_identity()["sha256"],
        "suite_sha256": canonical_digest(protocol),
        "protocol": protocol,
        "metrics": summarize(results, config.revisions),
        "details": results,
    }
