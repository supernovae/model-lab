"""Presentation helpers for the run report and dashboard."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def context_extension(manifest: Mapping[str, Any]) -> dict[str, object] | None:
    """What a child stage changed from its parent's context, if it recorded any.

    Each entry pairs the parent's value with the run's: the context length, the
    RoPE base and scaling, and the attention kernel when that changed too.
    """
    for decision in manifest.get("resource_decisions") or ():
        if not isinstance(decision, Mapping) or decision.get("kind") != (
            "rope_extension"
        ):
            continue
        source, target = decision["source"], decision["target"]
        changed: dict[str, object] = {
            "max_seq_len": {
                "parent": source["max_seq_len"],
                "run": target["max_seq_len"],
            },
            **{
                name: {
                    "parent": source["attention"][name],
                    "run": target["attention"][name],
                }
                for name in ("rope_base", "rope_scaling")
            },
        }
        kernel = decision.get("attention_implementation")
        if isinstance(kernel, Mapping):
            changed["attention_implementation"] = {
                "parent": kernel["source"],
                "run": kernel["target"],
            }
        if "layers" in source or "layers" in target:
            changed["layers"] = {
                "parent": source.get("layers"),
                "run": target.get("layers"),
            }
        return changed
    return None
