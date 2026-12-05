"""Stable capability IDs for typed answer panels and their reports."""

CAPABILITY_REGISTRY_VERSION = 1
CAPABILITIES = {
    "language": ("syntax", "coreference", "equivalence"),
    "knowledge": ("relations", "recall"),
    "reasoning": ("deduction", "induction", "analogy", "contradiction"),
    "math": ("arithmetic", "composition", "symbolic"),
    "computation": ("variables", "recursion", "branching", "state"),
    "causality": ("intervention", "counterfactual", "consequence"),
    "context": ("binding", "retrieval", "override"),
    "planning": ("preconditions", "dependencies", "decomposition"),
    "metacognition": ("uncertainty", "insufficient_information"),
    "tool": ("selection", "schema", "execution", "recovery", "no_tool"),
    "chat": ("instruction_following", "state_tracking"),
}
CAPABILITY_IDS = frozenset(
    f"{family}.{skill}" for family, skills in CAPABILITIES.items() for skill in skills
)


def is_weights_only_answer(observation: dict) -> bool:
    """Accept legacy greedy receipts only if they omit mode and tool evidence."""
    if "tool_execution" in observation:
        return False
    if "evaluation_mode" not in observation:
        return observation.get("protocol") == "greedy_first_line_v1"
    return observation["evaluation_mode"] == "weights_only_answer"
