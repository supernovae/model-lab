"""Translate the text System One request subset used by public decision suites."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from klab.canonical import canonical_json
from klab.config.models import StrictModel
from klab.decisions import LABELS, DecisionQuestion


class SystemOneQuestion(StrictModel):
    type: Literal["choice", "noul", "score"]
    instructions: str = Field(min_length=1, max_length=8192)
    criteria: dict[str, str] | list[str] | None = None

    @model_validator(mode="after")
    def validate_criteria(self) -> SystemOneQuestion:
        if self.type == "noul":
            if self.criteria is not None and (
                not isinstance(self.criteria, dict)
                or set(self.criteria) != {"true", "false"}
            ):
                raise ValueError(
                    "noul criteria must contain true and false descriptions"
                )
        else:
            expected = dict if self.type == "choice" else list
            if not isinstance(self.criteria, expected) or not 2 <= len(
                self.criteria
            ) <= len(LABELS):
                raise ValueError(f"{self.type} requires 2–26 criteria")
            if self.type == "choice" and any(
                not name.strip() for name in self.criteria
            ):
                raise ValueError("choice labels must be nonempty")
        return self

    def decision(self, key: str, state: str) -> tuple[DecisionQuestion, list[str]]:
        instructions = self.instructions
        match self.type:
            case "noul":
                kind = "truth"
                labels = options = ["no", "yes"]
                if self.criteria is not None:
                    instructions += (
                        f"\nYes: {self.criteria['true']}\nNo: {self.criteria['false']}"
                    )
            case "choice":
                kind = "choice"
                labels = list(self.criteria)
                options = [f"{label}: {self.criteria[label]}" for label in labels]
            case "score":
                kind = "ordinal"
                labels = [str(i) for i in range(len(self.criteria))]
                options = [
                    f"{label}: {criterion}"
                    for label, criterion in zip(labels, self.criteria, strict=True)
                ]
        return DecisionQuestion(
            id=key, kind=kind, state=state, question=instructions, options=options
        ), labels

    def answer(self, labels: list[str], values: list[float]) -> dict:
        probabilities = dict(zip(labels, map(math.exp, values), strict=True))
        if self.type == "noul":
            return {"type": "noul", "noul": probabilities["yes"]}
        best = max(probabilities, key=probabilities.__getitem__)
        return {
            "type": self.type,
            self.type: best if self.type == "choice" else int(best),
            "probabilities": probabilities,
        }


class SystemOneRequest(StrictModel):
    model: str
    state: JsonValue
    questions: dict[str, SystemOneQuestion] = Field(min_length=1, max_length=32)

    def decisions(self):
        state = (
            self.state
            if isinstance(self.state, str)
            else canonical_json(self.state).decode()
        )
        for key, question in self.questions.items():
            decision, labels = question.decision(key, state)
            yield key, question, decision, labels
