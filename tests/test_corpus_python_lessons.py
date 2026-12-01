"""Verify the executable lesson pair contract."""

import json
from hashlib import sha256

import pytest

from klab.canonical import canonical_json
from klab.corpus.python_lessons import compile_lessons


def _declaration(tmp_path, *, alternative=(4, 2), missing=False):
    row = {
        "claim_class": "explicit",
        "source_id": "Doc/tutorial/datastructures.rst#L3-L4",
        "subject": "python:other" if missing else "python:stack",
        "predicate": "python:retrieval-order",
        "value": {"kind": "entity", "id": "python:lifo"},
    }
    payload = canonical_json(row) + b"\n"
    (tmp_path / "assertions.jsonl").write_bytes(payload)
    path = tmp_path / "lessons.json"
    path.write_bytes(
        canonical_json(
            {
                "assertions": {
                    "path": "assertions.jsonl",
                    "sha256": sha256(payload).hexdigest(),
                    "max_rows": 1,
                },
                "cases": [
                    {
                        "id": "stack-test",
                        "family": "stack-test",
                        "operation": "stack",
                        "initial": (1, 2),
                        "counterfactual": alternative,
                    }
                ],
            }
        )
    )
    return path


def test_compiler_replays_and_aligns_renders(tmp_path):
    declaration = _declaration(tmp_path)
    output = tmp_path / "out.jsonl"
    receipt = compile_lessons(declaration, output)
    row = json.loads(output.read_bytes())
    assert receipt["pairs"] == receipt["families"] == 1
    assert receipt["sha256"] == sha256(output.read_bytes()).hexdigest()
    assert row["evidence"] == ["Doc/tutorial/datastructures.rst#L3-L4"]
    assert row["program_shape"] == "stack"
    for view in ("reference", "lesson"):
        assert "[2, 1]" in row[view] and "[2, 4]" in row[view]
    with pytest.raises(FileExistsError):
        compile_lessons(declaration, output)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"missing": True}, "missing required reviewed evidence"),
        ({"alternative": (1, 2)}, "mutation does not change the answer"),
    ],
)
def test_invalid_examples_produce_no_artifact(tmp_path, options, message):
    declaration = _declaration(tmp_path, **options)
    output = tmp_path / "out.jsonl"
    with pytest.raises(ValueError, match=message):
        compile_lessons(declaration, output)
    assert not output.exists()
