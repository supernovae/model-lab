"""Declared counterfactual units use native item verdicts, not item averages."""

import json
from types import SimpleNamespace

import pytest

from klab.evaluation import answers


def _case(world, check, expected):
    return {
        "id": f"{world}-{check}",
        "prompt": f"World {world}, check {check}:",
        "category": "probe",
        "kind": "integer",
        "accepted": [str(expected)],
    }


def _panel():
    return {
        "schema_version": 1,
        "name": "scoped transition control",
        "max_new_tokens": 8,
        "items": [
            _case(i, check, expected)
            for i in range(8)
            for check, expected in (
                ("effect-before", 5),
                ("effect-after", 4),
                ("scope-before", 7),
                ("scope-after", 7),
            )
        ],
        "groups": [
            {
                "id": f"{i}-{category}",
                "category": category,
                "members": [
                    f"{i}-{check}-{side}"
                    for check in checks
                    for side in ("before", "after")
                ],
            }
            for i in range(8)
            for category, checks in (
                ("effect", ("effect",)),
                ("scope", ("scope",)),
                ("joint", ("effect", "scope")),
            )
        ],
    }


def _score(tmp_path, monkeypatch, data, misses=()):
    path = tmp_path / "panel.json"
    path.write_text(json.dumps(data))
    panel, digest = answers.read_answers(path)
    outputs = {
        item.prompt: (
            str(int(item.accepted[0]) + 1) if item.id in misses else item.accepted[0]
        )
        for item in panel.items
    }

    def generate(model, tokenizer, prompt, *args, **kwargs):
        return SimpleNamespace(
            text=prompt + outputs[prompt],
            finish_reason="stop",
            prompt_tokens=5,
            completion_tokens=1,
            forward_input_positions=5,
        )

    monkeypatch.setattr(answers, "generate_result", generate)
    model = SimpleNamespace(memory="none", max_seq_len=32)
    loaded = SimpleNamespace(
        model=object(),
        config=SimpleNamespace(model=model),
        tokenizer=object(),
        device="cpu",
        engine="pytorch",
        identity={"checkpoint_sha256": "a" * 64},
    )
    return answers.score_answers(loaded, panel, digest)["answers"]


def test_same_item_score_does_not_imply_same_complete_world_count(
    tmp_path, monkeypatch
):
    panel = _panel()
    concentrated = {item["id"] for item in panel["items"][:4]}
    spread = {f"{i}-effect-after" for i in range(4)}
    first = _score(tmp_path, monkeypatch, panel, concentrated)
    other = _score(tmp_path, monkeypatch, panel, spread)
    assert first["overall"] == other["overall"]
    assert first["overall"]["correct"] == 28
    assert first["groups"]["categories"]["joint"] == {
        "groups": 8,
        "correct": 7,
        "accuracy": 7 / 8,
    }
    assert other["groups"]["categories"]["joint"] == {
        "groups": 8,
        "correct": 4,
        "accuracy": 4 / 8,
    }
    assert other["groups"]["items"][2]["incorrect_members"] == ["0-effect-after"]
    plain = _score(
        tmp_path, monkeypatch, {k: v for k, v in panel.items() if k != "groups"}, spread
    )
    assert "groups" not in plain
    assert plain["items"] == other["items"]


@pytest.mark.parametrize(
    ("wrong", "counts"),
    [
        ((), (8, 8, 8)),
        (("scope-after",), (8, 0, 0)),
        (("effect-after",), (0, 8, 0)),
        (("effect-before", "scope-after"), (0, 0, 0)),
    ],
)
def test_directed_and_unaffected_checks_remain_separate(
    tmp_path, monkeypatch, wrong, counts
):
    score = _score(
        tmp_path,
        monkeypatch,
        _panel(),
        {f"{i}-{name}" for i in range(8) for name in wrong},
    )
    cats = score["groups"]["categories"]
    assert tuple(cats[k]["correct"] for k in ("effect", "scope", "joint")) == counts


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("unknown", "unknown members"),
        ("repeat", "members must be unique"),
        ("duplicate_id", "group IDs must be unique"),
        ("duplicate_membership", "duplicate membership in category"),
        ("category", "nonblank and unpadded"),
        ("singleton", "at least 2 items"),
    ],
)
def test_refuse_ambiguous_groups_before_scoring(tmp_path, problem, message):
    data = _panel()
    first = data["groups"][0]
    if problem == "unknown":
        first["members"][0] = "typo"
    elif problem == "repeat":
        first["members"][0] = first["members"][1]
    elif problem == "duplicate_id":
        data["groups"][1]["id"] = first["id"]
    elif problem == "duplicate_membership":
        data["groups"].append(
            dict(first, id="new", members=list(reversed(first["members"])))
        )
    elif problem == "category":
        first["category"] = "effect "
    else:
        first["members"].pop()
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        answers.read_answers(path)


def test_ordinary_shortcut_and_failed_composition_do_not_qualify(tmp_path, monkeypatch):
    data = _panel()
    data["items"] += [
        _case("control", "plus-one", 4),
        _case("control", "times-two", 8),
        _case("control", "compose-forward", 8),
        _case("control", "compose-reverse", 7),
    ]
    data["groups"] += [
        {
            "id": "atoms",
            "category": "primitives",
            "members": ["control-plus-one", "control-times-two"],
        },
        {
            "id": "ordered",
            "category": "composition",
            "members": ["control-compose-forward", "control-compose-reverse"],
        },
    ]
    # A fixed baseline answer succeeds on the ordinary distribution but not on
    # changed premises. Separately one composition fails despite passing atoms.
    score = _score(
        tmp_path,
        monkeypatch,
        data,
        {f"{i}-effect-after" for i in range(8)} | {"control-compose-forward"},
    )
    by_id = {item["id"]: item for item in score["items"]}
    for i in range(8):
        before, after = (by_id[f"{i}-effect-{side}"] for side in ("before", "after"))
        assert before["correct"] and not after["correct"]
        assert before["normalized_answer"] == after["normalized_answer"]
    cats = score["groups"]["categories"]
    assert (
        cats["joint"]["correct"],
        cats["primitives"]["correct"],
        cats["composition"]["correct"],
    ) == (0, 1, 0)


@pytest.mark.parametrize("key", ["groups", "members"])
def test_refuse_duplicate_json_keys_before_group_scoring(tmp_path, key):
    data = json.dumps(_panel())
    overwritten = data.replace(f'"{key}":', f'"{key}": [], "{key}":', 1)
    path = tmp_path / "duplicated.json"
    path.write_text(overwritten)
    with pytest.raises(ValueError, match=f"duplicate JSON key: {key}"):
        answers.read_answers(path)
