import json
import os

import numpy as np
import pytest
import torch
from test_training import config

from klab.config.models import RunConfig
from klab.data.conversations import iter_rendered_conversations
from klab.data.packing import TokenBlockDataset, prepare_data
from klab.data.tokenizer import load_tokenizer
from klab.model.transformer import DenseLM
from klab.verification_proofs import verification_options


def conversation(question, answer):
    return (
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            }
        )
        + "\n"
    )


def test_local_chat_content_changes_cache_and_overlap_is_rejected(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    options = verification_options(tmp_path)
    original = config(tmp_path)
    train_path, validation_path = (
        tmp_path / "train.jsonl",
        tmp_path / "validation.jsonl",
    )
    train_path.write_text(
        conversation("Tell me about the library.", "It has many books to read.") * 8
    )
    validation_path.write_text(
        conversation("What is in the garden?", "The garden has many flowers.") * 8
    )
    local = original.model_copy(
        update={
            "dataset": original.dataset.model_copy(
                update={
                    "source": "local_chat",
                    "train_path": train_path,
                    "validation_path": validation_path,
                    "license": "CC0-1.0",
                }
            )
        }
    )
    tokenizer = load_tokenizer(local.tokenizer.path)
    first = prepare_data(local, tokenizer, **options)
    previous = train_path.stat()
    train_path.write_text(
        conversation("Tell me about the library.", "It has many books to lend.") * 8
    )
    assert train_path.stat().st_size == previous.st_size
    os.utime(train_path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    second = prepare_data(local, tokenizer, **options)
    assert first.root != second.root
    assert not np.array_equal(first.train, second.train)
    assert first.manifest["license"] == "CC0-1.0"
    validation_path.write_bytes(train_path.read_bytes())
    with pytest.raises(ValueError, match="overlapping conversation"):
        prepare_data(local, tokenizer, **options)


def test_tampered_prepared_cache_cannot_be_reused(tmp_path):
    configured = config(tmp_path)
    tokenizer = load_tokenizer(configured.tokenizer.path)
    prepared = prepare_data(configured, tokenizer)
    path = prepared.root / "train.npy"
    values = np.load(path)
    values[0] = (values[0] + 1) % configured.model.vocab_size
    np.save(path, values)
    with pytest.raises(ValueError):
        prepare_data(configured, tokenizer)


@pytest.mark.parametrize("loss_mode", ["assistant_only", "all_tokens"])
def test_isolated_chat_keeps_context_and_supervision_in_each_row(tmp_path, loss_mode):
    def chat(*messages):
        return (
            json.dumps(
                {"format_version": 2, "loss_mode": loss_mode, "messages": messages}
            )
            + "\n"
        )

    def message(role, content):
        return {"role": role, "content": content}

    first = chat(message("user", "A short prompt"), message("assistant", "One"))
    later = chat(
        message("user", "First question"),
        message("assistant", "First reply"),
        message("user", "Second question"),
        message("assistant", "Second reply"),
    )
    validation = chat(message("user", "A fresh query"), message("assistant", "Answer"))
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "validation.jsonl"
    train_path.write_text(first + later, encoding="utf-8")
    val_path.write_text(validation, encoding="utf-8")
    raw = config(tmp_path).model_dump(mode="python")
    raw["dataset"].update(
        source="local_chat",
        train_path=train_path,
        validation_path=val_path,
        license="CC0-1.0",
        chat_packing="isolated",
    )
    row_tokens = 128
    raw["training"]["seq_len"] = row_tokens
    raw["model"]["max_seq_len"] = row_tokens
    configured = RunConfig.model_validate(raw)
    tokenizer = load_tokenizer(configured.tokenizer.path)
    original = prepare_data(configured, tokenizer)
    assert (
        original.manifest["cache_identity"]["packing"]["chat_row_tokens"] == row_tokens
    )
    original_blocks = TokenBlockDataset(
        original.train, row_tokens, supervision=original.train_supervision
    )
    assert len(original_blocks) == 2
    assert len(original.validation) == row_tokens + 1
    later_rendered = list(iter_rendered_conversations(train_path))[1]
    later_encoding = tokenizer.encode(later_rendered.text, add_special_tokens=False)
    expected = later_encoding.ids + [tokenizer.token_to_id("<eos>")]
    inputs, targets = original_blocks[1]
    assert inputs[: len(expected)].tolist() == expected
    assert inputs[len(expected) :].eq(tokenizer.token_to_id("<pad>")).all()
    # The prediction for EOS belongs to the conversation. All later positions
    # and the lookahead into the next row are excluded from loss.
    assert targets[len(expected) - 2].item() == expected[-1]
    assert targets[len(expected) - 1 :].eq(-100).all()
    assert original_blocks[0][1][-1].item() == -100
    for position, (start, end) in enumerate(later_encoding.offsets[1:]):
        supervised = any(
            a <= start < end <= b for a, b in later_rendered.supervision_spans
        )
        assert targets[position].item() == (
            expected[position + 1] if supervised else -100
        )

    changed = chat(
        message("user", "An unrelated conversation with a different length"),
        message("assistant", "Different reply"),
    )
    train_path.write_text(changed + later, encoding="utf-8")
    replacement = prepare_data(configured, tokenizer)
    assert original.root != replacement.root
    replacement_blocks = TokenBlockDataset(
        replacement.train, row_tokens, supervision=replacement.train_supervision
    )
    assert not torch.equal(original_blocks[0][0], replacement_blocks[0][0])
    assert torch.equal(inputs, replacement_blocks[1][0])
    assert torch.equal(targets, replacement_blocks[1][1])
    model = DenseLM(configured.model, configured.attention).eval()
    left = torch.stack([original_blocks[i][0] for i in range(2)])
    right = torch.stack([replacement_blocks[i][0] for i in range(2)])
    with torch.inference_mode():
        torch.testing.assert_close(model(left)[1], model(right)[1], rtol=0, atol=0)

    raw["training"]["seq_len"] = 8
    with pytest.raises(ValueError, match=r"train chat record 1 needs .* including EOS"):
        prepare_data(RunConfig.model_validate(raw), tokenizer)
