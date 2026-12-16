"""Weight-only quantization: a sealed artifact with both held-out losses."""

from __future__ import annotations

import json
import sys

import pytest
import torch
from test_training import config

from klab.cli.main import main
from klab.evaluation.inference import load_run
from klab.evaluation.quantization import MANIFEST, QuantLinear, quantize_weight
from klab.training.int8_weights import FixedInt8Grid
from klab.training.trainer import train


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("quantize")
    original = config(root)
    tail = getattr(request, "param", False)
    small = original.model_copy(
        update={
            "training": original.training.model_copy(update={"max_steps": 2}),
            **(
                {
                    "model": original.model.model_copy(update={"ffn_dim": 18}),
                    "runtime": original.runtime.model_copy(
                        update={"precision": "bf16"}
                    ),
                }
                if tail
                else {}
            ),
            "optimizer": original.optimizer.model_copy(update={"warmup_steps": 0}),
            "checkpoint": original.checkpoint.model_copy(update={"every_steps": 1}),
        }
    )
    train(small, run_id="source")
    return small


def _cli(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["klab", *argv])
    main()
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("bits", "group", "trained_run"),
    [
        (8, [], False),
        (8, ["--group-size", "8"], True),
        (4, ["--group-size", "8"], False),
    ],
    indirect=("trained_run",),
)
def test_quantized_checkpoint_records_both_losses_and_generates(
    trained_run, tmp_path, monkeypatch, capsys, bits, group
):
    runs = str(trained_run.logging.root_dir)
    output = tmp_path / f"int{bits}"
    result = _cli(
        monkeypatch,
        capsys,
        *("weights", "quantize", "source", "--runs-dir", runs),
        *("--output", str(output), "--bits", str(bits), *group),
    )
    heldout = result["heldout"]
    source, quantized = heldout["source"]["loss"], heldout["quantized"]["loss"]
    assert source > 0 and quantized > 0
    assert heldout["loss_delta"] == pytest.approx(quantized - source)
    assert heldout["weight_bytes"]["quantized"] < heldout["weight_bytes"]["source"]
    unquantized = load_run("source", trained_run.logging.root_dir)
    assert (
        result["source"]["checkpoint_sha256"]
        == unquantized.identity["checkpoint_sha256"]
    )
    assert heldout["source"]["loss"] == pytest.approx(unquantized.evaluate()["loss"])
    assert heldout["settings"]["scoring_precision"] == trained_run.runtime.precision
    loaded = load_run("source", trained_run.logging.root_dir, quantized=output)
    assert all(
        isinstance(loaded.model.get_submodule(name), QuantLinear)
        for name in result["modules"]
    )
    assert loaded.evaluate()["loss"] == pytest.approx(quantized)
    if bits == 8 and group:
        source = unquantized.model.blocks[0].ffn.down.weight
        layer = loaded.model.blocks[0].ffn.down
        bf16_view = source.to(torch.bfloat16)
        grid = FixedInt8Grid.from_initial_weights(bf16_view, group_size=8, headroom=1.0)
        assert layer.scale.shape == (16, 3, 1)
        assert layer.qweight.shape == (16, 18)
        assert torch.equal(layer.scale, grid.scales)
        assert torch.equal(layer.qweight, grid.quantize(bf16_view))
        assert result["source"]["projection_storage_dtype"] == "float32"
        assert result["source"]["quantizer_source_dtype"] == "bfloat16"
        receipt = _cli(
            monkeypatch,
            capsys,
            "eval",
            "source",
            "--runs-dir",
            runs,
            "--quantized",
            str(output),
        )
        assert (
            receipt["identity"]["quantization"]["scheme"]["rounding"] == "nearest_even"
        )
        assert receipt["loss"] == pytest.approx(quantized)

    generated = _cli(
        monkeypatch,
        capsys,
        *("generate", "source", "--runs-dir", runs, "--prompt", "The"),
        *("--max-new-tokens", "4", "--quantized", str(output), "--json"),
    )
    assert generated["identity"]["quantization"]["scheme"]["bits"] == bits
    assert generated["text"].startswith("The")


def test_bf16_source_cast_changes_grouped_int8_grid_at_the_rounding_boundary():
    weight = torch.tensor([[1.003, 0.296]], dtype=torch.float32)
    scheme = {"bits": 8, "granularity": "group", "group_size": 2}
    fp32 = quantize_weight(weight, scheme)
    bf16 = quantize_weight(weight, scheme, source_dtype=torch.bfloat16)
    assert fp32["qweight"].tolist() == [[127, 37]]
    assert bf16["qweight"].tolist() == [[127, 38]]
    assert fp32["scale"].item() == pytest.approx(1.003 / 127)
    assert bf16["scale"].item() == pytest.approx(1.0 / 127)


def test_quantized_weights_refuse_another_checkpoint_or_an_edited_manifest(
    trained_run, tmp_path, monkeypatch, capsys
):
    runs = trained_run.logging.root_dir
    output = tmp_path / "int8"
    _cli(
        monkeypatch,
        capsys,
        *("weights", "quantize", "source", "--runs-dir", str(runs)),
        *("--output", str(output), "--bits", "8"),
    )
    earlier = min((runs / "source/checkpoints").glob("step_*"))
    with pytest.raises(ValueError, match="made from checkpoint"):
        load_run("source", runs, str(earlier), quantized=output)
    manifest = json.loads((output / MANIFEST).read_text())
    manifest["heldout"]["quantized"]["loss"] = 0.0
    (output / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="digest mismatch"):
        load_run("source", runs, quantized=output)
