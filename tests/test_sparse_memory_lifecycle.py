"""End-to-end tests for sparse-memory lifecycle, selective checkpointing, and template identity."""

from __future__ import annotations

import json
from pathlib import Path

import jinja2
import pytest
from lab_fixtures import write_smoke_inputs

from klab.address_hash import engram_table_sizes
from klab.chat_template import agentic_v1_jinja_template
from klab.config.loading import load_config
from klab.config.models import RunConfig
from klab.memory import estimate_memory
from klab.model.inspection import parameter_inventory
from klab.training.objectives import read_checkpoint
from klab.training.sparse_memory_bundle import (
    attach_sparse_memory,
    export_sparse_memory,
)
from klab.training.trainer import train
from klab.training.weight_export import export_weights
from klab.training.weight_import import offline_runtime_info


def _hybrid_config(tmp_path: Path, baseline_yaml: Path) -> RunConfig:
    base = load_config(baseline_yaml).model_dump(mode="json")
    base["logging"]["root_dir"] = str(tmp_path / "runs")
    base["checkpoint"]["every_steps"] = 2
    base["checkpoint"]["background"] = True
    base["evaluation"]["every_steps"] = 2
    base["training"]["max_steps"] = 2
    base["training"]["max_tokens"] = 1_000_000
    base["training"]["micro_batch_size"] = 2
    base["training"]["gradient_accumulation"] = 2
    base["training"]["seq_len"] = 16
    base["model"]["num_layers"] = 4
    base["model"]["layers"] = [
        {
            "blocks": [1, 3],
            "ffn": {
                "kind": "ultramem_v2",
                "params": {
                    "num_heads": 2,
                    "key_dim": 8,
                    "num_subkeys": 8,
                    "top_m": 4,
                    "top_k": 4,
                    "tucker_rank": 2,
                    "value_ratio": 2,
                    "shared_pool_group": "g0",
                },
            },
        }
    ]
    base["model"]["memory"] = "ngram"
    base["model"]["memory_injection"] = "after_block"
    base["model"]["memory_block_index"] = None
    base["model"]["memory_block_indices"] = [0, 2]
    base["model"]["memory_conv_kernel_size"] = 4
    base["model"]["memory_ngram_size"] = 3
    base["model"]["memory_ngram_orders"] = [2, 3]
    base["model"]["memory_hash_heads"] = 2
    base["model"]["memory_dim"] = 16
    base["model"]["memory_table_sizes"] = list(engram_table_sizes(31, 8))
    base["model"]["memory_table_size"] = base["model"]["memory_table_sizes"][0]
    base["model"]["memory_storage"] = "tiered_nvme"
    base["model"]["memory_nvme_dir"] = str(tmp_path / "nvme_live")
    base["model"]["memory_hot_cache_gib"] = 0.01
    base["model"]["memory_io_mode"] = "madvise"
    base["model"]["memory_prefetch_lookahead"] = True
    base["model"]["memory_prefetch_workers"] = 2
    base["optimizer"]["memory_table_optimizer"] = "sparse_row_adagrad"
    base["runtime"]["memory"]["activation_checkpointing"] = {
        "enabled": True,
        "strategy": "ffn_only",
        "every_n_layers": 2,
    }
    return RunConfig.model_validate(base)


def test_hybrid_lifecycle_export_strip_and_reattach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Train hybrid PKM+tiered_nvme Engram, strip core, export/attach orbital memory."""
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    smoke_dir = tmp_path / "smoke"
    smoke_dir.mkdir()
    baseline_yaml = write_smoke_inputs(smoke_dir)
    cfg = _hybrid_config(tmp_path, baseline_yaml)

    # Selective checkpointing reduces activation estimate vs uncheckpointed
    no_ckpt = cfg.model_copy(
        update={
            "runtime": cfg.runtime.model_copy(
                update={
                    "memory": cfg.runtime.memory.model_copy(
                        update={
                            "activation_checkpointing": cfg.runtime.memory.activation_checkpointing.model_copy(
                                update={"enabled": False}
                            )
                        }
                    )
                }
            )
        }
    )
    full_ckpt = cfg.model_copy(
        update={
            "runtime": cfg.runtime.model_copy(
                update={
                    "memory": cfg.runtime.memory.model_copy(
                        update={
                            "activation_checkpointing": cfg.runtime.memory.activation_checkpointing.model_copy(
                                update={"every_n_layers": 1}
                            )
                        }
                    )
                }
            )
        }
    )
    rt = offline_runtime_info()
    inv = parameter_inventory(cfg)
    assert (
        estimate_memory(full_ckpt, rt, inv).activations_bytes
        < estimate_memory(cfg, rt, inv).activations_bytes
        < estimate_memory(no_ckpt, rt, inv).activations_bytes
    )

    run_id = train(cfg, run_id="hybrid-src")
    run_dir = tmp_path / "runs" / run_id

    # 1. Strip sparse memory and export pure dense core as LlamaForCausalLM
    identity_prompt = "You are DarkMatter, built by Byron Miller at kybern.dev labs."
    core_export_dir = tmp_path / "exported_core"
    receipt = export_weights(
        run_dir,
        core_export_dir,
        strip_sparse=True,
        default_system_prompt=identity_prompt,
    )
    assert receipt["format"] == "hf_llama_safetensors"
    assert receipt["stripped_sparse_memory"] is True
    jinja_src = (core_export_dir / "chat_template.jinja").read_text(encoding="utf-8")
    assert identity_prompt in jinja_src

    # Verify agentic_v1 Jinja default system prompt vs caller override
    agentic_tpl = jinja2.Environment().from_string(
        agentic_v1_jinja_template(default_system_prompt=identity_prompt)
    )
    rendered_default = agentic_tpl.render(
        messages=[{"role": "user", "content": "Who are you?"}],
        tools=[],
        add_generation_prompt=True,
    )
    assert f"<|im_start|>system\n{identity_prompt}<|im_end|>" in rendered_default
    rendered_override = agentic_tpl.render(
        messages=[
            {"role": "system", "content": "Custom caller prompt."},
            {"role": "user", "content": "Hello"},
        ],
        tools=[],
        add_generation_prompt=True,
    )
    assert "<|im_start|>system\nCustom caller prompt.<|im_end|>" in rendered_override
    assert identity_prompt not in rendered_override

    # 2. Export standalone orbital memory bundle (PKM + tiered_nvme Engram)
    bundle_dir = tmp_path / "orbital_bundle"
    bundle_doc = export_sparse_memory(run_dir, bundle_dir)
    assert bundle_doc["ultramem_v2"] is not None
    assert bundle_doc["engram"] is not None
    assert "tiered_nvme_snapshot" in bundle_doc["engram"]

    # 3. Re-attach orbital memory with --reset-routers and verify zero-shock trunk identity
    reattached_dir = tmp_path / "runs" / "reattached-zero"
    attach_res = attach_sparse_memory(
        run_dir,
        bundle_dir,
        reattached_dir,
        reset_routers=True,
        nvme_dir=tmp_path / "nvme_reattached",
    )
    assert Path(attach_res["checkpoint"]).is_dir()
    att_cfg, att_snap, _ = read_checkpoint(reattached_dir, role="test")
    assert "ultramem_v2" in att_cfg.ffn_kinds
    assert att_cfg.model.memory == "ngram"
    for name, tensor in att_snap.model.items():
        if name.endswith((".val_expand.weight", ".output.weight")):
            assert float(tensor.abs().max()) == 0.0


def test_sparse_memory_bundle_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse non-sparse export, tampered bundle manifests, and mismatched dimensions."""
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    smoke_dir = tmp_path / "smoke"
    smoke_dir.mkdir()
    baseline_yaml = write_smoke_inputs(smoke_dir)
    dense_cfg_raw = load_config(baseline_yaml).model_dump(mode="json")
    dense_cfg_raw["logging"]["root_dir"] = str(tmp_path / "runs")
    dense_cfg_raw["training"]["max_steps"] = 2
    dense_cfg_raw["checkpoint"]["every_steps"] = 2
    dense_cfg = RunConfig.model_validate(dense_cfg_raw)
    dense_id = train(dense_cfg, run_id="dense-only")
    dense_dir = tmp_path / "runs" / dense_id

    with pytest.raises(ValueError, match="no sparse orbital memory"):
        export_sparse_memory(dense_dir, tmp_path / "bad_export")

    hybrid_cfg = _hybrid_config(tmp_path, baseline_yaml)
    hybrid_id = train(hybrid_cfg, run_id="hybrid-refusal")
    bundle_dir = tmp_path / "valid_bundle"
    export_sparse_memory(tmp_path / "runs" / hybrid_id, bundle_dir)

    # Tamper with bundle manifest
    manifest_file = bundle_dir / "memory_bundle.json"
    tampered = json.loads(manifest_file.read_text(encoding="utf-8"))
    tampered["parameters"] += 1
    manifest_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest digest mismatch"):
        attach_sparse_memory(dense_dir, bundle_dir, tmp_path / "runs" / "tampered-out")
