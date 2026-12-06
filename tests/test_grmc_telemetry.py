"""Fast (<10s) CPU unit tests for GRMC probes, Iso-FLOP ledgers, advisor, plots, and dashboard."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
import torch
from torch.nn import functional as F

from klab.cli.main import build_parser
from klab.config.loading import load_config
from klab.config.models import RunConfig
from klab.dashboard.grmc_view import (
    _iso_flops_dict,
    _pareto_figure,
    _run_diagnostics_figure,
    _run_series,
)
from klab.dashboard.queries import DashboardSnapshot, RunRecord
from klab.grmc.advise import advise_experiment
from klab.grmc.compartmentalization import (
    evaluate_compartmentalization,
    memory_intervention,
)
from klab.grmc.config import GRMCProbeConfig, PaperLedgerConfig
from klab.grmc.grad_bottleneck import measure_head_gradient_survival
from klab.grmc.iso_flops import compute_iso_flop_profile
from klab.grmc.ledger import (
    PaperLedgerWriter,
    load_experiment_runs,
    read_paper_manifest,
)
from klab.grmc.memory_health import measure_memory_health
from klab.grmc.paper_plots import generate_paper_artifacts
from klab.grmc.probe_data import (
    ALGORITHMIC_BINDING_PATH,
    FACTUAL_CLOZE_PATH,
    build_static_probe_batch,
    generate_algorithmic_binding_items,
    generate_factual_cloze_items,
    load_probe_jsonl,
    write_factual_canary_corpus_jsonl,
)
from klab.grmc.rankme import effective_rank, measure_bus_effective_ranks
from klab.grmc.runner import GRMCProbeRunner
from klab.model.transformer import DenseLM
from klab.training.manifest import config_sha256
from klab.training.metric_registry import metric_spec


def _tiny_hybrid_config_dict(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 2,
        "name": "tiny-grmc-d64",
        "seed": 42,
        "runtime": {
            "engine": "pytorch",
            "backend": "cpu",
            "precision": "fp32",
        },
        "model": {
            "vocab_size": 300,
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "ffn_dim": 128,
            "max_seq_len": 64,
            "memory": "ngram",
            "memory_table_size": 127,
            "memory_dim": 16,
            "memory_ngram_size": 3,
            "memory_ngram_orders": [2, 3],
            "memory_hash_heads": 2,
            "memory_table_sizes": [127, 131, 137, 139],
            "mtp_heads": 1,
            "layers": [
                {
                    "blocks": [1],
                    "ffn": {
                        "kind": "ultramem_v2",
                        "params": {
                            "num_heads": 2,
                            "key_dim": 16,
                            "num_subkeys": 8,
                            "top_m": 4,
                            "top_k": 4,
                            "tucker_rank": 2,
                            "value_dim": 32,
                            "sparse_lr_multiplier": 5.0,
                        },
                    },
                }
            ],
        },
        "tokenizer": {"path": str(tmp_path / "tok.json")},
        "dataset": {
            "source": "synthetic",
            "synthetic_task": "stories",
            "cache_dir": str(tmp_path / "cache"),
            "train_max_documents": 32,
            "validation_max_documents": 8,
            "train_max_tokens": 2048,
            "validation_max_tokens": 512,
        },
        "training": {
            "seq_len": 64,
            "micro_batch_size": 2,
            "gradient_accumulation": 1,
            "max_steps": 10,
            "max_tokens": 1280,
        },
        "optimizer": {
            "name": "adamw",
            "peak": 1e-3,
            "floor": 1e-4,
            "warmup_steps": 2,
            "weight_decay": 0.01,
        },
        "evaluation": {"every_steps": 5},
        "checkpoint": {"every_steps": 5},
        "logging": {"root_dir": str(tmp_path / "runs")},
    }
    base.update(overrides)
    return base


def test_grmc_opt_in_preserves_legacy_config_sha256_and_probe_datasets(
    tmp_path: Path,
) -> None:
    """Default RunConfig omits grmc/paper_ledger without altering config_sha256."""
    raw = _tiny_hybrid_config_dict(tmp_path)
    cfg_default = RunConfig.model_validate(raw)
    dumped = cfg_default.model_dump(mode="json")
    assert "grmc" not in dumped["evaluation"]
    assert "paper_ledger" not in dumped["logging"]
    cfg_explicit_none = RunConfig.model_validate(
        {
            **raw,
            "evaluation": {**raw["evaluation"], "grmc": None},
            "logging": {**raw["logging"], "paper_ledger": None},
        }
    )
    assert config_sha256(cfg_explicit_none.model_dump(mode="json")) == config_sha256(
        dumped
    )

    # Packaged synthetic JSONL probes exist, parse cleanly, and reproduce deterministically
    algo_packaged = load_probe_jsonl(ALGORITHMIC_BINDING_PATH)
    fact_packaged = load_probe_jsonl(FACTUAL_CLOZE_PATH)
    assert len(algo_packaged) == 32
    assert len(fact_packaged) == 32
    assert algo_packaged == generate_algorithmic_binding_items(count=32, seed=1337)
    assert fact_packaged == generate_factual_cloze_items(count=32, seed=2026)

    inputs, targets = build_static_probe_batch(
        algo_packaged, vocab_size=300, seq_len=64, batch_size=2
    )
    assert tuple(inputs.shape) == (2, 64)
    assert tuple(targets.shape) == (2, 64)
    assert bool((targets != -100).any())

    canary_path = tmp_path / "factual_canaries.jsonl"
    canary_sha = write_factual_canary_corpus_jsonl(canary_path, fact_packaged)
    assert len(canary_sha) == 64
    canary_rows = [
        json.loads(line)
        for line in canary_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(canary_rows) == 32
    assert canary_rows[0]["text"].startswith(fact_packaged[0].prompt)

    # Standalone `python -m klab.grmc.advise --help` runs without circular imports (#831)
    adv_help = subprocess.run(
        [sys.executable, "-m", "klab.grmc.advise", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--exp" in adv_help.stdout


def test_grmc_probes_hooks_rankme_eta_head_and_memory_health_d64(
    tmp_path: Path,
) -> None:
    """D=64 hybrid DenseLM verifies compartmentalization hooks, RankMe, eta_head, and PKM health."""
    torch.manual_seed(7)
    cfg = RunConfig.model_validate(_tiny_hybrid_config_dict(tmp_path))
    model = DenseLM(cfg.model, cfg.attention)

    # Activate non-zero val_expand and Engram value projection so sparse memory contributes
    with torch.no_grad():
        pkm_block = model.blocks[1].ffn
        pkm_block.val_expand.weight.normal_(mean=0.0, std=0.15)
        pkm_block.mem_gate.weight.normal_(mean=0.0, std=0.5)
        assert model.memory is not None
        for p in model.memory.parameters():
            if p.ndim >= 2:
                p.normal_(mean=0.0, std=0.15)

    snap_params = {k: v.detach().clone() for k, v in model.named_parameters()}

    # 1. Verify RankMe mathematical properties on synthetic matrices
    rank1 = torch.ones((32, 64), dtype=torch.float32)
    assert math.isclose(effective_rank(rank1), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    ortho = torch.eye(64, dtype=torch.float32)
    assert math.isclose(effective_rank(ortho), 64.0, rel_tol=1e-4, abs_tol=1e-4)

    # 2. Verify zero_all_memory matches pure trunk output and restores weights cleanly
    probe_cfg = GRMCProbeConfig(
        enabled=True,
        probe_interval=2,
        seq_len=64,
        batch_size=2,
        gsnr_sketch_dim=256,
        gsnr_microbatches=4,
    )
    runner = GRMCProbeRunner(probe_cfg, vocab_size=300, max_seq_len=64)
    runner.attach_slot_observers(model)
    x_probe, y_probe = runner.fact_batch

    with memory_intervention(model, "full"):
        out_full = model(x_probe)[0]
    with memory_intervention(model, "zero_engram"):
        out_ze = model(x_probe)[0]
    with memory_intervention(model, "zero_all_memory"):
        out_nm = model(x_probe)[0]
    with memory_intervention(model, "swapped_engram_shard"):
        out_sw = model(x_probe)[0]

    assert not torch.allclose(out_full, out_ze)
    assert not torch.allclose(out_ze, out_nm)
    assert not torch.allclose(out_full, out_sw)

    # 3. Verify analytical eta_head matches exact autograd ||W^T dL_dlogits||_F / ||dL_dlogits||_F
    head_metrics = measure_head_gradient_survival(model, x_probe, y_probe)
    model.eval()
    with torch.no_grad():
        # Recompute logits with requires_grad on logits alone to verify analytical ratio
        hidden_holder: list[torch.Tensor] = []
        h_hook = model.output.register_forward_pre_hook(
            lambda _m, a: hidden_holder.append(a[0].detach())
        )
        try:
            _ = model(x_probe)
        finally:
            h_hook.remove()
    h_valid = hidden_holder[-1].reshape(-1, 64)[y_probe.reshape(-1) != -100].float()
    t_valid = y_probe.reshape(-1)[y_probe.reshape(-1) != -100]
    logits_req = (h_valid @ model.output.weight.detach().float().T).requires_grad_(True)
    loss = F.cross_entropy(logits_req, t_valid, reduction="sum")
    (g_logits,) = torch.autograd.grad(loss, logits_req)
    expected_eta = float(
        (g_logits @ model.output.weight.detach().float()).norm() / g_logits.norm()
    )
    assert math.isclose(head_metrics.eta_head, expected_eta, rel_tol=1e-5, abs_tol=1e-5)
    assert head_metrics.eta_bypass is not None  # MTP head bypass detected

    # 4. Run unified GRMCProbeRunner (compartmentalization + RankMe + eta_head + PKM health + GSNR)
    snapshot = runner.evaluate(model, step=2, tokens_seen=256)
    scalars = snapshot.to_scalar_metrics()
    for required_key in (
        "grmc/loss_algo_full",
        "grmc/loss_fact_full",
        "grmc/delta_algo",
        "grmc/delta_fact",
        "grmc/ssi",
        "grmc/erank_working",
        "grmc/erank_memory",
        "grmc/eta_head",
        "grmc/eta_bypass",
        "grmc/pkm_top1pct_concentration",
        "grmc/pkm_dead_slot_fraction",
        "grmc/pkm_abstain_rate",
        "grmc/fast_weight_norm_ratio",
        "grmc/gsnr_trunk",
        "grmc/gsnr_pkm",
    ):
        assert required_key in scalars
        assert math.isfinite(scalars[required_key])
        assert metric_spec(required_key) is not None

    assert snapshot.bus_rank.erank_working > 1.0
    assert snapshot.bus_rank.erank_memory is not None
    assert snapshot.bus_rank.erank_memory > 1.0
    assert 0.0 <= (snapshot.memory_health.pkm_dead_slot_fraction or 0.0) <= 1.0
    assert (snapshot.memory_health.fast_weight_norm_ratio or 0.0) > 0.0

    # Zero residual gradients and zero parameter mutation after probe evaluation
    for k, p in model.named_parameters():
        assert p.grad is None, f"residual grad left on {k}"
        assert torch.equal(p.data, snap_params[k]), f"probe mutated {k}"

    # Verify standalone compartmentalization helper & memory_health helper on pure dense model too
    dense_cfg = RunConfig.model_validate(
        _tiny_hybrid_config_dict(
            tmp_path,
            model={
                "vocab_size": 300,
                "hidden_dim": 64,
                "num_layers": 2,
                "num_heads": 4,
                "ffn_dim": 128,
                "max_seq_len": 64,
            },
        )
    )
    dense_model = DenseLM(dense_cfg.model, dense_cfg.attention)
    comp_dense = evaluate_compartmentalization(
        dense_model, runner.algo_batch, runner.fact_batch
    )
    assert math.isclose(comp_dense.delta_algo, 0.0, abs_tol=1e-6)
    assert math.isclose(comp_dense.delta_fact, 0.0, abs_tol=1e-6)
    health_dense = measure_memory_health(dense_model, x_probe, y_probe, step=2)
    assert health_dense.has_pkm is False
    assert health_dense.gsnr_pkm is None
    rank_dense = measure_bus_effective_ranks(dense_model, x_probe)
    assert rank_dense.erank_memory is None

    # Verify RankMe ratio normalizes by min(D, sampled_tokens) when D > sampled_tokens
    rank_capped = measure_bus_effective_ranks(
        dense_model, x_probe[:, :16], max_tokens=16
    )
    assert rank_capped.sampled_tokens == 16
    assert math.isclose(
        rank_capped.erank_working_ratio,
        rank_capped.erank_working / 16.0,
        rel_tol=1e-6,
    )

    # Verify slot observer ignores eval() + probe forwards, tracks grad-enabled train forwards,
    # and round-trips sidecar state cleanly (#830)
    eval_runner = GRMCProbeRunner(probe_cfg, vocab_size=300, max_seq_len=64)
    eval_runner.attach_slot_observers(model)
    model.eval()
    _ = model(x_probe)
    _ = eval_runner.evaluate(model, step=2, tokens_seen=256)
    assert (
        eval_runner.slot_tracker.summarize(
            [("p0", model.blocks[1].ffn.pool)], current_step=2
        )[1]
        == 1.0
    )
    model.train()
    eval_runner.notify_step(3)
    loss_train = model(x_probe)[0].sum()
    loss_train.backward()
    model.zero_grad(set_to_none=True)
    conc_before, dead_before = eval_runner.slot_tracker.summarize(
        [("p0", model.blocks[1].ffn.pool)], current_step=3
    )
    assert dead_before is not None and dead_before < 1.0
    sidecar = tmp_path / "slot_tracker.pt"
    eval_runner.save_state(sidecar, model)
    fresh_runner = GRMCProbeRunner(probe_cfg, vocab_size=300, max_seq_len=64)
    assert fresh_runner.restore_state(sidecar, model)
    conc_after, dead_after = fresh_runner.slot_tracker.summarize(
        [("p0", model.blocks[1].ffn.pool)], current_step=3
    )
    assert conc_after == conc_before and dead_after == dead_before

    # Verify MoE Iso-FLOP accounting matches FlopCounterMode (#829)
    from torch.utils.flop_counter import FlopCounterMode

    moe_cfg = load_config(Path("configs/smoke_moe_cpu.yaml"))
    moe_profile = compute_iso_flop_profile(moe_cfg)
    moe_model = DenseLM(moe_cfg.model, moe_cfg.attention).eval()
    moe_tokens = torch.zeros((1, moe_cfg.training.seq_len), dtype=torch.long)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = moe_model(moe_tokens)
    measured_fwd_per_tok = fc.get_total_flops() / float(moe_cfg.training.seq_len)
    ratio = moe_profile.forward_active_flops_per_token / measured_fwd_per_tok
    assert 0.92 <= ratio <= 1.05


def test_paper_ledger_advisor_plots_cli_and_dashboard_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify sealed paper ledger, Parquet rollup, Successive Halving advisor, PDF/SVG plots, and dashboard."""
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    ledger_root = tmp_path / "work" / "experiments"
    exp_id = "grmc-ablation-study"

    # Build two matched-FLOP configs: dense baseline vs hybrid GRMC candidate + one collapsed run
    dense_cfg = RunConfig.model_validate(
        _tiny_hybrid_config_dict(
            tmp_path,
            name="dense-baseline",
            model={
                "vocab_size": 300,
                "hidden_dim": 64,
                "num_layers": 2,
                "num_heads": 4,
                "ffn_dim": 140,
                "max_seq_len": 64,
            },
        )
    )
    hybrid_cfg = RunConfig.model_validate(
        _tiny_hybrid_config_dict(tmp_path, name="darkmatter-hybrid")
    )
    iso_dense = compute_iso_flop_profile(dense_cfg)
    iso_hybrid = compute_iso_flop_profile(hybrid_cfg)
    assert iso_dense.sparse_lookup_parameters == 0
    assert iso_hybrid.sparse_lookup_parameters > 0
    assert iso_hybrid.training_fast_weight_flops_per_token > 0
    assert iso_hybrid.sparse_lookup_bytes_per_token > 0

    # 1) Write baseline run ledger
    w_base = PaperLedgerWriter(
        PaperLedgerConfig(
            enabled=True,
            experiment_id=exp_id,
            ledger_root=ledger_root,
            ablation_tier="dense_baseline",
        ),
        run_id="run-01-dense",
        config=dense_cfg,
    )
    for step_idx, tok in ((100, 100_000_000), (200, 200_000_000), (300, 300_000_000)):
        w_base.append_metrics(
            step=step_idx,
            tokens_seen=tok,
            elapsed_seconds=float(step_idx),
            metrics={
                "performance/tokens_per_second": 16_000.0,
                "validation/loss": 3.4 - 0.1 * (step_idx / 100),
                "validation/perplexity": math.exp(3.4 - 0.1 * (step_idx / 100)),
                "grmc/delta_fact": 0.0,
                "grmc/delta_algo": 0.0,
                "grmc/ssi": 0.0,
                "grmc/acc_fact_full": 0.22 + 0.02 * (step_idx / 100),
                "grmc/acc_algo_full": 0.55 + 0.05 * (step_idx / 100),
                "grmc/erank_working": 38.0,
                "grmc/erank_working_ratio": 38.0 / 64.0,
                "grmc/eta_head": 0.52,
            },
            kind="grmc_probe",
        )
    sha_base = w_base.finalize()
    mf_base, read_sha = read_paper_manifest(w_base.manifest_path)
    assert read_sha == sha_base
    assert mf_base.sustained_tokens_per_sec == 16_000.0
    assert w_base.metrics_parquet_path.is_file()
    assert pq.read_table(w_base.metrics_parquet_path).num_rows == 3

    # 2) Write healthy hybrid run (SSI > 0, erank >= 20% D, TPS within 5% of baseline)
    w_good = PaperLedgerWriter(
        PaperLedgerConfig(
            enabled=True,
            experiment_id=exp_id,
            ledger_root=ledger_root,
            ablation_tier="grmc_pkm_engram",
        ),
        run_id="run-02-hybrid-good",
        config=hybrid_cfg,
    )
    for step_idx, tok in ((100, 100_000_000), (200, 200_000_000), (300, 300_000_000)):
        dfact = 0.25 * (step_idx / 100)
        dalgo = 0.02
        w_good.append_metrics(
            step=step_idx,
            tokens_seen=tok,
            elapsed_seconds=float(step_idx),
            metrics={
                "performance/tokens_per_second": 15_600.0,
                "validation/loss": 3.1 - 0.15 * (step_idx / 100),
                "validation/perplexity": math.exp(3.1 - 0.15 * (step_idx / 100)),
                "grmc/loss_fact_full": 2.1,
                "grmc/loss_fact_zero_engram": 2.45,
                "grmc/loss_fact_no_mem": 2.1 + dfact,
                "grmc/loss_fact_swapped_engram": 2.95,
                "grmc/loss_algo_full": 1.80,
                "grmc/loss_algo_zero_engram": 1.81,
                "grmc/loss_algo_no_mem": 1.80 + dalgo,
                "grmc/loss_algo_swapped_engram": 1.83,
                "grmc/acc_fact_full": 0.45 + 0.08 * (step_idx / 100),
                "grmc/acc_algo_full": 0.58 + 0.05 * (step_idx / 100),
                "grmc/delta_fact": dfact,
                "grmc/delta_algo": dalgo,
                "grmc/ssi": dfact - dalgo,
                "grmc/erank_working": 42.0,
                "grmc/erank_working_ratio": 42.0 / 64.0,
                "grmc/erank_memory": 28.0,
                "grmc/erank_memory_ratio": 28.0 / 64.0,
                "grmc/eta_head": 0.58,
                "grmc/eta_bypass": 0.79,
                "grmc/pkm_top1pct_concentration": 0.08,
                "grmc/pkm_dead_slot_fraction": 0.12,
                "grmc/pkm_abstain_rate": 0.31,
                "grmc/fast_weight_norm_ratio": 0.24,
                "grmc/gsnr_trunk": 1.8,
                "grmc/gsnr_pkm": 1.1,
            },
            kind="grmc_probe",
        )
    w_good.finalize()

    # 3) Write collapsed / regressed run (SSI <= 0, erank < 20% D, TPS regressed > 10%)
    w_bad = PaperLedgerWriter(
        PaperLedgerConfig(
            enabled=True,
            experiment_id=exp_id,
            ledger_root=ledger_root,
            ablation_tier="collapsed_ablation",
        ),
        run_id="run-03-hybrid-bad",
        config=hybrid_cfg,
    )
    w_bad.append_metrics(
        step=200,
        tokens_seen=200_000_000,
        elapsed_seconds=200.0,
        metrics={
            "performance/tokens_per_second": 12_000.0,
            "validation/loss": 3.8,
            "grmc/delta_fact": -0.05,
            "grmc/delta_algo": 0.10,
            "grmc/ssi": -0.15,
            "grmc/erank_working": 8.0,
            "grmc/erank_working_ratio": 8.0 / 64.0,
            "grmc/eta_head": 0.35,
        },
        kind="grmc_probe",
    )
    w_bad.finalize()

    # Verify tampering with run_manifest.json is rejected
    tampered = w_bad.run_dir / "tampered_manifest.json"
    bad_json = json.loads(w_bad.manifest_path.read_text(encoding="utf-8"))
    bad_json["seed"] = 999999
    tampered.write_text(json.dumps(bad_json), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 seal"):
        read_paper_manifest(tampered)
    tampered.unlink()

    # Evaluate Successive Halving / Early-Stop Advisor (unattested vs corpus-attested SSI)
    loaded = load_experiment_runs(exp_id, ledger_root=ledger_root)
    assert len(loaded) == 3
    summary_unattested = advise_experiment(loaded, baseline_run_id="run-01-dense")
    by_unattested = {r.run_id: r for r in summary_unattested.runs}
    assert {f.code for f in by_unattested["run-03-hybrid-bad"].flags} == {
        "erank_collapse",
        "throughput_regression",
    }

    summary = advise_experiment(
        loaded, baseline_run_id="run-01-dense", require_ssi=True
    )
    by_run = {r.run_id: r for r in summary.runs}
    assert by_run["run-01-dense"].verdict == "CONTINUE"
    assert by_run["run-02-hybrid-good"].verdict == "CONTINUE"
    assert by_run["run-03-hybrid-bad"].verdict == "EARLY_STOP"
    bad_codes = {f.code for f in by_run["run-03-hybrid-bad"].flags}
    assert bad_codes == {
        "ssi_non_positive",
        "erank_collapse",
        "throughput_regression",
    }

    # Verify parent_run_id ledger lineage stitching (#830)
    w_seg1 = PaperLedgerWriter(
        PaperLedgerConfig(
            enabled=True,
            experiment_id=exp_id,
            ledger_root=ledger_root,
            ablation_tier="resumed_chain",
        ),
        run_id="run-04a-seg1",
        config=hybrid_cfg,
    )
    w_seg1.append_metrics(
        step=100,
        tokens_seen=100_000_000,
        elapsed_seconds=100.0,
        metrics={"performance/tokens_per_second": 15_500.0, "grmc/ssi": 0.12},
        kind="grmc_probe",
    )
    w_seg1.finalize()

    w_seg2 = PaperLedgerWriter(
        PaperLedgerConfig(
            enabled=True,
            experiment_id=exp_id,
            ledger_root=ledger_root,
            ablation_tier="resumed_chain",
        ),
        run_id="run-04b-seg2",
        parent_run_id="run-04a-seg1",
        config=hybrid_cfg,
    )
    w_seg2.append_metrics(
        step=200,
        tokens_seen=200_000_000,
        elapsed_seconds=200.0,
        metrics={"performance/tokens_per_second": 15_500.0, "grmc/ssi": 0.35},
        kind="grmc_probe",
    )
    w_seg2.finalize()

    stitched = load_experiment_runs(
        exp_id, ledger_root=ledger_root, stitch_resumed=True
    )
    raw_runs = load_experiment_runs(
        exp_id, ledger_root=ledger_root, stitch_resumed=False
    )
    assert len(raw_runs) == 5
    assert len(stitched) == 4
    stitched_by_id = {r.manifest.run_id: r for r in stitched}
    assert "run-04a-seg1" not in stitched_by_id
    assert [ev["step"] for ev in stitched_by_id["run-04b-seg2"].events] == [100, 200]

    # Generate all 4 vector PDF + SVG paper figures and Markdown/LaTeX tables
    out_figs = tmp_path / "paper_figures"
    artifacts = generate_paper_artifacts(loaded, out_figs)
    assert len(artifacts["figures"]) == 8  # 4 PDF + 4 SVG
    for fig_path_str in artifacts["figures"]:
        fp = Path(fig_path_str)
        assert fp.is_file() and fp.stat().st_size > 500
        if fp.suffix == ".pdf":
            assert fp.read_bytes().startswith(b"%PDF-")
        else:
            assert "<svg" in fp.read_text(encoding="utf-8")
    md_text = (out_figs / "summary_table.md").read_text(encoding="utf-8")
    tex_text = (out_figs / "summary_table.tex").read_text(encoding="utf-8")
    assert "run-02-hybrid-good" in md_text and "EARLY_STOP" in md_text
    assert "\\toprule" in tex_text and "\\eta_{\\text{head}}" in tex_text

    # Verify CLI parser wiring (`klab grmc advise` and `klab grmc plots`)
    parser = build_parser(tmp_path / "work")
    parsed_adv = parser.parse_args(
        ["grmc", "advise", "--exp", exp_id, "--ledger-root", str(ledger_root), "--json"]
    )
    assert parsed_adv.grmc_command == "advise"

    # Verify Dashboard GRMC figures & Iso-FLOP extraction build cleanly from DashboardSnapshot
    rec = RunRecord(
        run_id="run-02-hybrid-good",
        name="darkmatter-hybrid",
        status="running",
        parent_run_id=None,
        updated_at="2026-12-02T00:05:00Z",
        config=hybrid_cfg.model_dump(mode="json"),
        metadata={"iso_flops": iso_hybrid.model_dump(mode="json")},
        purpose="training",
        created_at="2026-12-02T00:00:00Z",
    )
    metric_rows = [
        {
            "run_id": "run-02-hybrid-good",
            "step": ev["step"],
            "tokens_seen": ev["tokens_seen"],
            "wall_time": ev["elapsed_seconds"],
            "name": k,
            "value": v,
        }
        for ev in loaded[1].events
        for k, v in ev["metrics"].items()
    ]
    snap = DashboardSnapshot(
        runs=(rec,),
        metrics=tuple(metric_rows),
        events=(),
        runtime_progress=(),
        stages=(),
        checkpoints=(),
        manifests={},
    )
    assert _iso_flops_dict(rec) is not None
    pareto_fig = _pareto_figure(
        snap, ["run-02-hybrid-good"], {"run-02-hybrid-good": rec}
    )
    assert pareto_fig is not None and len(pareto_fig.data) >= 2
    diag_fig = _run_diagnostics_figure(_run_series(snap, "run-02-hybrid-good"))
    assert len(diag_fig.data) >= 6


def test_trainer_end_to_end_grmc_and_paper_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end Trainer run logs grmc/* metrics to ExperimentStore and seals paper ledger."""
    from test_training import config as training_config

    from klab.dashboard.queries import snapshot as read_dashboard_snapshot
    from klab.training.trainer import train

    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    base = training_config(tmp_path)
    ledger_root = tmp_path / "work" / "experiments"
    cfg = base.model_copy(
        update={
            "training": base.training.model_copy(
                update={"max_steps": 3, "max_tokens": 192}
            ),
            "evaluation": base.evaluation.model_copy(
                update={
                    "every_steps": 3,
                    "grmc": GRMCProbeConfig(
                        enabled=True,
                        probe_interval=2,
                        seq_len=32,
                        batch_size=1,
                        gsnr_sketch_dim=128,
                        gsnr_microbatches=2,
                    ),
                }
            ),
            "checkpoint": base.checkpoint.model_copy(update={"every_steps": 3}),
            "logging": base.logging.model_copy(
                update={
                    "paper_ledger": PaperLedgerConfig(
                        enabled=True,
                        experiment_id="e2e-trainer",
                        ledger_root=ledger_root,
                        ablation_tier="smoke",
                    )
                }
            ),
        }
    )
    run_id = train(cfg, run_id="e2e-run-01")
    assert run_id == "e2e-run-01"

    # Verify ExperimentStore contains grmc/* metrics and iso_flops metadata
    dash = read_dashboard_snapshot(cfg.logging.root_dir, (run_id,))
    assert len(dash.runs) == 1
    assert "iso_flops" in dash.runs[0].metadata
    logged_names = {str(m["name"]) for m in dash.metrics}
    assert "grmc/ssi" in logged_names
    assert "grmc/erank_working" in logged_names
    assert "grmc/eta_head" in logged_names
    assert "grmc/gsnr_trunk" in logged_names

    # Verify sealed paper ledger, Parquet output, and telemetry sidecar from Trainer
    loaded = load_experiment_runs("e2e-trainer", ledger_root=ledger_root)
    assert len(loaded) == 1
    assert loaded[0].manifest.completed_steps == 3
    assert loaded[0].manifest.terminal_status == "completed"
    assert (loaded[0].run_dir / "metrics.parquet").is_file()
    assert (
        cfg.logging.root_dir / run_id / "telemetry" / "grmc_slot_tracker_00000003.pt"
    ).is_file()


def test_sharded_zero2_darkmatter_grmc_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2-rank sharded zero2 DarkMatter run executes GRMC probes in lockstep and resumes."""
    import tempfile

    from test_training import config as training_config

    from klab.config.models import RunConfig
    from klab.dashboard.queries import snapshot as read_dashboard_snapshot
    from klab.training.trainer import train

    with tempfile.TemporaryDirectory(prefix="klab-") as short_work_str:
        short_work = Path(short_work_str)
        monkeypatch.setenv("KLAB_WORK_DIR", str(short_work))
        base = training_config(tmp_path)
        ledger_root = tmp_path / "work" / "experiments_sharded"
        nvme_dir = tmp_path / "work" / "tiered_engram"
        raw = base.model_dump(mode="python")
        raw["model"].update(
            {
                "hidden_dim": 32,
                "num_heads": 4,
                "num_kv_heads": 2,
                "num_layers": 2,
                "ffn_dim": 64,
                "layers": [
                    {
                        "blocks": [1],
                        "ffn": {
                            "kind": "ultramem_v2",
                            "params": {
                                "num_heads": 2,
                                "num_subkeys": 8,
                                "key_dim": 8,
                                "value_dim": 32,
                                "top_m": 2,
                                "top_k": 2,
                                "tucker_rank": 2,
                                "operator_mode": "fast_weight",
                                "operator_rank": 4,
                                "abstain_gate": True,
                            },
                        },
                    }
                ],
                "subspace_bus": {"enabled": True, "memory_fraction": 0.25},
                "trunk_loop": {"num_loops": 2, "local_window_size": 8},
                "pointer_head": {
                    "enabled": True,
                    "proj_dim": 16,
                    "max_window": 16,
                    "query_block_size": 16,
                },
                "memory": "ngram",
                "memory_table_size": 127,
                "memory_dim": 16,
                "memory_ngram_size": 3,
                "memory_ngram_orders": (2, 3),
                "memory_hash_heads": 1,
                "memory_table_sizes": (127, 131),
                "memory_storage": "tiered_nvme",
                "memory_nvme_dir": nvme_dir,
                "memory_hot_cache_gib": 0.01,
                "memory_io_mode": "madvise",
            }
        )
        raw["runtime"].update(
            {
                "secondary_device_indices": (0,),
                "parallel": {"mode": "zero2"},
            }
        )
        raw["training"].update(
            {
                "micro_batch_size": 1,
                "gradient_accumulation": 2,
                "max_steps": 4,
                "max_tokens": 1024,
                "gradient_routing": {"enabled": True, "mode": "online_ngram"},
            }
        )
        raw["evaluation"].update(
            {
                "every_steps": 2,
                "grmc": {
                    "enabled": True,
                    "probe_interval": 2,
                    "seq_len": 16,
                    "batch_size": 1,
                    "gsnr_sketch_dim": 64,
                    "gsnr_microbatches": 2,
                },
            }
        )
        raw["optimizer"]["warmup_steps"] = 1
        raw["checkpoint"]["every_steps"] = 2
        raw["logging"]["paper_ledger"] = {
            "enabled": True,
            "experiment_id": "sharded-zero2-e2e",
            "ledger_root": ledger_root,
            "ablation_tier": "A4_darkmatter_full",
        }
        cfg = RunConfig.model_validate(raw)

        run1 = train(cfg, run_id="sharded-seg1", stop_after_step=2)
        ckpt_dir = next(
            (cfg.logging.root_dir / run1 / "checkpoints").glob("step_00000002_*")
        )
        slot_pt = (
            cfg.logging.root_dir / run1 / "telemetry" / "grmc_slot_tracker_00000002.pt"
        )
        assert slot_pt.is_file()

        cfg_resumed = cfg.model_copy(
            update={
                "model": cfg.model.model_copy(
                    update={"memory_nvme_dir": tmp_path / "work" / "tiered_engram_r2"}
                ),
            }
        )
        run2 = train(cfg_resumed, resume=ckpt_dir, run_id="sharded-seg2")
        dash = read_dashboard_snapshot(cfg.logging.root_dir, (run2,))
        logged_names = {str(m["name"]) for m in dash.metrics}
        assert "grmc/ssi" in logged_names
        assert "grmc/pkm_abstain_rate" in logged_names
        assert "grmc/gsnr_pkm" in logged_names
        assert "grmc/eta_bypass" in logged_names

        stitched = load_experiment_runs(
            "sharded-zero2-e2e", ledger_root=ledger_root, stitch_resumed=True
        )
        assert len(stitched) == 1
        assert stitched[0].manifest.completed_steps == 4
        manifest = stitched[0].manifest
        assert manifest.terminal_status == "completed"
        segments = load_experiment_runs(
            "sharded-zero2-e2e", ledger_root=ledger_root, stitch_resumed=False
        )
        assert {r.manifest.run_id: r.manifest.terminal_status for r in segments} == {
            run1: "interrupted",
            run2: "completed",
        }
        assert manifest.continuation_kind == "RESUMED"
        assert manifest.parent_run_id == "sharded-seg1"
        assert manifest.resume_from_step == 2
        assert manifest.resume_from_tokens == 64
