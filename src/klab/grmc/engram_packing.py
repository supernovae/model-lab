"""Static Engram weight-table packing and parameter-efficiency diagnostics.

Inspects trained ``TokenNgramMemory`` modules across single-site and dual/multi-depth
models without mutating weights or invalidating ``torch.compile`` graphs. Reports:

- Parameter breakdown (active dense vs Engram tables vs Engram projections vs PKM).
- Per-site and per-stream row L2-norm distribution, near-zero row fraction, and
  Pareto-50/90 energy concentration (minimum fraction of rows holding 50%/90% of
  total squared Frobenius energy).
- Roy & Vetterli SVD Shannon effective rank (``exp(-sum(p_i * log(p_i)))`` over
  normalized singular values ``sigma_i = sqrt(lambda_i)``) of each table's
  ``value_dim`` subspace and of the site's ``output`` projection matrix,
  returning ``0.0`` for zero matrices.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

_TABLE_CHUNK_ROWS = 65_536


def _effective_rank_from_gram_eigenvalues(evals: Tensor) -> float:
    """Compute Roy & Vetterli SVD Shannon effective rank from Gram eigenvalues."""
    singular_values = torch.sqrt(evals.detach().float().clamp_min(0.0))
    total = float(singular_values.sum().item())
    if total <= 1e-12:
        return 0.0
    nz = singular_values[singular_values > 0.0]
    probs = nz / total
    entropy = float(-(probs * probs.log()).sum().item())
    return float(torch.exp(torch.tensor(entropy)).item())


def _matrix_effective_rank(weight: Tensor) -> float:
    w = weight.detach()
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        return 0.0
    rows, cols = int(w.shape[0]), int(w.shape[1])
    if rows >= cols:
        gram = torch.zeros((cols, cols), dtype=torch.float32)
        for start in range(0, rows, _TABLE_CHUNK_ROWS):
            chunk = w[start : start + _TABLE_CHUNK_ROWS].to(
                device="cpu", dtype=torch.float32
            )
            gram.add_(chunk.T @ chunk)
    else:
        w_cpu = w.to(device="cpu", dtype=torch.float32)
        gram = w_cpu @ w_cpu.T
    evals = torch.linalg.eigvalsh(gram)
    return _effective_rank_from_gram_eigenvalues(evals)


def _sorted_quantile(sorted_vals: Tensor, q: float) -> float:
    """Exact linear-interpolated quantile on a 1-D sorted CPU tensor (safe >2**24 rows)."""
    n = int(sorted_vals.numel())
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0].item())
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    v_lo = float(sorted_vals[lo].item())
    v_hi = float(sorted_vals[hi].item())
    return v_lo + frac * (v_hi - v_lo)


def _analyze_table_weight(weight: Tensor) -> dict[str, Any]:
    """Chunked CPU analysis of one Engram embedding table without VRAM FP32 spikes."""
    rows, dim = int(weight.shape[0]), int(weight.shape[1])
    norms = torch.empty((rows,), dtype=torch.float32)
    gram = torch.zeros((dim, dim), dtype=torch.float32)
    for start in range(0, rows, _TABLE_CHUNK_ROWS):
        end = min(start + _TABLE_CHUNK_ROWS, rows)
        chunk = weight[start:end].detach().to(device="cpu", dtype=torch.float32)
        norms[start:end] = chunk.norm(dim=-1)
        gram.add_(chunk.T @ chunk)

    sorted_norms, _ = torch.sort(norms)
    energy_desc = sorted_norms.flip(0).pow(2)
    total_energy = float(energy_desc.sum().item())
    if total_energy > 0.0:
        cum = torch.cumsum(energy_desc, dim=0) / total_energy
        p50_frac = float((cum < 0.50).sum().item() + 1) / rows
        p90_frac = float((cum < 0.90).sum().item() + 1) / rows
    else:
        p50_frac = 0.0
        p90_frac = 0.0

    erank = _effective_rank_from_gram_eigenvalues(torch.linalg.eigvalsh(gram))
    return {
        "configured_rows": rows,
        "value_dim": dim,
        "row_norm_mean": float(norms.mean().item()) if rows > 0 else 0.0,
        "row_norm_std": float(norms.std().item()) if rows > 1 else 0.0,
        "row_norm_p10": _sorted_quantile(sorted_norms, 0.10),
        "row_norm_p50": _sorted_quantile(sorted_norms, 0.50),
        "row_norm_p90": _sorted_quantile(sorted_norms, 0.90),
        "row_norm_p99": _sorted_quantile(sorted_norms, 0.99),
        "row_norm_max": float(sorted_norms[-1].item()) if rows > 0 else 0.0,
        "near_zero_row_fraction": (
            float((norms < 1e-3).float().mean().item()) if rows > 0 else 0.0
        ),
        "pareto_50_row_fraction": p50_frac,
        "pareto_90_row_fraction": p90_frac,
        "value_effective_rank": erank,
        "value_dim_utilization": erank / dim if dim > 0 else 0.0,
    }


def _iter_engram_sites(model: nn.Module) -> list[tuple[str, int | None, nn.Module]]:
    """Return ``(name, block_index, module)`` for every TokenNgramMemory site."""
    cfg = getattr(model, "config", None)
    block_sites = (
        tuple(getattr(cfg, "memory_block_sites", ())) if cfg is not None else ()
    )
    sites: list[tuple[str, int | None, nn.Module]] = []
    primary = getattr(model, "memory", None)
    if primary is not None and type(primary).__name__ == "TokenNgramMemory":
        primary_block = (
            int(block_sites[0])
            if block_sites
            else getattr(cfg, "memory_block_index", None)
        )
        sites.append(("memory", primary_block, primary))
    extras = getattr(model, "extra_memories", None)
    if isinstance(extras, nn.ModuleDict):
        for key, mod in extras.items():
            if type(mod).__name__ == "TokenNgramMemory":
                try:
                    blk_idx: int | None = int(key)
                except ValueError:
                    blk_idx = None
                sites.append((f"extra_memories.{key}", blk_idx, mod))
    if not sites:
        for name, mod in model.named_modules():
            if type(mod).__name__ == "TokenNgramMemory":
                sites.append((name, None, mod))
    return sites


@torch.no_grad()
def analyze_engram_packing(model: nn.Module) -> dict[str, Any]:
    """Compute parameter breakdown and static packing diagnostics for all Engram sites."""
    total_params = 0
    engram_table_params = 0
    engram_proj_params = 0
    pkm_params = 0

    engram_mod_names: set[str] = set()
    pkm_mod_names: set[str] = set()
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if cls_name in {"TokenNgramMemory", "ByteNgramMemory"}:
            engram_mod_names.add(name)
        elif cls_name == "UltraMemV2FFN":
            pkm_mod_names.add(name)

    for pname, param in model.named_parameters():
        numel = int(param.numel())
        total_params += numel
        in_engram = any(
            pname == m or pname.startswith(f"{m}.") for m in engram_mod_names
        )
        if in_engram:
            if ".table." in f".{pname}." or ".extra_tables." in f".{pname}.":
                engram_table_params += numel
            else:
                engram_proj_params += numel
            continue
        in_pkm = any(pname == m or pname.startswith(f"{m}.") for m in pkm_mod_names)
        if in_pkm and any(
            token in pname for token in ("values", "subkey", "tucker", "mem_", "key_")
        ):
            pkm_params += numel

    active_params = total_params - engram_table_params - pkm_params
    tiered_nvme_table_params = 0

    site_reports: list[dict[str, Any]] = []
    for name, block_index, mod in _iter_engram_sites(model):
        raw_tables = [getattr(mod, "table", None), *getattr(mod, "extra_tables", ())]
        tables = [
            tbl
            for tbl in raw_tables
            if tbl is not None and getattr(tbl, "weight", None) is not None
        ]
        is_tiered = bool(getattr(mod, "tiered_nvme", False)) or not tables
        ngram_orders = tuple(int(o) for o in getattr(mod, "ngram_orders", (2,)))
        hash_heads = int(getattr(mod, "hash_heads", 1))
        value_dim = int(
            getattr(
                mod,
                "value_dim",
                int(tables[0].weight.shape[1]) if tables else 0,
            )
        )
        port_key = str(getattr(mod, "port_key", name))

        stream_reports: list[dict[str, Any]] = []
        site_table_params = 0
        if tables:
            for s_idx, tbl in enumerate(tables):
                stats = _analyze_table_weight(tbl.weight)
                site_table_params += stats["configured_rows"] * stats["value_dim"]
                order = ngram_orders[
                    min(s_idx // max(1, hash_heads), len(ngram_orders) - 1)
                ]
                stream_reports.append(
                    {
                        "stream": s_idx,
                        "ngram_order": order,
                        **stats,
                    }
                )
        else:
            configured_sizes = tuple(int(sz) for sz in getattr(mod, "table_sizes", ()))
            site_table_params = sum(sz * value_dim for sz in configured_sizes)
            tiered_nvme_table_params += site_table_params

        out_mod = getattr(mod, "output", None)
        out_weight = getattr(out_mod, "weight", None)
        if isinstance(out_weight, Tensor):
            out_min_dim = min(int(out_weight.shape[0]), int(out_weight.shape[1]))
            out_erank = _matrix_effective_rank(out_weight)
            out_shape = [int(out_weight.shape[0]), int(out_weight.shape[1])]
        else:
            out_min_dim = 0
            out_erank = 0.0
            out_shape = [0, 0]

        site_in_memory_params = sum(int(p.numel()) for p in mod.parameters())
        site_proj_params = (
            site_in_memory_params - site_table_params
            if tables
            else site_in_memory_params
        )

        site_reports.append(
            {
                "site": name,
                "port": port_key,
                "block_index": block_index,
                "storage": "tiered_nvme" if is_tiered else "device",
                "table_weights_available": bool(tables),
                "ngram_orders": list(ngram_orders),
                "hash_heads": hash_heads,
                "value_dim": value_dim,
                "table_params": site_table_params,
                "proj_params": site_proj_params,
                "output_proj_shape": out_shape,
                "output_proj_effective_rank": out_erank,
                "output_proj_rank_utilization": (
                    out_erank / out_min_dim if out_min_dim > 0 else 0.0
                ),
                "mean_pareto_90_row_fraction": (
                    sum(s["pareto_90_row_fraction"] for s in stream_reports)
                    / len(stream_reports)
                    if stream_reports
                    else None
                ),
                "mean_value_dim_utilization": (
                    sum(s["value_dim_utilization"] for s in stream_reports)
                    / len(stream_reports)
                    if stream_reports
                    else None
                ),
                "streams": stream_reports,
            }
        )

    return {
        "format": "klab-engram-packing-v1",
        "params": {
            "total": total_params + tiered_nvme_table_params,
            "active_estimate": active_params,
            "engram_tables": engram_table_params + tiered_nvme_table_params,
            "engram_projections": engram_proj_params,
            "pkm_sparse": pkm_params,
        },
        "site_count": len(site_reports),
        "sites": site_reports,
    }


__all__ = ["analyze_engram_packing"]
