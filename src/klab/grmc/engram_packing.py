"""Static Engram weight-table packing and parameter-efficiency diagnostics.

Inspects trained ``TokenNgramMemory`` modules across single-site and dual/multi-depth
models without mutating weights or invalidating ``torch.compile`` graphs. Reports:

- Parameter breakdown (active dense vs Engram tables vs Engram projections vs PKM).
- Per-site and per-stream row L2-norm distribution, near-zero row fraction, and
  Pareto-50/90 energy concentration (minimum fraction of rows holding 50%/90% of
  total squared Frobenius energy).
- SVD Shannon effective rank of each table's ``value_dim`` subspace and of the
  site's ``output`` projection matrix (measuring rank utilization).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


def _effective_rank_from_eigenvalues(evals: Tensor) -> float:
    positive = evals.clamp_min(1e-12)
    total = float(positive.sum().item())
    if total <= 0.0:
        return 0.0
    probs = positive / total
    entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
    return float(torch.exp(torch.tensor(entropy)).item())


def _matrix_effective_rank(weight: Tensor) -> float:
    w = weight.detach().float()
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        return 0.0
    if w.shape[0] >= w.shape[1]:
        gram = w.T @ w
    else:
        gram = w @ w.T
    evals = torch.linalg.eigvalsh(gram.cpu())
    return _effective_rank_from_eigenvalues(evals)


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

    site_reports: list[dict[str, Any]] = []
    for name, block_index, mod in _iter_engram_sites(model):
        tables = [mod.table, *getattr(mod, "extra_tables", ())]
        ngram_orders = tuple(int(o) for o in getattr(mod, "ngram_orders", (2,)))
        hash_heads = int(getattr(mod, "hash_heads", 1))
        value_dim = int(getattr(mod, "value_dim", tables[0].weight.shape[1]))
        port_key = str(getattr(mod, "port_key", name))

        stream_reports: list[dict[str, Any]] = []
        site_table_params = 0
        for s_idx, tbl in enumerate(tables):
            w = tbl.weight.detach().float()
            rows, dim = int(w.shape[0]), int(w.shape[1])
            site_table_params += rows * dim
            norms = w.norm(dim=-1)
            energy = norms.pow(2)
            total_energy = float(energy.sum().item())
            if total_energy > 0.0:
                sorted_e, _ = torch.sort(energy, descending=True)
                cum = torch.cumsum(sorted_e, dim=0) / total_energy
                p50_frac = float((cum < 0.50).sum().item() + 1) / rows
                p90_frac = float((cum < 0.90).sum().item() + 1) / rows
            else:
                p50_frac = 0.0
                p90_frac = 0.0
            qs = torch.quantile(
                norms, torch.tensor([0.10, 0.50, 0.90, 0.99], device=norms.device)
            ).tolist()
            erank = _matrix_effective_rank(w)
            order = ngram_orders[
                min(s_idx // max(1, hash_heads), len(ngram_orders) - 1)
            ]
            stream_reports.append(
                {
                    "stream": s_idx,
                    "ngram_order": order,
                    "configured_rows": rows,
                    "value_dim": dim,
                    "row_norm_mean": float(norms.mean().item()),
                    "row_norm_std": float(norms.std().item()) if rows > 1 else 0.0,
                    "row_norm_p10": float(qs[0]),
                    "row_norm_p50": float(qs[1]),
                    "row_norm_p90": float(qs[2]),
                    "row_norm_p99": float(qs[3]),
                    "row_norm_max": float(norms.max().item()),
                    "near_zero_row_fraction": float(
                        (norms < 1e-3).float().mean().item()
                    ),
                    "pareto_50_row_fraction": p50_frac,
                    "pareto_90_row_fraction": p90_frac,
                    "value_effective_rank": erank,
                    "value_dim_utilization": erank / dim if dim > 0 else 0.0,
                }
            )

        out_weight = mod.output.weight.detach().float()
        out_min_dim = min(int(out_weight.shape[0]), int(out_weight.shape[1]))
        out_erank = _matrix_effective_rank(out_weight)
        site_total_params = sum(int(p.numel()) for p in mod.parameters())
        site_proj_params = site_total_params - site_table_params

        site_reports.append(
            {
                "site": name,
                "port": port_key,
                "block_index": block_index,
                "ngram_orders": list(ngram_orders),
                "hash_heads": hash_heads,
                "value_dim": value_dim,
                "table_params": site_table_params,
                "proj_params": site_proj_params,
                "output_proj_shape": [
                    int(out_weight.shape[0]),
                    int(out_weight.shape[1]),
                ],
                "output_proj_effective_rank": out_erank,
                "output_proj_rank_utilization": (
                    out_erank / out_min_dim if out_min_dim > 0 else 0.0
                ),
                "mean_pareto_90_row_fraction": (
                    sum(s["pareto_90_row_fraction"] for s in stream_reports)
                    / len(stream_reports)
                    if stream_reports
                    else 0.0
                ),
                "mean_value_dim_utilization": (
                    sum(s["value_dim_utilization"] for s in stream_reports)
                    / len(stream_reports)
                    if stream_reports
                    else 0.0
                ),
                "streams": stream_reports,
            }
        )

    return {
        "format": "klab-engram-packing-v1",
        "params": {
            "total": total_params,
            "active_estimate": active_params,
            "engram_tables": engram_table_params,
            "engram_projections": engram_proj_params,
            "pkm_sparse": pkm_params,
        },
        "site_count": len(site_reports),
        "sites": site_reports,
    }


__all__ = ["analyze_engram_packing"]
