"""Compare the native Shared-KV local seam against grouped tiled SDPA."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from klab.config.darkmatter import TrunkLoopConfig
from klab.model.darkmatter import SharedKVLoopAdapter


def grouped_sdpa(query, key, value, window, tile_group):
    """Run the same local tiles together, not a dense sequence-square mask."""
    batch, heads, length, width = query.shape
    gqa = heads != key.shape[1]
    if length <= window:
        return F.scaled_dot_product_attention(
            query, key, value, is_causal=True, enable_gqa=gqa
        )

    tile = max(window, 128)
    qo = torch.arange(tile, device=query.device)
    ko = torch.arange(-window + 1, tile, device=query.device)
    pieces = []
    for offset in range(0, length, tile * tile_group):
        starts = torch.arange(
            offset, min(length, offset + tile * tile_group), tile, device=query.device
        )
        qp = starts[:, None] + qo
        kp = starts[:, None] + ko
        allowed = (
            (qp[:, :, None] >= kp[:, None, :])
            & (qp[:, :, None] - kp[:, None, :] < window)
            & ((kp[:, None, :] >= 0) & (kp[:, None, :] < length))
        )

        def gather(tensor, pos):
            pulled = tensor[:, :, pos.clamp(0, length - 1), :]
            return pulled.transpose(1, 2).flatten(0, 1).contiguous()

        out = F.scaled_dot_product_attention(
            gather(query, qp),
            gather(key, kp),
            gather(value, kp),
            attn_mask=allowed.repeat(batch, 1, 1)[:, None],
            enable_gqa=gqa,
        )
        pieces.append(
            out.reshape(batch, len(starts), heads, tile, width)
            .transpose(1, 2)
            .flatten(2, 3)
        )
    return torch.cat(pieces, dim=2)[:, :, :length]


def compare(a, b, atol, rtol, relative_l2_limit):
    a, b = a.float(), b.float()
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return {
            "finite": False,
            "passed": False,
            "max_abs": None,
            "relative_l2": None,
            "mismatched": None,
            "elements": a.numel(),
        }
    diff = (a - b).abs()
    tolerance = atol + rtol * a.abs()
    relative_l2 = (diff.norm() / a.norm().clamp_min(1e-30)).item()
    mismatched = int((diff > tolerance).sum())
    return {
        "finite": True,
        "passed": mismatched == 0 and relative_l2 <= relative_l2_limit,
        "max_abs": diff.max().item(),
        "relative_l2": relative_l2,
        "mismatched": mismatched,
        "elements": a.numel(),
    }


def parity_limits(dtype):
    # Allow backend rounding beyond CPU smoke while rejecting missing gradient signal.
    return (5e-5, 1e-3, 1e-3) if dtype == torch.float32 else (4e-3, 4e-2, 1e-2)


def zero_gradient_control(dtype):
    atol, rtol, relative_l2_limit = parity_limits(dtype)
    # Every element is small enough that the absolute tolerance alone accepts zero.
    gradient = torch.full((128,), atol / 4, dtype=dtype, device="cpu")
    return compare(gradient, torch.zeros_like(gradient), atol, rtol, relative_l2_limit)


def trial(fn, inputs, cotangent):
    out = fn(*inputs)
    grads = torch.autograd.grad(out, inputs, grad_outputs=cotangent)
    return (out.detach(), *grads)


def sync_api(device):
    if device.type in ("xpu", "cuda"):
        module = getattr(torch, device.type)
        return (
            lambda: module.synchronize(device),
            lambda: module.reset_peak_memory_stats(device),
            lambda: module.max_memory_allocated(device),
            lambda: module.memory_allocated(device),
        )
    return (lambda: None,) * 4


def benchmark(args, cfg, length):
    m, dev = cfg["model"], torch.device(args.device)
    heads = 4 if args.smoke else m["num_heads"]
    kv = 2 if args.smoke else m["num_kv_heads"]
    width = 16 if args.smoke else m["hidden_dim"] // heads
    loop = TrunkLoopConfig(**m["trunk_loop"])
    window = loop.local_window_size
    native = SharedKVLoopAdapter(heads * width, heads, kv, loop)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.precision]
    rng = torch.Generator(device="cpu").manual_seed(args.seed)

    def make(n):
        return (
            torch.randn(args.batch, n, length, width, generator=rng)
            .to(device=dev, dtype=dtype)
            .requires_grad_(True)
        )

    inputs = (make(heads), make(kv), make(kv))
    objective = make(heads).detach() / math.sqrt(args.batch * heads * length * width)
    sync, reset_peak, peak, allocated = sync_api(dev)

    def grouped(q, k, v):
        return grouped_sdpa(q, k, v, window, args.tile_group)

    variants = {"native": native._local_sliding_sdpa, "grouped": grouped}
    timings, outputs = {}, {}
    atol, rtol, relative_l2_limit = parity_limits(dtype)
    items = list(variants.items())
    if args.reverse:
        items.reverse()
    for name, fn in items:
        from torch._dynamo import reset
        from torch._dynamo.utils import counters

        reset()
        counters.clear()
        run = (
            fn
            if args.compile == "off"
            else torch.compile(fn, backend=args.compile, dynamic=False)
        )
        arm = name
        try:
            sync()
            warm_start = time.perf_counter()
            for _ in range(args.warmup):
                trial(run, inputs, objective)
            sync()
            warm_elapsed = time.perf_counter() - warm_start
            breaks = dict(counters["graph_break"]) if args.compile != "off" else None
            baseline = allocated()
            reset_peak()
            measurements = []
            for _ in range(args.steps):
                sync()
                started = time.perf_counter()
                trial(run, inputs, objective)
                sync()
                measurements.append(time.perf_counter() - started)
            time_median = statistics.median(measurements)
            peak_memory = peak()
            outputs[arm] = tuple(t.cpu() for t in trial(run, inputs, objective))
            raw = dict(counters["graph_break"]) if args.compile != "off" else None
            timings[arm] = {
                "status": "measured",
                "warmup_seconds": warm_elapsed,
                "peak_allocated_bytes": peak_memory,
                "start_allocated_bytes": baseline,
                "peak_increment_bytes": (
                    None if peak_memory is None else peak_memory - baseline
                ),
                "graph_breaks_after_warmup": breaks,
                "graph_breaks_total": raw,
                "sampled_step_seconds": measurements,
                "median_step_seconds": time_median,
                "query_positions_per_second": args.batch * length / time_median,
            }
        except (RuntimeError, NotImplementedError) as exc:
            timings[arm] = {
                "status": "unavailable",
                "error": f"{type(exc).__name__}: {exc}",
            }
    parity = None
    if set(outputs) == set(variants):
        parity = {
            name: compare(a, b, atol, rtol, relative_l2_limit)
            for name, a, b in zip(
                ("output", "dq", "dk", "dv"),
                outputs["native"],
                outputs["grouped"],
                strict=True,
            )
        }
    return {
        "length": length,
        "batch": args.batch,
        "heads": heads,
        "kv_heads": kv,
        "width": width,
        "window": window,
        "timings": timings,
        "parity": parity,
        "atol": atol,
        "rtol": rtol,
        "relative_l2_limit": relative_l2_limit,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--compile", choices=("off", "eager", "inductor"), default="off")
    p.add_argument("--length", nargs="+", type=int, default=[4096, 32768])
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--tile-group", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--reverse", action="store_true", help="Measure grouped arm first")
    args = p.parse_args()
    if min(args.batch, args.tile_group, args.warmup, args.steps, *args.length) < 1:
        p.error("dimensions, warmup and measurements must be positive")
    if args.smoke and (args.device != "cpu" or max(args.length) > 1024):
        p.error("CPU smoke requires explicit lengths <=1024")
    raw = args.recipe.read_bytes()
    cfg = yaml.safe_load(raw)
    if cfg["model"]["trunk_loop"]["num_loops"] < 2:
        p.error("recipe does not exercise Shared-KV local attention")
    dtype = torch.float32 if args.precision == "fp32" else torch.bfloat16
    control = zero_gradient_control(dtype)
    control_rejected = (
        control["finite"] and control["mismatched"] == 0 and not control["passed"]
    )
    results = [benchmark(args, cfg, length) for length in args.length]
    passed = control_rejected and all(
        r["parity"] is not None and all(v["passed"] for v in r["parity"].values())
        for r in results
    )
    receipt = {
        "schema_version": 2,
        "scope": "Shared-KV local attention forward + backward only; no optimizer or global attention",
        "objective": "fixed seeded linear cotangent on local attention output",
        "recipe": cfg["name"],
        "recipe_sha256": hashlib.sha256(raw).hexdigest(),
        "model_lab_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
        "torch_git_revision": torch.version.git_version,
        "cuda_version": torch.version.cuda,
        "hip_version": torch.version.hip,
        "os": platform.platform(),
        "device": (
            str(args.device)
            if args.device == "cpu"
            else getattr(torch, torch.device(args.device).type).get_device_name(
                args.device
            )
        ),
        "requested_device": args.device,
        "precision": args.precision,
        "compile_backend": args.compile,
        "smoke": args.smoke,
        "seed": args.seed,
        "tile_group": args.tile_group,
        "warmup": args.warmup,
        "measurement_order": "grouped-first" if args.reverse else "native-first",
        "now_wall_unix": time.time(),
        "zero_gradient_negative_control": {**control, "rejected": control_rejected},
        "parity_passed": passed,
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
