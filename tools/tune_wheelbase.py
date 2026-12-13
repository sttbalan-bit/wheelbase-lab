#!/usr/bin/env python3
"""Tune the wheelbase controller and A/B it (with vs without the skid prefetch).

Drives coma-kv's `engine/` directly so we can sweep knobs the coma-kv CLI does not
expose: max_rec_token_equiv (budget), ema_alpha, prefetch_blocks, skid_capacity.
For each setting it runs both arms on the synthetic multi-hop (stall-bound) workload
and reports eta gain and worst-stall reduction of ON vs OFF.

Note: max_rec_token_equiv affects only `budget_violations` (a reporting threshold),
not eta/worst_nrec -- see docs/claude/experiments.md. The real accelerator knobs are
ema_alpha, prefetch_blocks and skid_capacity.

Usage:
  python tools/tune_wheelbase.py                         # default CPU grid
  python tools/tune_wheelbase.py --device cuda           # on a T4
  python tools/tune_wheelbase.py --self-check            # 1 tiny run, verify wiring
"""
import argparse
import itertools
import json
import os
import sys


def _load_coma_kv(path):
    if not os.path.isdir(path):
        sys.exit(f"coma-kv repo not found at {path}; pass --coma-kv <path>")
    sys.path.insert(0, path)
    global torch, build_multihop_workload
    global ComaEngineDecoder, ComaKVWheelbaseProfiler, EntityLinkedSkidBuffer, TieredStaticArena
    import torch  # noqa
    from benchmark_wheelbase_4k_32k import build_multihop_workload  # noqa
    from engine import (  # noqa
        ComaEngineDecoder, ComaKVWheelbaseProfiler, EntityLinkedSkidBuffer, TieredStaticArena,
    )


def run_arm(ctx_len, num_layers, num_kv_heads, num_q_heads, head_dim, block_size,
            num_steps, device, inject_ecc, budget, ema_alpha, prefetch_blocks,
            skid_capacity, use_skid, workload="multihop", rho=0.5):
    total_blocks = ctx_len // block_size
    dtype = torch.float16 if device == "cuda" else torch.float32
    torch.manual_seed(42)
    k_blocks = torch.randn((total_blocks, num_kv_heads, block_size, head_dim), dtype=dtype)
    v_blocks = torch.randn((total_blocks, num_kv_heads, block_size, head_dim), dtype=dtype)

    meta = {"hops": 2}
    if workload == "scaling":
        from workloads import build_scaling_workload
        hot_ids, warm_ids, adjacency, step_schedule, anchor_schedule, anchors, meta = build_scaling_workload(
            total_blocks=total_blocks, num_hot=16, num_steps=num_steps,
            prefetch_blocks=prefetch_blocks, use_skid_buffer=use_skid,
            hops_per_1k_tokens=rho, block_size=block_size,
        )
    else:
        hot_ids, warm_ids, adjacency, step_schedule, anchor_schedule, anchors = build_multihop_workload(
            total_blocks=total_blocks, num_hot=16, num_steps=num_steps,
            prefetch_blocks=prefetch_blocks, use_skid_buffer=use_skid,
        )
    arena = TieredStaticArena(
        num_layers=num_layers, total_blocks=total_blocks, block_size=block_size,
        num_kv_heads=num_kv_heads, head_dim=head_dim, group_size=32,
        max_active_blocks=32, skid_capacity=skid_capacity, enable_rs_ecc=True,
        dtype=dtype, device=device,
    )
    for layer_idx in range(num_layers):
        arena.populate_layer(layer_idx, k_blocks, v_blocks, hot_ids=hot_ids, warm_ids=warm_ids)
        if inject_ecc and anchors:
            arena.inject_cold_bit_flip(layer_idx, anchors[0], byte_offset=3, bit_mask=0x04)

    skid = EntityLinkedSkidBuffer(arena, adjacency=adjacency, prefetch_blocks=prefetch_blocks)
    decoder = ComaEngineDecoder(
        arena=arena, skid_buffer=skid,
        profiler=ComaKVWheelbaseProfiler(max_rec_token_equiv=budget, ema_alpha=ema_alpha,
                                         use_cuda=(device == "cuda")),
        num_q_heads=num_q_heads,
    )
    # warmup on a throwaway profiler to stabilize torch/allocator state
    warm = ComaEngineDecoder(arena=arena, skid_buffer=skid,
                             profiler=ComaKVWheelbaseProfiler(use_cuda=(device == "cuda")),
                             num_q_heads=num_q_heads)
    warm.run_decode_loop(4, [hot_ids] * 4, use_skid_buffer=False)

    decoder.profiler = ComaKVWheelbaseProfiler(max_rec_token_equiv=budget, ema_alpha=ema_alpha,
                                               use_cuda=(device == "cuda"))
    skid.stats.prefetch_scheduled = 0
    skid.stats.prefetch_blocks_staged = 0
    skid.stats.skid_hits = 0
    skid.stats.skid_misses = 0

    summary = decoder.run_decode_loop(
        num_steps=num_steps, step_block_schedule=step_schedule,
        use_skid_buffer=use_skid, anchor_schedule=anchor_schedule,
    )
    arena.close()
    summary["workload_meta"] = meta
    return summary


def sweep(args):
    runs = []
    grid = list(itertools.product(args.budgets, args.emas, args.prefetch, args.skid_caps))
    for i, (budget, ema, pf, cap) in enumerate(grid, 1):
        common = dict(ctx_len=args.ctx, num_layers=args.layers, num_kv_heads=args.kv_heads,
                      num_q_heads=args.q_heads, head_dim=args.head_dim, block_size=args.block_size,
                      num_steps=args.steps, device=args.device, inject_ecc=not args.no_ecc_inject,
                      budget=budget, ema_alpha=ema, prefetch_blocks=pf, skid_capacity=cap,
                      workload=args.workload, rho=args.rho)
        off = run_arm(use_skid=False, **common)
        on = run_arm(use_skid=True, **common)
        e0, e1 = off["decode_efficiency_eta_pct"], on["decode_efficiency_eta_pct"]
        n0, n1 = off["worst_pickup_n_rec_tokens"], on["worst_pickup_n_rec_tokens"]
        hops = off["workload_meta"]["hops"]
        runs.append({
            "hops": hops, "capped": off["workload_meta"].get("capped", False),
            "events_off": off.get("resuscitation_events"), "events_on": on.get("resuscitation_events"),
            "budget": budget, "ema_alpha": ema, "prefetch_blocks": pf, "skid_capacity": cap,
            "eta_off": e0, "eta_on": e1, "eta_gain_x": round(e1 / e0, 3) if e0 else None,
            "worst_nrec_off": n0, "worst_nrec_on": n1,
            "stall_reduction_x": round(n0 / n1, 2) if n1 else float("inf"),
            "budget_violations_on": on.get("budget_violations"),
        })
        print(f"[{i}/{len(grid)}] hops={hops} events {runs[-1]['events_off']}/{runs[-1]['events_on']} "
              f"budget={budget} ema={ema} pf={pf} cap={cap} -> "
              f"eta {e0:.1f}->{e1:.1f} ({runs[-1]['eta_gain_x']}x), "
              f"stall {n0:.2f}->{n1:.2f} ({runs[-1]['stall_reduction_x']}x)")
    assert runs and "eta_gain_x" in runs[0], "sweep produced no usable runs"
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coma-kv", default="e:/coma kv/coma-kv")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--q-heads", type=int, default=12)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--budgets", type=float, nargs="+", default=[1.5])
    ap.add_argument("--emas", type=float, nargs="+", default=[0.05, 0.15, 0.3])
    ap.add_argument("--prefetch", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--skid-caps", type=int, nargs="+", default=[2, 8])
    ap.add_argument("--no-ecc-inject", action="store_true")
    ap.add_argument("--workload", default="multihop", choices=["multihop", "scaling"],
                    help="multihop: fixed 2 hops (coma-kv); scaling: hops grow with context")
    ap.add_argument("--rho", type=float, default=0.5,
                    help="scaling workload: hops per 1K tokens")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--out", default="results/tune_wheelbase_cpu.json")
    args = ap.parse_args()

    _load_coma_kv(args.coma_kv)

    if args.self_check:
        args.ctx, args.layers, args.steps = 2048, 2, 24
        args.budgets, args.emas, args.prefetch, args.skid_caps = [1.5], [0.15], [2], [8]
        runs = sweep(args)
        print("self-check ok:", runs[0])
        return

    runs = sweep(args)
    best = max(runs, key=lambda r: (r["eta_gain_x"] or 0))
    out = {
        "harness": "tune_wheelbase",
        "config": {k: getattr(args, k) for k in
                   ("device", "ctx", "layers", "steps", "kv_heads", "q_heads",
                    "head_dim", "block_size", "budgets", "emas", "prefetch", "skid_caps",
                    "workload", "rho")},
        "note": ("max_rec_token_equiv affects only budget_violations (reporting threshold), "
                 "not eta/worst_nrec. Real knobs: ema_alpha, prefetch_blocks, skid_capacity."),
        "runs": runs,
        "best_by_eta_gain": best,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nBEST eta gain: {best['eta_gain_x']}x at ema={best['ema_alpha']} "
          f"pf={best['prefetch_blocks']} cap={best['skid_capacity']}")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
