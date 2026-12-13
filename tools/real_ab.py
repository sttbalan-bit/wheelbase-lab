#!/usr/bin/env python3
"""Real-model long-context A/B: wheelbase (skid prefetch) ON vs OFF, by wall clock.

Design: docs/claude/real-model-ab.md. For each (ctx, salience_ratio) cell:
  R = fp16 DynamicCache (reference), A = tiered sparse skid OFF, B = tiered sparse skid ON
  (shipped neighbour prefetch), C = skid ON with the margin next-block predictor
  (tools/predictors.py; --margin 0 skips it).
Same prefill, same fixed continuation fed one token at a time (teacher-forced), so all
arms process identical tokens. Per arm and repeat: median ms/token (warmup dropped),
wakeup counts per step, skid hits, and mean next-token NLL on the continuation (quality).

Gates (a cell that fails is reported, not counted):
  - A must wake cold blocks (wakeup_rate > 0), else nothing stalled.
  - Verdict 'B faster' / 'B slower' only if the A-B gap beats the repeat spread; else 'tie'.

Usage:
  python tools/real_ab.py --ctx 2048 4096 --salience 0.05 0.10 0.20
  python tools/real_ab.py --device cuda --ctx 4096 8192 16384 --coma-kv /content/coma-kv
  python tools/real_ab.py --self-check     # tiny run: 512 ctx, 1 cell, 1 repeat
"""
import argparse, copy, json, math, os, statistics as st, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # resolved before chdir


def build_text_ids(tok, need, workload, depth):
    """Token ids (need long) for the workload."""
    paras = []
    with open("musique_ans_v1.0_dev.jsonl", encoding="utf-8") as f:
        for line in f:
            for p in json.loads(line)["paragraphs"]:
                paras.append(p["title"] + ". " + p["paragraph_text"])
            if len(tok("\n".join(paras)).input_ids) >= need + 64:
                break
    ids = tok("\n".join(paras)).input_ids
    if workload == "passkey":
        # bury a key at `depth`, end the continuation by recalling it -> attention must jump back
        key = "The pass key is 71829. Remember it. 71829 is the pass key."
        recall = "\nWhat is the pass key? The pass key is 71829."
        k_ids, r_ids = tok(key).input_ids, tok(recall).input_ids
        body = ids[: need - len(k_ids) - len(r_ids)]
        cut = int(len(body) * depth)
        ids = body[:cut] + k_ids + body[cut:] + r_ids
    return ids[:need]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coma-kv", default="e:/coma kv/coma-kv")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--ctx", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--salience", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workload", default="musique", choices=["musique", "passkey"])
    ap.add_argument("--depth", type=float, default=0.3, help="passkey depth")
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--skid-cap", type=int, default=8)
    ap.add_argument("--max-active", type=int, default=64)
    ap.add_argument("--margin", type=int, default=4,
                    help="arm C: margin next-block predictor stages this many blocks/step (0 = skip arm C)")
    ap.add_argument("--no-ref", action="store_true", help="skip the fp16 reference arm")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--out", default="results/real_ab_cpu.json")
    a = ap.parse_args()
    if a.self_check:
        a.ctx, a.salience, a.decode, a.warmup, a.repeats = [512], [0.10], 24, 4, 1
        a.out = "results/_selfcheck_real_ab.json"

    sys.path.insert(0, a.coma_kv)
    os.chdir(a.coma_kv)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from coma_kv import TieredComaCache
    from predictors import make_margin_cache  # tools/ is on sys.path as the script dir
    MarginCache = make_margin_cache(TieredComaCache)
    if a.device == "cpu":
        torch.set_num_threads(a.threads)

    dtype = torch.float32 if a.device == "cpu" else torch.float16
    tok = AutoTokenizer.from_pretrained(a.model)
    kw = {"dtype": dtype} if a.device == "cpu" else {"dtype": dtype, "device_map": "cuda"}
    model = AutoModelForCausalLM.from_pretrained(a.model, **kw).eval()
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    sync = (lambda: torch.cuda.synchronize()) if a.device == "cuda" else (lambda: None)

    @torch.no_grad()
    def fwd(ids, cache):
        return model(ids.to(model.device), past_key_values=cache, use_cache=True).logits

    def tiered(ctx, sal, skid_on, margin=0):
        cls, extra = (MarginCache, {"margin": margin}) if margin else (TieredComaCache, {})
        return cls(**extra,
            num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads,
            head_dim=head_dim, sink_size=16, block_size=16, max_seq_len=ctx + a.decode + 16,
            salience_ratio=sal, enable_tiered_arena=True, use_skid_buffer=skid_on,
            prefetch_blocks=a.prefetch, skid_capacity=a.skid_cap,
            max_active_blocks=a.max_active, full_materialization=False)

    def fill(pre, cache):
        for i, layer in enumerate(pre.layers):
            cache.update(layer.keys, layer.values, i)
        return cache

    def run_arm(pre, make, cont):
        cache = make()
        is_t = isinstance(cache, TieredComaCache)
        steps, nll = [], []
        for t in range(cont.shape[1] - 1):
            sync(); s = time.perf_counter()
            logits = fwd(cont[:, t:t + 1], cache)
            sync(); ms = (time.perf_counter() - s) * 1000
            nll.append(float(F.cross_entropy(logits[0, -1].float().unsqueeze(0),
                                             cont[0, t + 1:t + 2].to(logits.device))))
            steps.append((ms, int(getattr(cache, "last_cold_blocks_resuscitated", 0)) if is_t else 0,
                          int(getattr(cache, "last_skid_hits", 0)) if is_t else 0))
        sel = cache._n_selected_blocks() if is_t else None
        nb = cache._arena.total_blocks if is_t else None
        if is_t:
            cache.close()
        body = steps[a.warmup:]
        colds = [c for _, c, _ in steps]
        return {"ms_median": st.median(m for m, _, _ in body),
                "wakeup_rate_pct": 100 * sum(c > 0 for c in colds) / len(colds),
                "cold_per_step": st.mean(colds), "skid_hits": sum(h for _, _, h in steps),
                "nll": st.mean(nll), "selected_blocks": sel, "n_blocks": nb}

    cells = []
    for ctx in a.ctx:
        ids = build_text_ids(tok, ctx + a.decode, a.workload, a.depth)
        ids = torch.tensor([ids])
        prompt, cont = ids[:, :ctx], ids[:, ctx:]
        pre = DynamicCache()
        sync(); t0 = time.perf_counter(); fwd(prompt, pre); sync()
        prefill_s = time.perf_counter() - t0

        ref = None
        if not a.no_ref:
            reps = [run_arm(pre, lambda: copy.deepcopy(pre), cont) for _ in range(a.repeats)]
            ref = {"ms_median": st.median(r["ms_median"] for r in reps),
                   "nll": reps[0]["nll"]}
        for sal in a.salience:
            arms = {}
            plan = [("A_off", False, 0), ("B_on", True, 0)] + ([("C_margin", True, a.margin)] if a.margin else [])
            for name, skid_on, margin in plan:
                reps = [run_arm(pre, lambda: fill(pre, tiered(ctx, sal, skid_on, margin)), cont)
                        for _ in range(a.repeats)]
                ms = [r["ms_median"] for r in reps]
                arms[name] = {"ms_median": round(st.median(ms), 2),
                              "ms_spread": round(max(ms) - min(ms), 2),
                              "ms_repeats": [round(x, 2) for x in ms],
                              "wakeup_rate_pct": round(reps[0]["wakeup_rate_pct"], 1),
                              "cold_per_step": round(reps[0]["cold_per_step"], 2),
                              "skid_hits": reps[0]["skid_hits"],
                              "nll": round(reps[0]["nll"], 4),
                              "selected_blocks": reps[0]["selected_blocks"],
                              "n_blocks": reps[0]["n_blocks"]}
            A = arms["A_off"]
            gate = A["wakeup_rate_pct"] > 0

            def judge(X, tag):
                gap = A["ms_median"] - X["ms_median"]
                if not gate:
                    return "not evidence (A had no wakeups)"
                if abs(gap) <= max(A["ms_spread"], X["ms_spread"]) or abs(gap) / A["ms_median"] < 0.05:
                    return "tie"
                return f"{tag} faster" if gap > 0 else f"{tag} slower"

            def cold_cut(X):  # prefetch accuracy proxy: share of A's cold wakeups that X avoided
                return round(100 * (A["cold_per_step"] - X["cold_per_step"]) / A["cold_per_step"], 1) \
                    if A["cold_per_step"] else None

            B = arms["B_on"]
            cell = {"ctx": ctx, "salience": sal, "prefill_s": round(prefill_s, 2),
                    "ref_fp16": ref and {"ms_median": round(ref["ms_median"], 2), "nll": round(ref["nll"], 4)},
                    "arms": arms, "b_vs_a_speedup_x": round(A["ms_median"] / B["ms_median"], 3),
                    "cold_reduction_pct": cold_cut(B), "gate_wakeups": gate, "verdict": judge(B, "B")}
            line = (f"ctx={ctx} sal={sal}: A {A['ms_median']}ms (+/-{A['ms_spread']}, wake {A['wakeup_rate_pct']}%, "
                    f"{A['cold_per_step']} cold/step) | B {B['ms_median']}ms (+/-{B['ms_spread']}) "
                    f"B/A {cell['b_vs_a_speedup_x']}x cold -{cell['cold_reduction_pct']}% {cell['verdict']}")
            if "C_margin" in arms:
                C = arms["C_margin"]
                cell.update(c_vs_a_speedup_x=round(A["ms_median"] / C["ms_median"], 3),
                            c_cold_reduction_pct=cold_cut(C), verdict_c=judge(C, "C"))
                line += (f" | C {C['ms_median']}ms (+/-{C['ms_spread']}) C/A {cell['c_vs_a_speedup_x']}x "
                         f"cold -{cell['c_cold_reduction_pct']}% {cell['verdict_c']}")
            cells.append(cell)
            print(line + (f" | fp16 {cell['ref_fp16']['ms_median']}ms" if ref else ""))

    out = {"harness": "real_ab", "config": {k: getattr(a, k) for k in (
        "model", "device", "ctx", "salience", "decode", "warmup", "repeats", "workload",
        "depth", "prefetch", "skid_cap", "max_active", "margin", "threads")}, "cells": cells}
    path = os.path.join(REPO, a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    assert cells and all("verdict" in c for c in cells), "no cells produced"
    print("Saved ->", path)


if __name__ == "__main__":
    main()
