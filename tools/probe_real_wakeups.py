#!/usr/bin/env python3
"""Real-model wakeup probe (step 1 of docs/claude/real-model-ab.md).

Question: in real sparse tiered decode, how often do cold blocks wake up? And is the
earlier eta=100% a real "no wakeups" or a profiler artifact (no calm step -> no
baseline)?

Prefills ~ctx tokens of MuSiQue text, then teacher-forces a fixed continuation one
token at a time through: R = fp16 DynamicCache, A = tiered sparse skid OFF,
B = tiered sparse skid ON. Logs per-step cold wakeups, skid hits, step ms; attaches
ComaKVWheelbaseProfiler to A/B to compare its eta with the real wakeup counts.
Single pass: timings are indicative only.
"""
import argparse, copy, json, os, statistics as st, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coma-kv", default="e:/coma kv/coma-kv")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--decode", type=int, default=96)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/probe_real_wakeups_cpu_2k.json")
    a = ap.parse_args()

    sys.path.insert(0, a.coma_kv)
    os.chdir(a.coma_kv)                       # benchmark_real resolves data paths from here
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from benchmark_real import make_cache, fill_from, forward, TIERED_CONFIGS
    from engine import ComaKVWheelbaseProfiler
    torch.set_num_threads(a.threads)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()

    # real text: concatenate MuSiQue paragraphs until ctx + decode tokens
    text, need = [], a.ctx + a.decode
    with open("musique_ans_v1.0_dev.jsonl", encoding="utf-8") as f:
        for line in f:
            for p in json.loads(line)["paragraphs"]:
                text.append(p["title"] + ". " + p["paragraph_text"])
            if len(tok("\n".join(text)).input_ids) >= need:
                break
    ids = torch.tensor([tok("\n".join(text)).input_ids[:need]])
    prompt, cont = ids[:, :a.ctx], ids[:, a.ctx:]

    t0 = time.perf_counter()
    pre = DynamicCache()
    forward(model, prompt, pre)
    prefill_s = time.perf_counter() - t0

    arms = {"R_fp16": None,
            "A_tiered_skid_off": TIERED_CONFIGS["tiered (no skid prefetch)"],
            "B_tiered_skid_on": TIERED_CONFIGS["tiered (WARM INT4 skid prefetch)"]}
    out = {"model": a.model, "ctx": a.ctx, "decode": a.decode, "threads": a.threads,
           "prefill_s": round(prefill_s, 2), "arms": {}}
    for name, spec in arms.items():
        cache = copy.deepcopy(pre) if spec is None else fill_from(pre, model, spec, 32, 16)
        tiered = spec is not None
        prof = ComaKVWheelbaseProfiler(use_cuda=False) if tiered else None
        steps = []
        for t in range(cont.shape[1]):
            if prof: prof.start_step()
            s = time.perf_counter()
            forward(model, cont[:, t:t + 1], cache)
            ms = (time.perf_counter() - s) * 1000
            cold = int(getattr(cache, "last_cold_blocks_resuscitated", 0)) if tiered else 0
            if prof:
                prof.end_step(t, cold_blocks_resuscitated=cold,
                              rs_ecc_corrected=getattr(cache, "last_rs_ecc_corrected", False))
            steps.append({"ms": round(ms, 2), "cold": cold,
                          "skid_hits": int(getattr(cache, "last_skid_hits", 0)) if tiered else 0})
        body = steps[8:]                          # drop warmup steps
        arm = {"ms_per_token_median": round(st.median(s["ms"] for s in body), 2),
               "ms_per_token_mean": round(st.mean(s["ms"] for s in body), 2)}
        if tiered:
            colds = [s["cold"] for s in steps]
            arm.update({
                "n_blocks": cache._arena.total_blocks,
                "selected_blocks_per_step": cache._n_selected_blocks(),
                "steps_with_wakeup": sum(c > 0 for c in colds),
                "steps_total": len(colds),
                "wakeup_rate_pct": round(100 * sum(c > 0 for c in colds) / len(colds), 1),
                "cold_blocks_per_step_mean": round(st.mean(colds), 2),
                "cold_blocks_per_step_max": max(colds),
                "calm_steps": sum(c == 0 for c in colds),
                "skid_hits_total": sum(s["skid_hits"] for s in steps),
                "profiler": prof.summary(),
            })
            cache.close()
        arm["steps"] = steps
        out["arms"][name] = arm
        print(f"{name}: " + ", ".join(f"{k}={v}" for k, v in arm.items() if k != "steps"))

    A, B = out["arms"]["A_tiered_skid_off"], out["arms"]["B_tiered_skid_on"]
    out["b_vs_a_speedup_x"] = round(A["ms_per_token_median"] / B["ms_per_token_median"], 3)
    out["eta_artifact"] = (A["calm_steps"] == 0 and A["profiler"]["decode_efficiency_eta_pct"] == 100.0)
    print(f"\nB vs A speedup (median ms/token): {out['b_vs_a_speedup_x']}x | eta artifact: {out['eta_artifact']}")
    path = os.path.join(REPO, a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved ->", path)


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # resolved before chdir

if __name__ == "__main__":
    main()
