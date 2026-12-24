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
  python tools/real_ab.py --workload passkey --depth 0.1 0.5 0.9 --out results/passkey_cpu.json
  python tools/real_ab.py --workload passkey --self-check

passkey adds per-phase metrics (drift / onset / answer / after), key-block recall,
answer-digit NLL, onset stall, and 3 gates (design: docs/claude/real-model-ab.md).
"""
import argparse, contextlib, copy, json, math, os, statistics as st, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # resolved before chdir


SINK, BLOCK = 16, 16


def build_text_ids(tok, ctx, decode, workload, depth, recall_at, warmup):
    """(prompt ids [ctx], continuation ids [decode], info). info is {} for musique.

    passkey: a key is buried at `depth` of the prompt; the recall question starts at
    continuation step `recall_at` and filler text continues after the answer, so the jump
    has before / during / after steps. Step t feeds cont[t] and predicts cont[t+1]."""
    paras = []
    with open("musique_ans_v1.0_dev.jsonl", encoding="utf-8") as f:
        for line in f:
            for p in json.loads(line)["paragraphs"]:
                paras.append(p["title"] + ". " + p["paragraph_text"])
            if len(tok("\n".join(paras)).input_ids) >= ctx + decode + 64:
                break
    ids = tok("\n".join(paras)).input_ids
    if workload != "passkey":
        return ids[:ctx], ids[ctx:ctx + decode], {}
    k_ids = tok("The pass key is 71829. Remember it. 71829 is the pass key.").input_ids
    q_ids = tok("\nWhat is the pass key? The pass key is").input_ids
    a_ids = tok(" 71829").input_ids
    body = ids[:ctx - len(k_ids)]
    cut = max(SINK, int(len(body) * depth))  # never inside the sink
    prompt = body[:cut] + k_ids + body[cut:]
    filler = ids[len(body):]
    q0, a0 = recall_at, recall_at + len(q_ids)
    a1 = a0 + len(a_ids)
    cont = (filler[:q0] + q_ids + a_ids + filler[q0:])[:decode]
    assert warmup + 4 <= q0 and a1 + 4 <= decode, "recall_at / decode leave no drift or after steps"
    info = {"depth": depth,
            "key_blocks": list(range((cut - SINK) // BLOCK, (cut + len(k_ids) - 1 - SINK) // BLOCK + 1)),
            "phases": {"drift": (warmup, q0),    # before the question
                       "onset": (q0, a0 - 1),    # feeding the question: the jump happens here
                       "answer": (a0 - 1, a1 - 1),  # steps that predict the key digits
                       "after": (a1, decode - 1)}}
    return prompt, cont, info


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
    ap.add_argument("--depth", type=float, nargs="+", default=[0.1, 0.5, 0.9],
                    help="passkey: where the key sits in the prompt (fraction)")
    ap.add_argument("--recall-at", type=int, default=48,
                    help="passkey: continuation step where the recall question starts")
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--skid-cap", type=int, default=8)
    ap.add_argument("--max-active", type=int, default=64)
    ap.add_argument("--margin", type=int, default=4,
                    help="arm C: margin next-block predictor stages this many blocks/step (0 = skip arm C)")
    ap.add_argument("--oracle", action="store_true",
                    help="arms A vs O (every block pre-decompressed, zero wakeups): the prefetch ceiling")
    ap.add_argument("--no-ref", action="store_true", help="skip the fp16 reference arm")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--stalls", action="store_true",
                    help="wrap prefill, fill, decode, and nll with wheelbase.stallfinder and save a stalls JSON")
    ap.add_argument("--out", default="results/real_ab_cpu.json")
    a = ap.parse_args()
    if a.self_check:
        a.ctx, a.salience, a.decode, a.warmup, a.repeats = [512], [0.10], 24, 4, 1
        a.out = "results/_selfcheck_real_ab.json"
        if a.workload == "passkey":
            a.decode, a.recall_at, a.depth = 48, 12, [0.3]

    sf_mod = None
    sf_sess = None
    if a.stalls:
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        import wheelbase.stallfinder as sf_mod

    def _stage(name):
        return sf_sess.stage(name) if sf_sess is not None else contextlib.nullcontext()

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

    def tiered(ctx, sal, skid_on, margin=0, oracle=False):
        cls, extra = (MarginCache, {"margin": margin}) if margin else (TieredComaCache, {})
        return cls(**extra,
            num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads,
            head_dim=head_dim, sink_size=16, block_size=16, max_seq_len=ctx + a.decode + 16,
            salience_ratio=sal, enable_tiered_arena=True, use_skid_buffer=skid_on,
            prefetch_blocks=a.prefetch, skid_capacity=a.skid_cap,
            # oracle: room for every block, so prewarm() can make all of them resident
            max_active_blocks=(ctx // BLOCK + 8) if oracle else a.max_active,
            full_materialization=False)

    def prewarm(cache):
        """Oracle: decompress every block into the arena before timing, so no step can wake
        a cold block. Selection, gather and attention stay exactly as in arm A, so A/O is
        the most any prefetcher could ever save (the wakeup-stall ceiling)."""
        ar = cache._arena
        for l in range(cfg.num_hidden_layers):
            ar.access_blocks(l, list(range(ar.total_blocks)), use_skid_buffer=False)
        return cache

    def fill(pre, cache):
        with _stage("fill"):
            for i, layer in enumerate(pre.layers):
                cache.update(layer.keys, layer.values, i)
        return cache

    def run_arm(pre, make, cont, key_blocks=()):
        cache = make()
        is_t = isinstance(cache, TieredComaCache)
        kb, key_layers = set(key_blocks), [0]
        key_tiers = None
        if is_t and kb:
            key_tiers = [int(cache._arena.block_tier[0, b]) for b in key_blocks]
            orig = cache._select_active_blocks

            def capture(layer_idx, probe_k):  # count layers whose selection holds a key block
                sel = orig(layer_idx, probe_k)
                key_layers[0] += bool(kb.intersection(sel))
                return sel
            cache._select_active_blocks = capture
        steps, nll = [], []
        with _stage("decode"):
            for t in range(cont.shape[1] - 1):
                key_layers[0] = 0
                sync(); s = time.perf_counter()
                logits = fwd(cont[:, t:t + 1], cache)
                sync(); ms = (time.perf_counter() - s) * 1000
                with _stage("nll"):
                    nll.append(float(F.cross_entropy(logits[0, -1].float().unsqueeze(0),
                                                     cont[0, t + 1:t + 2].to(logits.device))))
                steps.append({"ms": ms, "cold": int(getattr(cache, "last_cold_blocks_resuscitated", 0)) if is_t else 0,
                              "hits": int(getattr(cache, "last_skid_hits", 0)) if is_t else 0,
                              "key_layers": key_layers[0]})
        sel = cache._n_selected_blocks() if is_t else None
        nb = cache._arena.total_blocks if is_t else None
        if is_t:
            cache.close()
        colds = [x["cold"] for x in steps]
        return {"ms_median": st.median(x["ms"] for x in steps[a.warmup:]),
                "wakeup_rate_pct": 100 * sum(c > 0 for c in colds) / len(colds),
                "cold_per_step": st.mean(colds), "skid_hits": sum(x["hits"] for x in steps),
                "nll": st.mean(nll), "selected_blocks": sel, "n_blocks": nb,
                "steps": steps, "nll_steps": nll, "key_tiers": key_tiers, "tiered": is_t}

    def phase_stats(reps, phases):
        """Per-phase metrics: ms = median over repeats of each repeat's phase median;
        counts, NLL and key recall from repeat 0 (they do not change between repeats)."""
        r0, out = reps[0], {}
        for name, (s, e) in phases.items():
            idx = range(s, e)
            out[name] = {"steps": e - s,
                         "ms_median": round(st.median(st.median(r["steps"][t]["ms"] for t in idx) for r in reps), 2),
                         "cold_per_step": round(st.mean(r0["steps"][t]["cold"] for t in idx), 2),
                         "skid_hits": sum(r0["steps"][t]["hits"] for t in idx),
                         "nll": round(st.mean(r0["nll_steps"][t] for t in idx), 4),
                         "key_recall": round(st.mean(r0["steps"][t]["key_layers"] for t in idx)
                                             / cfg.num_hidden_layers, 3) if r0["tiered"] else None}
        return out

    passkey = a.workload == "passkey"
    cells = []
    sess_cm = sf_mod.session("real_ab", device=a.device) if sf_mod is not None else contextlib.nullcontext()
    with sess_cm as sf_sess:
        for ctx in a.ctx:
          for depth in (a.depth if passkey else [None]):
            p_ids, c_ids, info = build_text_ids(tok, ctx, a.decode, a.workload, depth, a.recall_at, a.warmup)
            prompt, cont = torch.tensor([p_ids]), torch.tensor([c_ids])
            kblocks = info.get("key_blocks", ())
            pre = DynamicCache()
            with _stage("prefill"):
                sync(); t0 = time.perf_counter(); fwd(prompt, pre); sync()
                prefill_s = time.perf_counter() - t0

            ref = None
            if not a.no_ref:
                reps = [run_arm(pre, lambda: copy.deepcopy(pre), cont) for _ in range(a.repeats)]
                ref = {"ms_median": st.median(r["ms_median"] for r in reps),
                       "nll": reps[0]["nll"]}
                if passkey:
                    ref["phases"] = phase_stats(reps, info["phases"])
            for sal in a.salience:
                arms = {}
                if a.oracle:
                    plan = [("A_off", False, 0, False), ("O_oracle", False, 0, True)]
                else:
                    plan = [("A_off", False, 0, False), ("B_on", True, 0, False)] + \
                           ([("C_margin", True, a.margin, False)] if a.margin else [])
                for name, skid_on, margin, oracle in plan:
                    def make():
                        c = fill(pre, tiered(ctx, sal, skid_on, margin, oracle))
                        return prewarm(c) if oracle else c
                    reps = [run_arm(pre, make, cont, kblocks) for _ in range(a.repeats)]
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
                    if passkey:  # phase split + raw per-step log (repeat 0) for later re-cuts
                        arms[name].update(phases=phase_stats(reps, info["phases"]), key_tiers=reps[0]["key_tiers"],
                                          steps=[{**x, "ms": round(x["ms"], 2), "nll": round(n, 4)}
                                                 for x, n in zip(reps[0]["steps"], reps[0]["nll_steps"])])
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

                cell = {"ctx": ctx, "salience": sal, "prefill_s": round(prefill_s, 2),
                        "ref_fp16": ref and {"ms_median": round(ref["ms_median"], 2), "nll": round(ref["nll"], 4)},
                        "arms": arms, "gate_wakeups": gate}
                line = (f"ctx={ctx} sal={sal}: A {A['ms_median']}ms (+/-{A['ms_spread']}, wake {A['wakeup_rate_pct']}%, "
                        f"{A['cold_per_step']} cold/step)")
                if "O_oracle" in arms:
                    O = arms["O_oracle"]
                    # the oracle must never wake a block, else it is not an upper bound
                    cell.update(oracle_ceiling_x=round(A["ms_median"] / O["ms_median"], 3),
                                oracle_saved_ms=round(A["ms_median"] - O["ms_median"], 2),
                                gate_oracle_no_wakeups=O["wakeup_rate_pct"] == 0, verdict=judge(O, "O"))
                    line += (f" | O {O['ms_median']}ms (+/-{O['ms_spread']}, wake {O['wakeup_rate_pct']}%) "
                             f"ceiling A/O {cell['oracle_ceiling_x']}x ({cell['oracle_saved_ms']} ms) {cell['verdict']}")
                if "B_on" in arms:
                    B = arms["B_on"]
                    cell.update(b_vs_a_speedup_x=round(A["ms_median"] / B["ms_median"], 3),
                                cold_reduction_pct=cold_cut(B), verdict=judge(B, "B"))
                    line += (f" | B {B['ms_median']}ms (+/-{B['ms_spread']}) "
                             f"B/A {cell['b_vs_a_speedup_x']}x cold -{cell['cold_reduction_pct']}% {cell['verdict']}")
                if "C_margin" in arms:
                    C = arms["C_margin"]
                    cell.update(c_vs_a_speedup_x=round(A["ms_median"] / C["ms_median"], 3),
                                c_cold_reduction_pct=cold_cut(C), verdict_c=judge(C, "C"))
                    line += (f" | C {C['ms_median']}ms (+/-{C['ms_spread']}) C/A {cell['c_vs_a_speedup_x']}x "
                             f"cold -{cell['c_cold_reduction_pct']}% {cell['verdict_c']}")
                if passkey:
                    ph = {n: x["phases"] for n, x in arms.items()}
                    ref_ans = ref["phases"]["answer"]["nll"] if ref else None
                    gates = {"fp16_can_passkey": None if ref is None else ref_ans < 1.0,  # mean nats on the key digits
                             "A_onset_wakes_cold": ph["A_off"]["onset"]["cold_per_step"] > 0,
                             "A_selects_key": ph["A_off"]["answer"]["key_recall"] >= 0.5}
                    cell["passkey"] = {
                        "depth": depth, "key_blocks": list(kblocks), "key_tiers_A": arms["A_off"]["key_tiers"],
                        "phases": info["phases"], "fp16_phases": ref and ref["phases"],
                        "onset_stall_ms": {n: round(p["onset"]["ms_median"] - p["drift"]["ms_median"], 2)
                                           for n, p in ph.items()},
                        "phase_cold_cut_pct": {n: {k: round(100 * (ph["A_off"][k]["cold_per_step"] - p[k]["cold_per_step"])
                                                            / ph["A_off"][k]["cold_per_step"], 1)
                                                   if ph["A_off"][k]["cold_per_step"] else None for k in p}
                                               for n, p in ph.items() if n != "A_off"},
                        "gates": gates, "gates_ok": all(v is not False for v in gates.values())}
                    pk = cell["passkey"]
                    line += (f"\n    passkey depth={depth} key blocks {pk['key_blocks']} tiers {pk['key_tiers_A']} | "
                             f"cold cut drift/onset/answer/after "
                             + " ".join(f"{n}:" + "/".join(str(v[k]) for k in ("drift", "onset", "answer", "after"))
                                        for n, v in pk["phase_cold_cut_pct"].items())
                             + f" | key recall A {ph['A_off']['answer']['key_recall']} | answer NLL "
                             + "/".join(f"{n[0]}{p['answer']['nll']}" for n, p in ph.items())
                             + (f"/R{ref_ans}" if ref else "")
                             + f" | onset stall ms {pk['onset_stall_ms']} | gates {'OK' if pk['gates_ok'] else gates}")
                cells.append(cell)
                print(line + (f" | fp16 {cell['ref_fp16']['ms_median']}ms" if ref else ""), flush=True)

    out = {"harness": "real_ab", "config": {k: getattr(a, k) for k in (
        "model", "device", "ctx", "salience", "decode", "warmup", "repeats", "workload",
        "depth", "recall_at", "prefetch", "skid_cap", "max_active", "margin", "oracle", "threads")}, "cells": cells}
    path = os.path.join(REPO, a.out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    assert cells and all("verdict" in c for c in cells), "no cells produced"
    print("Saved ->", path)

    if sf_sess is not None:
        summary = sf_mod.summarize([sf_sess.result()])
        stem, _ = os.path.splitext(path)
        stalls_json = stem + "_stalls.json"
        stalls_md = stem + "_stalls.md"
        with open(stalls_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        with open(stalls_md, "w", encoding="utf-8") as f:
            f.write(sf_mod.to_markdown(summary))
        print("Stalls ->", stalls_json)


if __name__ == "__main__":
    main()
