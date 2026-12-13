#!/usr/bin/env python3
"""Wheelbase A/B analyzer.

Given a benchmark JSON shaped like
    {"contexts": {<ctx>: {<off_mode>: {...}, <on_mode>: {...}}}}
print the with-wheelbase vs without-wheelbase delta per context and the means.

Rule of the lab: a wheelbase adaptation is only 'proven' by a with/without A/B.
Defaults match COMA-KV's benchmark_wheelbase_4k_32k.py; override the flags to run
the same analysis on a different test's output.
"""
import argparse
import json
import statistics as st


def ab_deltas(contexts, off, on, eta_key, stall_key):
    rows = {}
    for ctx, modes in contexts.items():
        o, n = modes[off], modes[on]
        e0, e1 = o[eta_key], n[eta_key]
        s0, s1 = o[stall_key], n[stall_key]
        rows[ctx] = {
            "eta_off": e0, "eta_on": e1, "eta_gain_x": round(e1 / e0, 3),
            "stall_off": s0, "stall_on": s1,
            "stall_reduction_x": round(s0 / s1, 2) if s1 else float("inf"),
        }
    return rows


def _self_test():
    c = {"x": {"off": {"eta": 50.0, "st": 10.0}, "on": {"eta": 75.0, "st": 2.0}}}
    r = ab_deltas(c, "off", "on", "eta", "st")["x"]
    assert r["eta_gain_x"] == 1.5 and r["stall_reduction_x"] == 5.0, r
    print("self-test ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="?", help="benchmark result JSON")
    ap.add_argument("--off", default="without_prefetch")
    ap.add_argument("--on", default="with_warm_int4_skid_buffer")
    ap.add_argument("--eta-key", default="decode_efficiency_eta_pct")
    ap.add_argument("--stall-key", default="worst_pickup_n_rec_tokens")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        _self_test()
        return
    if not a.json:
        ap.error("give a results JSON, or --self-test")
    d = json.load(open(a.json, encoding="utf-8"))
    rows = ab_deltas(d["contexts"], a.off, a.on, a.eta_key, a.stall_key)
    print(f"{'ctx':>8} | {'eta gain':>9} | {'stall /':>9}")
    print("-" * 34)
    eg, sr = [], []
    for ctx, r in rows.items():
        eg.append(r["eta_gain_x"])
        sr.append(r["stall_reduction_x"])
        print(f"{ctx:>8} | {r['eta_gain_x']:>8}x | {r['stall_reduction_x']:>8}x")
    print("-" * 34)
    print(f"{'MEAN':>8} | {round(st.mean(eg), 3):>8}x | {round(st.mean(sr), 2):>8}x")


if __name__ == "__main__":
    main()
