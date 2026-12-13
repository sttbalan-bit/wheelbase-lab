#!/usr/bin/env python3
"""Three gysim checks of the wheelbase idea (run with gysim's venv).

(a) monitor cost   : the same testbench with and without BitSlicedWheelbaseMonitor.sample()
                     each cycle. A pure measurement can only add time.
(b) formula vs RTL : K-stage valid pipelines, ready_out toggling high M_r / low D cycles per
                     lane. Predict N_rec from structure alone, then eta = M/(M + N_rec + D)
                     (M = transactions per burst; D, the stall itself, is added to the given
                     M/(M+N_rec)). Compare with the monitor's measured eta and worst wait.
                       flush: a stall empties the pipe  -> predicted N_rec = K (refill)
                       hold : a stall freezes the pipe  -> predicted N_rec = 0 (elastic)
(c) harness M sweep: the wheelbase formula applied to the *test runner*: T cycles driven in
                     launches of M cycles (PackedSim.run per chunk). Fit time/cycle =
                     c * (1 + N_rec/M) on some M, predict the held-out M, then measure it.

Usage (from anywhere; sources/outputs stay on E: for YoWASP):
  E:/gpu-yosys-sim/.venv/Scripts/python.exe tools/gysim_checks.py
  ... tools/gysim_checks.py --self-check     # small sizes, seconds
"""
import argparse, json, os, statistics as st, time
from pathlib import Path

import torch
from gysim import PackedSim, compile_netlist, synth_global_aig
from gysim.wheelbase import BitSlicedWheelbaseMonitor

REPO = Path(__file__).resolve().parents[1]
DEV = "cpu"  # set by --device; only check (c) uses it
BUILD = REPO / "build" / "gysim_checks"

PIPE = """
module pipe #(parameter K = 4, parameter HOLD = 0)
  (input wire clk, input wire rst_n, input wire valid_in, input wire ready_out,
   output wire valid_out);
  reg [K-1:0] v;
  always @(posedge clk or negedge rst_n)
    if (!rst_n) v <= 0;
    else if (ready_out) v <= {v[K-2:0], valid_in};
    else if (!HOLD) v <= 0;          // flush: a stall drops what is in flight
  assign valid_out = v[K-1];          // HOLD: a stall freezes the pipe
endmodule
"""


def build(K, hold):
    BUILD.mkdir(parents=True, exist_ok=True)
    src = BUILD / "pipe.v"
    src.write_text(PIPE)
    out = BUILD / f"pipe_K{K}_H{hold}.json"
    return compile_netlist(synth_global_aig([src], "pipe", out, params={"K": K, "HOLD": hold}), "pipe")


def drive(sim, mon, T, ready_fn, lanes):
    """Per-cycle testbench, like tests/test_wheelbase.py. mon=None -> no monitor."""
    one = torch.ones(lanes, dtype=torch.long)
    for t in range(T):
        rst_n = 0 if t < 2 else 1
        sim.set("clk", 0); sim.set("rst_n", rst_n); sim.set("valid_in", one); sim.set("ready_out", ready_fn(t))
        sim.eval()
        if mon is not None:
            mon.sample(sim)
        sim.latch()
        sim.step(clk=1)


def check_a(lanes, T, reps):
    prog = build(4, 0)
    g = torch.Generator().manual_seed(0)
    ready = (torch.rand(T, lanes, generator=g) < 0.7).long()
    times = {"off": [], "on": []}
    for r in range(reps):
        for arm in (("off", "on") if r % 2 == 0 else ("on", "off")):   # alternate order
            sim = PackedSim(prog, lanes, "cpu")
            mon = BitSlicedWheelbaseMonitor(lanes, max_rec_budget=2, device="cpu") if arm == "on" else None
            s = time.perf_counter(); drive(sim, mon, T, lambda t: ready[t], lanes)
            times[arm].append(time.perf_counter() - s)
    off, on = st.median(times["off"]), st.median(times["on"])
    return {"lanes": lanes, "cycles": T, "repeats": reps,
            "off_s": round(off, 3), "on_s": round(on, 3), "on_over_off_x": round(on / off, 3),
            "spread_s": {k: round(max(v) - min(v), 3) for k, v in times.items()},
            "times_s": {k: [round(x, 3) for x in v] for k, v in times.items()}}


def check_b(T, Ks):
    combos = [(m, d) for m in (4, 8, 16, 32) for d in (1, 2, 4, 8)]
    lanes = len(combos) * 4
    lane_md = [combos[i % len(combos)] for i in range(lanes)]
    Mr = torch.tensor([m for m, _ in lane_md]); D = torch.tensor([d for _, d in lane_md])
    t0 = 8                                   # let the pipe fill once before the pattern starts
    ready_fn = lambda t: (((t - t0) % (Mr + D)) < Mr).long() if t >= t0 else torch.ones(lanes, dtype=torch.long)
    rows = []
    for K in Ks:
        for hold in (0, 1):
            sim = PackedSim(build(K, hold), lanes, "cpu")
            mon = BitSlicedWheelbaseMonitor(lanes, max_rec_budget=K, counter_bits=8, device="cpu")
            drive(sim, mon, T, ready_fn, lanes)
            p = mon.per_lane()
            eta_meas = (100.0 * p["beats"].double() / p["windows"].clamp(min=1).double())
            n_rec_pred = 0 if hold else K
            for kind in range(len(combos)):
                idx = [i for i in range(lanes) if i % len(combos) == kind]
                m_r, d = combos[kind]
                M = max(0, m_r - n_rec_pred)                     # transactions per burst
                given = 100.0 * M / (M + n_rec_pred) if M + n_rec_pred else 0.0   # formula as written
                tweaked = 100.0 * M / (M + n_rec_pred + d)       # + the stall's own D cycles
                rows.append({"K": K, "mode": "hold" if hold else "flush", "ready_high": m_r, "stall": d,
                             "n_rec_pred": n_rec_pred,
                             "worst_rec_meas": int(p["worst_rec"][idx].max()),
                             "eta_meas": round(float(eta_meas[idx].mean()), 2),
                             "eta_given_formula": round(given, 2), "eta_tweaked_formula": round(tweaked, 2)})
    def err(mode, key):
        e = [abs(r[key] - r["eta_meas"]) for r in rows if r["mode"] == mode]
        return {"mean_abs_err_pts": round(st.mean(e), 2), "max_abs_err_pts": round(max(e), 2)}
    summary = {m: {"given": err(m, "eta_given_formula"), "tweaked": err(m, "eta_tweaked_formula"),
                   "worst_rec_meas_by_K": {K: max(r["worst_rec_meas"] for r in rows if r["mode"] == m and r["K"] == K)
                                           for K in Ks}}
               for m in ("flush", "hold")}
    return {"cycles": T, "lanes": lanes, "Ks": Ks, "summary": summary, "rows": rows}


def check_c(lanes, T, fit_Ms, test_Ms, reps):
    prog = build(4, 1)
    g = torch.Generator().manual_seed(1)
    ready = (torch.rand(T, lanes, generator=g) < 0.7).long()
    vin = torch.ones(T, lanes, dtype=torch.long)

    sync = torch.cuda.synchronize if DEV == "cuda" else (lambda: None)

    def run_chunks(M):
        sim = PackedSim(prog, lanes, DEV)
        sim.set("rst_n", 0); sim.cycle(); sim.set("rst_n", 1)
        s = time.perf_counter()
        for c0 in range(0, T, M):
            sim.run({"valid_in": vin[c0:c0 + M], "ready_out": ready[c0:c0 + M]}, clock="clk")
        sync()
        return (time.perf_counter() - s) / T * 1e6              # us per cycle

    per_cycle = {M: st.median(run_chunks(M) for _ in range(reps)) for M in sorted(set(fit_Ms + test_Ms))}
    # least squares on y = c + s * (1/M)   (c = steady us/cycle, s = launch overhead us)
    xs = [1.0 / M for M in fit_Ms]; ys = [per_cycle[M] for M in fit_Ms]
    xm, ym = st.mean(xs), st.mean(ys)
    s_hat = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
    c_hat = ym - s_hat * xm
    n_rec = s_hat / c_hat                                        # launch overhead in cycle units
    pred = {M: c_hat + s_hat / M for M in test_Ms}
    return {"lanes": lanes, "cycles": T, "repeats": reps, "fit_Ms": fit_Ms, "test_Ms": test_Ms,
            "us_per_cycle": {M: round(v, 2) for M, v in per_cycle.items()},
            "fit": {"steady_us_per_cycle": round(c_hat, 3), "launch_overhead_us": round(s_hat, 2),
                    "n_rec_cycles": round(n_rec, 2)},
            "eta_pct_by_M": {M: round(100 * M / (M + n_rec), 1) for M in sorted(per_cycle)},
            "held_out": {M: {"pred_us": round(pred[M], 2), "meas_us": round(per_cycle[M], 2),
                             "err_pct": round(100 * (per_cycle[M] - pred[M]) / per_cycle[M], 1)}
                         for M in test_Ms}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/gysim_checks_cpu.json")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--only-c", action="store_true", help="just the cycles-per-launch sweep")
    a = ap.parse_args()
    global DEV
    DEV = a.device
    torch.set_num_threads(a.threads)
    if a.self_check:
        cfg = dict(a=(256, 60, 2), b=(120, [2, 4]), c=(256, 256, [1, 4, 32], [8], 1))
        a.out = "results/_selfcheck_gysim.json"
    else:
        cfg = dict(a=(4096, 1000, 5), b=(1200, [2, 4, 8]), c=(16384, 4096, [1, 2, 8, 64, 512], [16, 256, 4096], 3))

    res = {"device": a.device, "torch": torch.__version__, "threads": a.threads}
    if a.only_c:
        res["c_harness_m_sweep"] = C = check_c(*cfg["c"])
        print(f"us/cycle by M {C['us_per_cycle']}\nfit {C['fit']}\nheld-out {C['held_out']}")
        (REPO / a.out).parent.mkdir(parents=True, exist_ok=True)
        (REPO / a.out).write_text(json.dumps(res, indent=2))
        return
    print("(a) monitor cost ...", flush=True)
    res["a_monitor_cost"] = A = check_a(*cfg["a"])
    print(f"    off {A['off_s']} s  on {A['on_s']} s  -> on/off {A['on_over_off_x']}x", flush=True)
    print("(b) formula vs RTL ...", flush=True)
    res["b_formula_vs_rtl"] = B = check_b(*cfg["b"])
    for m, s in B["summary"].items():
        print(f"    {m}: given formula err {s['given']}, tweaked err {s['tweaked']}, "
              f"worst wait by K {s['worst_rec_meas_by_K']}", flush=True)
    print("(c) harness M sweep ...", flush=True)
    res["c_harness_m_sweep"] = C = check_c(*cfg["c"])
    print(f"    us/cycle by M {C['us_per_cycle']}", flush=True)
    print(f"    fit {C['fit']}  held-out {C['held_out']}", flush=True)

    path = REPO / a.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=2))
    assert A["on_s"] > 0 and B["rows"] and C["held_out"], "a check produced nothing"
    print("Saved ->", path)


if __name__ == "__main__":
    main()
