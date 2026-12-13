"""Doppler wheelbase skid buffer (user design) vs a no-buffer baseline, fuzzed in gysim.

Every lane gets its own consumer lag (1%..50% dropped cycles). Half the lanes stream forever
(backpressure-horizon test), half send a 60-word burst (with vs without buffer speed test).
Checks: in-order delivery (harness scoreboard), every recorded signal equals a Python reference
model, and backpressure starts exactly at the wheelbase horizon ceil((L-1) * 2^16 / step).

    python -m wheelbase.stallfinder run examples/gysim_skid_stalls.py --loop sim -- --device cpu
    python examples/gysim_skid_stalls.py --depths 2 3 4 5 --out results/skid_research_cpu.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wheelbase.stallfinder as sf
from _gysim_comms import sim_loop, synth

FILES = ["doppler_wheelbase_skid.sv", "doppler_nobuf.sv", "skid_harness.sv"]
BURST, STEP_MIN, STEP_MAX = 60, 655, 32768  # lag ~1% .. 50%
RECORD = ["sent_o", "recv_o", "err_o", "bp_o", "occ_o"]


def horizon(L, step):
    """Wheelbase horizon: cycle at which the buffer first fills (L-1 drops absorbed)."""
    return -((-(L - 1) * 65536) // step)  # ceil


def reference(step, burst, n, L=None):
    """Cycle-exact model of harness + DUT (L=None: no buffer). Rows: reset row, then n edges."""
    z = torch.zeros_like(step)
    acc, occ, sent, recv = z, z, z, z
    rows = {k: [z] for k in ("sent_o", "recv_o", "bp_o", "occ_o")}
    for _ in range(n):
        drop = (acc + step) >= 65536
        pv = sent < burst
        if L is None:
            push = pv & ~drop
            pop = push
        else:
            push = pv & (occ < L)
            pop = (occ > 0) & ~drop
        occ = occ + push.long() - pop.long()
        sent, recv, acc = sent + push.long(), recv + pop.long(), (acc + step) & 0xFFFF
        pv = sent < burst
        bp = (occ == L) if L is not None else (pv & ((acc + step) >= 65536))
        for k, v in (("sent_o", sent), ("recv_o", recv), ("bp_o", bp.long()), ("occ_o", occ)):
            rows[k].append(v)
    return {k: torch.stack(v) for k, v in rows.items()}


def first_true(x):  # first row index where x is 1, else -1
    hit = x.bool()
    idx = torch.where(hit.any(0), hit.float().argmax(0), torch.tensor(-1, device=x.device))
    return idx


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4096)
    ap.add_argument("--depths", type=int, nargs="+", default=[3], help="DEPTH_LOG2 values (L = 2^d)")
    ap.add_argument("--cycles", type=int, default=0, help="0 = enough for the 1%% lag horizon")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    half = a.lanes // 2
    n = a.cycles or horizon(2 ** max(a.depths), STEP_MIN) + 20
    research = {}
    with sf.session("gysim_skid", device=a.device) as s:
        progs = {d: synth(s, "skid_harness", FILES, {"DEPTH_LOG2": d, "NOBUF": 0}) for d in a.depths}
        nobuf = synth(s, "skid_harness", FILES, {"DEPTH_LOG2": 3, "NOBUF": 1})
        with s.stage("stimulus"):
            st = torch.linspace(STEP_MIN, STEP_MAX, half, device=dev).round().long()
            step = torch.cat([st, st])
            burst = torch.cat([torch.full((half,), 0xFFFF, device=dev), torch.full((half,), BURST, device=dev)])
            rst = torch.ones(n + 1, a.lanes, dtype=torch.int64, device=dev)
            rst[0] = 0
            stim = {"rst_n": rst, "skew_step_i": step.expand(n + 1, -1).contiguous(),
                    "burst_i": burst.expand(n + 1, -1).contiguous()}
        got = {d: sim_loop(s, progs[d], a.lanes, a.device, stim, RECORD,
                           name="sim" if len(a.depths) == 1 else f"sim_L{2 ** d}") for d in a.depths}
        got_nb = sim_loop(s, nobuf, a.lanes, a.device, stim, RECORD[:3], name="sim_nobuf")
        with s.stage("checker"):
            ref_nb = reference(step, burst, n)
            assert int(got_nb["err_o"].sum()) == 0, "no-buffer: out-of-order word"
            for k in ("sent_o", "recv_o"):
                assert torch.equal(got_nb[k], ref_nb[k].cpu()), f"no-buffer {k} != reference"
            nb_done = first_true(ref_nb["sent_o"][:, half:] >= BURST)
            for d in a.depths:
                L, g = 2 ** d, got[d]
                ref = reference(step, burst, n, L)
                assert int(g["err_o"].sum()) == 0, f"L={L}: out-of-order word"
                for k in ("sent_o", "recv_o", "bp_o", "occ_o"):
                    assert torch.equal(g[k], ref[k].cpu()), f"L={L}: {k} != reference"
                bp_first = first_true(g["bp_o"][:, :half].to(dev))
                h = horizon(L, st)
                want = torch.where(h <= n, h, torch.full_like(h, -1))
                assert torch.equal(bp_first, want), f"L={L}: backpressure != wheelbase horizon"
                done = first_true(ref["sent_o"][:, half:] >= BURST)
                research[f"L{L}"] = {
                    "horizon_exact_lanes": int((bp_first == want).sum()), "horizon_lanes": half,
                    "burst60_cycles_buf_mean": float(done.float().mean()),
                    "burst60_cycles_nobuf_mean": float(nb_done.float().mean()),
                    "burst60_cycles_by_lag": {f"{100 * x / 65536:.0f}%": [int(done[i]), int(nb_done[i])]
                                              for i, x in [(i, int(st[i])) for i in
                                                           torch.linspace(0, half - 1, 6).long().tolist()]},
                    "stream_throughput_mean": float(ref["recv_o"][-1, :half].float().mean() / n)}
        s.output(torch.stack([got[a.depths[0]]["recv_o"][-1], got_nb["recv_o"][-1]]))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"lanes": a.lanes, "cycles": n, "device": a.device, **research}, indent=1))
        print(json.dumps(research, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
