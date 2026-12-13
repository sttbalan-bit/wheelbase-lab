"""Doppler wheelbase skid buffer (user designs: original and retimed) vs a no-buffer baseline, in gysim.

Every lane gets its own consumer lag (1%..50% dropped cycles). Half the lanes stream forever
(backpressure-horizon test), half send a 60-word burst (with vs without buffer speed test).
Checks, every lane: in-order delivery (harness scoreboard) and backpressure starting exactly at the
wheelbase horizon ceil((L-1) * 2^16 / step) (+1 for the retimed design, whose stall is registered).
Every recorded signal must also equal a Python reference model on a fixed sample of up to 4096 lanes
(the step-by-step model is the slow part, so its cost stays flat as lanes grow).

    python -m wheelbase.stallfinder run examples/gysim_skid_stalls.py --loop sim -- --device cpu
    python examples/gysim_skid_stalls.py --designs orig retimed --depths 2 3 4 5 --out results/skid_research_cpu.json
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

FILES = ["doppler_wheelbase_skid.sv", "doppler_wheelbase_skid_min.sv", "doppler_nobuf.sv", "skid_harness.sv"]
BURST, STEP_MIN, STEP_MAX = 60, 655, 32768  # lag ~1% .. 50%
RECORD = ["sent_o", "recv_o", "err_o", "bp_o", "occ_o"]
REF_LANES = 4096


def horizon(L, step):
    """Wheelbase horizon: cycle at which the buffer first fills (L-1 drops absorbed)."""
    return -((-(L - 1) * 65536) // step)  # ceil


def reference(step, burst, n, L=None, retimed=False):
    """Cycle-exact model of harness + DUT (L=None: no buffer). Rows: reset row, then n edges."""
    z = torch.zeros_like(step)
    acc, occ, sent, recv, drop_q = z, z, z, z, z.bool()
    rows = {k: [z] for k in ("sent_o", "recv_o", "bp_o", "occ_o")}
    for _ in range(n):
        drop = (acc + step) >= 65536
        stall = drop_q if retimed else drop
        pv = sent < burst
        if L is None:
            push = pv & ~drop
            pop = push
        else:
            push = pv & (occ < L)
            pop = (occ > 0) & ~stall
        occ = occ + push.long() - pop.long()
        sent, recv, acc, drop_q = sent + push.long(), recv + pop.long(), (acc + step) & 0xFFFF, drop
        pv = sent < burst
        bp = (occ == L) if L is not None else (pv & ((acc + step) >= 65536))
        for k, v in (("sent_o", sent), ("recv_o", recv), ("bp_o", bp.long()), ("occ_o", occ)):
            rows[k].append(v)
    return {k: torch.stack(v) for k, v in rows.items()}


def first_true(x):  # first row index where x is 1, else -1
    hit = x.bool()
    return torch.where(hit.any(0), hit.float().argmax(0), torch.tensor(-1, device=x.device))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4096)
    ap.add_argument("--designs", nargs="+", default=["orig"], choices=["orig", "retimed"])
    ap.add_argument("--depths", type=int, nargs="+", default=[3], help="DEPTH_LOG2 values (L = 2^d)")
    ap.add_argument("--cycles", type=int, default=0, help="0 = enough for the 1%% lag horizon")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    half = a.lanes // 2
    n = a.cycles or horizon(2 ** max(a.depths), STEP_MIN) + 21
    combos = [(des, d) for des in a.designs for d in a.depths]
    research = {}
    with sf.session("gysim_skid", device=a.device) as s:
        progs = {(des, d): synth(s, "skid_harness", FILES, {"DEPTH_LOG2": d, "NOBUF": 0,
                                                            "RETIMED": int(des == "retimed")})
                 for des, d in combos}
        nobuf = synth(s, "skid_harness", FILES, {"DEPTH_LOG2": 3, "NOBUF": 1, "RETIMED": 0})
        with s.stage("stimulus"):
            st = torch.linspace(STEP_MIN, STEP_MAX, half, device=dev).round().long()
            step = torch.cat([st, st])
            burst = torch.cat([torch.full((half,), 0xFFFF, device=dev), torch.full((half,), BURST, device=dev)])
            rst = torch.ones(n + 1, a.lanes, dtype=torch.int64, device=dev)
            rst[0] = 0
            stim = {"rst_n": rst, "skew_step_i": step.expand(n + 1, -1), "burst_i": burst.expand(n + 1, -1)}
            # fixed reference sample, spread over both halves (streaming and burst lanes)
            idx = torch.linspace(0, a.lanes - 1, min(REF_LANES, a.lanes), device=dev).round().long().unique()
        got_nb = sim_loop(s, nobuf, a.lanes, a.device, stim, RECORD[:3], name="sim_nobuf")
        with s.stage("checker"):
            assert int(got_nb["err_o"][-1].sum()) == 0, "no-buffer: out-of-order word"
            ref_nb = reference(step[idx], burst[idx], n)
            for k in ("sent_o", "recv_o"):
                assert torch.equal(got_nb[k][:, idx.cpu()], ref_nb[k].cpu()), f"no-buffer {k} != reference"
            nb_done = first_true(got_nb["sent_o"][:, half:] >= BURST)
            digest = [got_nb["recv_o"][-1]]
            del got_nb, ref_nb
        for des, d in combos:  # one design at a time, checked then freed: memory stays one design deep
            L, tag = 2 ** d, f"{des}_L{2 ** d}"
            g = sim_loop(s, progs[(des, d)], a.lanes, a.device, stim, RECORD,
                         name="sim" if len(combos) == 1 else f"sim_{tag}")
            with s.stage("checker"):
                assert int(g["err_o"][-1].sum()) == 0, f"{tag}: out-of-order word"
                ref = reference(step[idx], burst[idx], n, L, retimed=des == "retimed")
                for k in ("sent_o", "recv_o", "bp_o", "occ_o"):
                    assert torch.equal(g[k][:, idx.cpu()], ref[k].cpu()), f"{tag}: {k} != reference"
                bp_first = first_true(g["bp_o"][:, :half])
                h = horizon(L, st.cpu()) + (1 if des == "retimed" else 0)
                want = torch.where(h <= n, h, torch.full_like(h, -1))
                assert torch.equal(bp_first, want), f"{tag}: backpressure != wheelbase horizon"
                done = first_true(g["sent_o"][:, half:] >= BURST)
                pick = torch.linspace(0, half - 1, 6).long().tolist()
                research[tag] = {
                    "horizon_exact_lanes": int((bp_first == want).sum()), "horizon_lanes": half,
                    "horizon_formula": "ceil((L-1)*2^16/step)" + (" + 1" if des == "retimed" else ""),
                    "burst60_cycles_buf_mean": float(done.float().mean()),
                    "burst60_cycles_nobuf_mean": float(nb_done.float().mean()),
                    "burst60_cycles_by_lag": {f"{100 * int(st[i]) / 65536:.0f}%": [int(done[i]), int(nb_done[i])]
                                              for i in pick},
                    "stream_throughput_mean": float(g["recv_o"][-1, :half].float().mean() / n)}
                digest.insert(0, g["recv_o"][-1])
                del g, ref
        s.output(torch.stack(digest))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"lanes": a.lanes, "cycles": n, "device": a.device,
                                           "ref_lanes": int(idx.numel()), **research}, indent=1))
        print(json.dumps({k: (v["horizon_exact_lanes"], v["horizon_lanes"]) for k, v in research.items()}))


if __name__ == "__main__":
    main(sys.argv[1:])
