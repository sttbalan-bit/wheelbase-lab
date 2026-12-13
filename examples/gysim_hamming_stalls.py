"""Hamming(7,4) x8 error-correcting decoder fuzzed in gysim, under the stall finder.

    python -m wheelbase.stallfinder run examples/gysim_hamming_stalls.py --loop sim -- --lanes 4096 --device cpu
"""
import argparse
import sys
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wheelbase.stallfinder as sf
from _gysim_comms import sim_loop, synth


def encode(d):  # d: int64 nibbles -> 7-bit codewords (bit k = position k+1)
    b = [(d >> i) & 1 for i in range(4)]
    p1, p2, p4 = b[0] ^ b[1] ^ b[3], b[0] ^ b[2] ^ b[3], b[1] ^ b[2] ^ b[3]
    return p1 | p2 << 1 | b[0] << 2 | p4 << 3 | b[1] << 4 | b[2] << 5 | b[3] << 6


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4096)
    ap.add_argument("--cycles", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    with sf.session("gysim_hamming", device=a.device) as s:
        prog = synth(s, "hamming74x8")
        with s.stage("stimulus"):
            # built on the sim device: on a T4 CPU-side generation was 94% of the test (64K lanes)
            dev = torch.device(a.device)
            g = torch.Generator(device=dev).manual_seed(0)
            d = torch.randint(0, 16, (a.cycles, a.lanes, 8), generator=g, device=dev)
            pos = torch.randint(0, 8, (a.cycles, a.lanes, 8), generator=g, device=dev)  # 7 = no error
            cw = encode(d) ^ torch.where(pos < 7, 1 << pos.clamp(max=6), 0)
            sh = torch.arange(8, device=dev)
            code = (cw << (7 * sh)).sum(-1)
            want_data = (d << (4 * sh)).sum(-1)
            want_fixed = ((pos < 7).long() << sh).sum(-1)
        got = sim_loop(s, prog, a.lanes, a.device, {"code": code}, ["data", "fixed"])
        with s.stage("checker"):
            assert torch.equal(got["data"], want_data.cpu()), "hamming data mismatch"
            assert torch.equal(got["fixed"], want_fixed.cpu()), "hamming fixed-flag mismatch"
        s.output(got["data"][-1])


if __name__ == "__main__":
    main(sys.argv[1:])
