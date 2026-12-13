"""8-tap programmable FIR filter (signed 8-bit) fuzzed in gysim, under the stall finder.

    python -m wheelbase.stallfinder run examples/gysim_fir_stalls.py --loop sim -- --lanes 4096 --device cpu
"""
import argparse
import sys
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wheelbase.stallfinder as sf
from _gysim_comms import sim_loop, synth

TAPS, MASK = 8, (1 << 20) - 1


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4096)
    ap.add_argument("--cycles", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    L, n = a.lanes, a.cycles
    with sf.session("gysim_fir", device=a.device) as s:
        prog = synth(s, "fir8")
        with s.stage("stimulus"):
            g = torch.Generator().manual_seed(0)
            x = torch.randint(-128, 128, (n, L), generator=g)
            c = torch.randint(-128, 128, (TAPS, L), generator=g)  # each lane its own filter
            coef = ((c & 0xFF) << (8 * torch.arange(TAPS))[:, None]).sum(0)
            one, zero = torch.ones(1, L, dtype=torch.int64), torch.zeros(1, L, dtype=torch.int64)
            stim = {"rst": torch.cat([one, zero.expand(n, L)]), "x": torch.cat([zero, x & 0xFF]),
                    "coef_lo": (coef & 0xFFFFFFFF).expand(n + 1, L).contiguous(),
                    "coef_hi": (coef >> 32).expand(n + 1, L).contiguous()}
        got = sim_loop(s, prog, L, a.device, stim, ["y"])
        with s.stage("checker"):
            xp = torch.cat([torch.zeros(TAPS - 1, L, dtype=torch.int64), x])
            want = sum(c[k] * xp[TAPS - 1 - k: TAPS - 1 - k + n] for k in range(TAPS)) & MASK
            assert torch.equal(got["y"][1:], want), "fir mismatch"
        s.output(got["y"][-1])


if __name__ == "__main__":
    main(sys.argv[1:])
