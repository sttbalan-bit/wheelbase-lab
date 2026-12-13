"""802.11-style scrambler (x^7+x^4+1, byte per clock) fuzzed in gysim, under the stall finder.

    python -m wheelbase.stallfinder run examples/gysim_scrambler_stalls.py --loop sim -- --lanes 4096 --device cpu
"""
import argparse
import sys
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import wheelbase.stallfinder as sf
from _gysim_comms import sim_loop, synth


def reference(seed, en, din):  # vectorised over lanes; rows after the reset row
    st, out, hold = seed.clone(), [], torch.zeros_like(seed)
    for e, d in zip(en, din):
        x, o = st.clone(), torch.zeros_like(st)
        for k in range(8):
            fb = ((x >> 6) ^ (x >> 3)) & 1
            o |= (((d >> k) & 1) ^ fb) << k
            x = ((x << 1) | fb) & 0x7F
        st = torch.where(e == 1, x, st)
        hold = torch.where(e == 1, o, hold)
        out.append(hold)
    return torch.stack(out)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4096)
    ap.add_argument("--cycles", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    L, n = a.lanes, a.cycles
    with sf.session("gysim_scrambler", device=a.device) as s:
        prog = synth(s, "scrambler")
        with s.stage("stimulus"):
            g = torch.Generator().manual_seed(0)
            seed = torch.randint(1, 128, (L,), generator=g)
            en = (torch.rand(n, L, generator=g) < 0.9).long()
            din = torch.randint(0, 256, (n, L), generator=g)
            one, zero = torch.ones(1, L, dtype=torch.int64), torch.zeros(1, L, dtype=torch.int64)
            stim = {"rst": torch.cat([one, zero.expand(n, L)]), "en": torch.cat([zero, en]),
                    "seed": seed.expand(n + 1, L).contiguous(), "din": torch.cat([zero, din])}
        got = sim_loop(s, prog, L, a.device, stim, ["dout"])
        with s.stage("checker"):
            assert torch.equal(got["dout"][1:], reference(seed, en, din)), "scrambler mismatch"
        s.output(got["dout"][-1])


if __name__ == "__main__":
    main(sys.argv[1:])
