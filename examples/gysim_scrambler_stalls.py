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


def keystream_table(device):
    """[128, 127] keystream bits for every 7-bit seed (row 0 unused); x^7+x^4+1 has period 127."""
    x, bits = torch.arange(128, device=device), []
    for _ in range(127):
        fb = ((x >> 6) ^ (x >> 3)) & 1
        bits.append(fb)
        x = ((x << 1) | fb) & 0x7F
    return torch.stack(bits, 1)


def reference(seed, en, din):
    """Vectorised over lanes and cycles (no per-cycle loop): out = din ^ keystream byte, where the
    byte index is the count of enabled cycles so far; dout holds (from 0) while en = 0."""
    n, L = din.shape
    k8 = torch.arange(8, device=din.device)
    j = (8 * (en.cumsum(0) - 1).clamp(min=0))[..., None] + k8  # keystream bit indices [n, L, 8]
    kb = (keystream_table(din.device)[seed[None, :, None], j % 127] << k8).sum(-1)
    t = torch.arange(n, device=din.device)[:, None].expand(n, L)
    last = torch.where(en == 1, t, -1).cummax(0).values  # last enabled cycle, -1 = none yet
    held = (din ^ kb).gather(0, last.clamp(min=0))
    return torch.where(last >= 0, held, 0)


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
            dev = torch.device(a.device)  # stimulus and checker on the sim device
            g = torch.Generator(device=dev).manual_seed(0)
            seed = torch.randint(1, 128, (L,), generator=g, device=dev)
            en = (torch.rand(n, L, generator=g, device=dev) < 0.9).long()
            din = torch.randint(0, 256, (n, L), generator=g, device=dev)
            one = torch.ones(1, L, dtype=torch.int64, device=dev)
            zero = torch.zeros(1, L, dtype=torch.int64, device=dev)
            stim = {"rst": torch.cat([one, zero.expand(n, L)]), "en": torch.cat([zero, en]),
                    "seed": seed.expand(n + 1, L).contiguous(), "din": torch.cat([zero, din])}
        got = sim_loop(s, prog, L, a.device, stim, ["dout"])
        with s.stage("checker"):
            assert torch.equal(got["dout"][1:], reference(seed, en, din).cpu()), "scrambler mismatch"
        s.output(got["dout"][-1])


if __name__ == "__main__":
    main(sys.argv[1:])
