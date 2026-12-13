"""gysim crc32_fuzz under the stall finder (mirrors gpu-yosys-sim/examples/crc32_fuzz.py).

    python -m wheelbase.stallfinder run examples/gysim_crc32_stalls.py --loop sim -- --lanes 4096 --device cpu
"""
import argparse
import zlib
from pathlib import Path

import torch
import wheelbase.stallfinder as sf
import gysim
from gysim import PackedSim, compile_netlist, synth_global_aig

ROOT = Path(gysim.__file__).resolve().parents[1]  # editable install: the gpu-yosys-sim checkout
MAXLEN = 64


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=4096)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    lanes = a.lanes
    with sf.session("gysim_crc32", device=a.device) as s:
        with s.stage("synth"):
            prog = compile_netlist(synth_global_aig([ROOT / "examples" / "crc32.v"], "crc32",
                                                    ROOT / "build" / "examples" / "crc32.json"))
        with s.stage("setup"):
            sim = PackedSim(prog, lanes, a.device)
            g = torch.Generator().manual_seed(0)
            length = torch.randint(0, MAXLEN + 1, (lanes,), generator=g)
            data = torch.randint(0, 256, (MAXLEN, lanes), generator=g)
            cyc = torch.arange(MAXLEN)[:, None]
            z = torch.zeros(1, lanes, dtype=torch.int64)
            stim = {"rst": torch.cat([torch.ones(1, lanes, dtype=torch.int64), torch.zeros(MAXLEN, lanes, dtype=torch.int64)]),
                    "en": torch.cat([z, (cyc < length).long()]),
                    "data": torch.cat([z, data])}
        with s.loop("sim", cycles=MAXLEN + 1, m=MAXLEN + 1) as lp:
            for i in range(0, MAXLEN + 1, lp.m):
                out = sim.run({k: v[i:i + lp.m] for k, v in stim.items()}, clock="clk", record=["crc"])
            got = out["crc"][-1].cpu()
        with s.stage("checker"):
            d = data.T.tolist()
            expect = torch.tensor([zlib.crc32(bytes(d[l][: int(length[l])])) for l in range(lanes)], dtype=torch.int64)
            assert int((got != expect).sum()) == 0, "crc mismatch vs zlib"
        s.output(got)
