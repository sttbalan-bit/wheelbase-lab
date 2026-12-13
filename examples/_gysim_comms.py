"""Shared bits for the gysim communication-block stall examples (synth + chunked sim loop)."""
import hashlib
import pickle
from pathlib import Path

import torch
import gysim.compile
from gysim import PackedSim, compile_netlist, synth_global_aig

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build" / "gysim_comms"


def synth(s, top, files=None, params=None):
    """Yosys netlist cached by a hash of the sources and params: an unchanged design skips Yosys."""
    srcs = [HERE / "hdl" / f for f in (files or [f"{top}.v"])]
    h = hashlib.sha256(b"".join(p.read_bytes() for p in srcs) + repr(sorted((params or {}).items())).encode())
    out = BUILD / f"{top}-{h.hexdigest()[:16]}.json"
    with s.stage("synth"):
        if not out.exists():
            tmp = out.with_suffix(".tmp.json")  # write-then-rename: a killed run leaves no half file
            synth_global_aig(srcs, top, tmp, params=params)
            tmp.replace(out)
    # compiled Program cached too, keyed by the netlist and the gysim compiler source (a compiler
    # change invalidates it); the pickle is written by this script only, never downloaded
    key = hashlib.sha256(out.read_bytes() + Path(gysim.compile.__file__).read_bytes()).hexdigest()[:16]
    pk = BUILD / f"{top}-{key}.prog.pkl"
    with s.stage("compile"):
        if pk.exists():
            return pickle.loads(pk.read_bytes())
        prog = compile_netlist(out)
        tmp = pk.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(prog))
        tmp.replace(pk)
        return prog


def sim_loop(s, prog, lanes, device, stim, record, name="sim"):
    """Run all rows of `stim` in chunks of the loop's M; return recorded [rows, lanes] on CPU."""
    with s.stage("setup" if name == "sim" else f"setup_{name}"):
        sim = PackedSim(prog, lanes, device)
        stim = {k: v.to(device) for k, v in stim.items()}
    n = next(iter(stim.values())).shape[0]
    with s.loop(name, cycles=n, m=n) as lp:
        outs = []
        for i in range(0, n, lp.m):  # each chunk's records go to the CPU at once: GPU holds one chunk
            o = sim.run({k: v[i:i + lp.m] for k, v in stim.items()}, clock="clk", record=record)
            outs.append({r: o[r].cpu() for r in record})
        return {r: torch.cat([o[r] for o in outs]) for r in record}
