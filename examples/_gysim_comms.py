"""Shared bits for the gysim communication-block stall examples (synth + chunked sim loop)."""
import hashlib
import pickle
from pathlib import Path

import torch
import gysim.compile
from gysim import PackedSim, compile_netlist, synth_global_aig

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build" / "gysim_comms"


def synth(s, top):
    """Yosys netlist cached by a hash of the Verilog source: an unchanged design skips Yosys."""
    src = HERE / "hdl" / f"{top}.v"
    out = BUILD / f"{top}-{hashlib.sha256(src.read_bytes()).hexdigest()[:16]}.json"
    with s.stage("synth"):
        if not out.exists():
            tmp = out.with_suffix(".tmp.json")  # write-then-rename: a killed run leaves no half file
            synth_global_aig([src], top, tmp)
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


def sim_loop(s, prog, lanes, device, stim, record):
    """Run all rows of `stim` in chunks of the loop's M; return recorded [rows, lanes] on CPU."""
    with s.stage("setup"):
        sim = PackedSim(prog, lanes, device)
        stim = {k: v.to(device) for k, v in stim.items()}
    n = next(iter(stim.values())).shape[0]
    with s.loop("sim", cycles=n, m=n) as lp:
        outs = [sim.run({k: v[i:i + lp.m] for k, v in stim.items()}, clock="clk", record=record)
                for i in range(0, n, lp.m)]
        return {r: torch.cat([o[r] for o in outs]).cpu() for r in record}
