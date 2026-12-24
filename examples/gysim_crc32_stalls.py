#!/usr/bin/env python3
"""gysim CRC32 fuzz workload instrumented with wheelbase.stallfinder.

Supports clean A/B comparison of the two largest stalls exposed by stallfinder:
  - Baseline (default): fresh YoWASP-Yosys synth + per-lane Python zlib.crc32 checker.
  - --cache-synth     : content-addressed disk cache for the synthesized netlist JSON
                        (eliminates ~78 s cold synthesis on repeat processes).
  - --vec-checker     : vectorized 256-entry IEEE 802.3 LUT checker on target device
                        (eliminates the 262k-lane Python checker loop, ~59% warm share on T4).

Run via the stallfinder CLI (using gysim's venv):
  python -m wheelbase.stallfinder run examples/gysim_crc32_stalls.py \
    --repeats 5 --sweep-m 1 4 16 --holdout 65 --loop sim \
    --out results/stalls_crc32_cpu.json -- --lanes 4096 --device cpu
"""

from __future__ import annotations

import argparse
import hashlib
import zlib
from pathlib import Path

import wheelbase.stallfinder as sf

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "build" / "gysim_crc32_stalls"

CRC32_VERILOG = """\
module crc32_byte (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        en,
  input  wire [7:0]  data_in,
  output wire [31:0] crc_out
);
  reg [31:0] crc;
  integer i;
  reg [31:0] nxt;
  always @(*) begin
    nxt = crc ^ {24'd0, data_in};
    for (i = 0; i < 8; i = i + 1)
      nxt = nxt[0] ? ((nxt >> 1) ^ 32'hEDB88320) : (nxt >> 1);
  end
  always @(posedge clk or negedge rst_n)
    if (!rst_n) crc <= 32'hFFFFFFFF;
    else if (en) crc <= nxt;
  assign crc_out = ~crc;
endmodule
"""

_PROG_CACHE: dict[str, object] = {}
_CRC32_LUT_PY: list[int] | None = None
_CRC32_LUT_TORCH: dict[str, object] = {}


def _crc32_lut_list() -> list[int]:
    global _CRC32_LUT_PY
    if _CRC32_LUT_PY is None:
        table: list[int] = []
        for i in range(256):
            c = i
            for _ in range(8):
                c = ((c >> 1) ^ 0xEDB88320) if (c & 1) else (c >> 1)
            table.append(c & 0xFFFFFFFF)
        _CRC32_LUT_PY = table
    return _CRC32_LUT_PY


def _crc32_lut_tensor(torch, device: str):
    key = str(device)
    if key not in _CRC32_LUT_TORCH:
        _CRC32_LUT_TORCH[key] = torch.tensor(
            _crc32_lut_list(), dtype=torch.int64, device=device
        )
    return _CRC32_LUT_TORCH[key]


def _build_crc32(cache_synth: bool = False):
    """Synthesize and compile crc32_byte once per process (optional disk cache for netlist)."""
    cache_key = f"crc32_byte_{int(cache_synth)}"
    if cache_key in _PROG_CACHE:
        return _PROG_CACHE[cache_key]
    from gysim import compile_netlist, synth_global_aig

    BUILD.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(CRC32_VERILOG.encode("utf-8")).hexdigest()[:12]
    src = BUILD / f"crc32_byte_{digest}.v"
    if not src.exists():
        src.write_text(CRC32_VERILOG, encoding="utf-8")
    out_json = BUILD / f"crc32_byte_{digest}.json"

    if cache_synth and out_json.exists():
        netlist_path = out_json
    else:
        netlist_path = synth_global_aig([src], "crc32_byte", out_json)

    prog = compile_netlist(netlist_path, "crc32_byte")
    _PROG_CACHE[cache_key] = prog
    return prog


def _check_python_zlib(data, got, lanes: int) -> None:
    import torch

    got_cpu = got.detach().cpu().to(torch.int64).tolist()
    data_t = data.detach().cpu().transpose(0, 1).to(torch.uint8).contiguous().numpy()
    for lane in range(lanes):
        exp = zlib.crc32(data_t[lane].tobytes()) & 0xFFFFFFFF
        act = got_cpu[lane] & 0xFFFFFFFF
        if act != exp:
            raise AssertionError(
                f"CRC32 mismatch on lane {lane}: got {act:#010x}, expected {exp:#010x}"
            )


def _check_vectorized_lut(data, got, device: str) -> None:
    """Bit-exact IEEE 802.3 CRC32 reference using a 256-entry LUT in PyTorch."""
    import torch

    lut = _crc32_lut_tensor(torch, device)
    data_dev = data.to(device=device, dtype=torch.int64)
    crc = torch.full((data_dev.shape[1],), 0xFFFFFFFF, dtype=torch.int64, device=device)
    for t in range(data_dev.shape[0]):
        idx = (crc ^ data_dev[t]) & 0xFF
        crc = (crc >> 8) ^ lut[idx]
    exp = crc ^ 0xFFFFFFFF
    act = got.to(device=device, dtype=torch.int64) & 0xFFFFFFFF
    if not torch.equal(act, exp):
        bad = int(torch.nonzero(act != exp, as_tuple=False)[0].item())
        raise AssertionError(
            f"CRC32 mismatch on lane {bad}: got {int(act[bad]):#010x}, expected {int(exp[bad]):#010x}"
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="gysim CRC32 stallfinder harness")
    ap.add_argument("--lanes", type=int, default=4096)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--cycles", type=int, default=65)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--cache-synth",
        action="store_true",
        help="reuse content-addressed synthesized netlist JSON on disk when present",
    )
    ap.add_argument(
        "--vec-checker",
        action="store_true",
        help="use vectorized 256-entry LUT CRC32 checker instead of per-lane Python zlib loop",
    )
    a = ap.parse_args(argv)

    import torch
    from gysim import PackedSim

    tag = f"gysim_crc32_L{a.lanes}"
    if a.cache_synth or a.vec_checker:
        opts = []
        if a.cache_synth:
            opts.append("cache")
        if a.vec_checker:
            opts.append("vec")
        tag += "_" + "_".join(opts)

    with sf.session(tag, device=a.device) as s:
        with s.stage("synth"):
            prog = _build_crc32(cache_synth=a.cache_synth)

        with s.stage("setup"):
            g = torch.Generator().manual_seed(a.seed)
            data = torch.randint(0, 256, (a.cycles, a.lanes), generator=g, dtype=torch.long)
            en = torch.ones((a.cycles, a.lanes), dtype=torch.long)
            sim = PackedSim(prog, a.lanes, a.device)
            sim.set("rst_n", 0)
            sim.cycle()
            sim.set("rst_n", 1)

        with s.loop("sim", cycles=a.cycles, m=a.cycles) as lp:
            for c0 in range(0, a.cycles, lp.m):
                c1 = min(a.cycles, c0 + lp.m)
                sim.run({"en": en[c0:c1], "data_in": data[c0:c1]}, clock="clk")
            got = sim.get("crc_out")

        with s.stage("checker"):
            if a.vec_checker:
                _check_vectorized_lut(data, got, a.device)
            else:
                _check_python_zlib(data, got, a.lanes)

        s.output(got)


if __name__ == "__main__":
    main()
