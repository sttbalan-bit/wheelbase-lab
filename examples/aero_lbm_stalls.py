"""2D airflow past a NACA 0012 airfoil at several angles of attack (D2Q9 lattice-Boltzmann),
under the stall finder. The loop batches M angle cases into one tensor per time step.

    python -m wheelbase.stallfinder run examples/aero_lbm_stalls.py --loop solve -- --device cpu
    python examples/aero_lbm_stalls.py --self-check      # batched == one-at-a-time, physics sane
"""
import argparse
import math
import sys

import torch
import wheelbase.stallfinder as sf

CX = [0, 1, 0, -1, 0, 1, -1, -1, 1]
CY = [0, 0, 1, 0, -1, 1, 1, -1, -1]
W9 = [4 / 9] + [1 / 9] * 4 + [1 / 36] * 4
OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]


def airfoil_masks(angles_deg, H, W, chord):
    """Solid mask [B, H, W]: NACA 0012 rotated nose-up by each angle about its quarter chord."""
    y, x = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    xq, yq = W * 0.3, H / 2
    out = []
    for a in angles_deg:
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        dx, dy = x - xq, y - yq
        s = (dx * ca - dy * sa + chord / 4) / chord
        ya = dx * sa + dy * ca
        sc = s.clamp(0, 1)
        yt = 5 * 0.12 * (0.2969 * sc.sqrt() - 0.1260 * sc - 0.3516 * sc**2 + 0.2843 * sc**3 - 0.1015 * sc**4) * chord
        out.append((s >= 0) & (s <= 1) & (ya.abs() <= yt))
    return torch.stack(out)


def feq(rho, ux, uy, cx, cy, w):
    cu = 3 * (cx * ux[:, None] + cy * uy[:, None])
    return w * rho[:, None] * (1 + cu + 0.5 * cu**2 - 1.5 * (ux**2 + uy**2)[:, None])


def solve(angles, H, W, chord, steps, u_in, tau, device):
    """Return mean lift (y-force) per angle over the last third of the run, and mass drift."""
    cx = torch.tensor(CX, dtype=torch.float32, device=device)[:, None, None]
    cy = torch.tensor(CY, dtype=torch.float32, device=device)[:, None, None]
    w = torch.tensor(W9, dtype=torch.float32, device=device)[:, None, None]
    solid = airfoil_masks(angles, H, W, chord).to(device)
    B = solid.shape[0]
    fluid = ~solid
    # populations entering a solid node from a fluid neighbour (momentum-exchange force)
    inlink = torch.stack([solid & torch.roll(fluid, (CY[i], CX[i]), (-2, -1)) for i in range(9)], 1).float()
    ones = torch.ones(B, H, W, device=device)
    f = feq(ones, ones * u_in, ones * 0, cx, cy, w)
    f_in = feq(torch.ones(B, H, device=device), torch.full((B, H), u_in, device=device),
               torch.zeros(B, H, device=device), cx[..., 0], cy[..., 0], w[..., 0])
    m0, lift = f.sum(), torch.zeros(B, device=device)
    for t in range(steps):
        rho = f.sum(1)
        ux, uy = (f * cx).sum(1) / rho, (f * cy).sum(1) / rho
        f = f - (f - feq(rho, ux, uy, cx, cy, w)) / tau
        f = torch.stack([torch.roll(f[:, i], (CY[i], CX[i]), (-2, -1)) for i in range(9)], 1)
        if t >= steps * 2 // 3:
            lift += 2 * (f * inlink * cy).sum((1, 2, 3))
        f = torch.where(solid[:, None], f[:, OPP], f)
        f[..., 0] = f_in
        f[..., -1] = f[..., -2]
    return lift / (steps - steps * 2 // 3), float((f.sum() - m0).abs() / m0)


def check(angles, lift, drift):
    L = lift.tolist()
    assert all(math.isfinite(v) for v in L), "non-finite lift"
    assert drift < 0.05, f"mass drift {drift:.3f}"
    # shortcut: coarse grid (chord 32 cells) makes lift staircase with angle, so check the trend
    # (correlation) rather than strict monotonicity; use a finer grid for real aerodynamics.
    r = float(torch.corrcoef(torch.tensor([angles, L]))[0, 1])
    assert r > 0.9, f"lift does not rise with angle (r={r:.2f}): {L}"
    big = max(abs(v) for v in L)
    assert all(abs(L[i] + L[-1 - i]) < 0.1 * big for i in range(len(L) // 2)), "lift not odd in angle"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=16)
    ap.add_argument("--H", type=int, default=48)
    ap.add_argument("--W", type=int, default=128)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args(argv)
    angles = [-10 + 20 * i / (a.cases - 1) for i in range(a.cases)]
    kw = dict(H=a.H, W=a.W, chord=a.W / 4, steps=a.steps, u_in=0.1, tau=0.6, device=a.device)
    if a.self_check:
        one = torch.cat([solve([g], **kw)[0] for g in angles])
        many, drift = solve(angles, **kw)
        check(angles, many, drift)
        diff = float((one - many).abs().max() / many.abs().max())
        assert diff < 1e-4, f"batched != one-at-a-time ({diff:.2e})"
        print(f"self-check ok: lift {many.min():.4f}..{many.max():.4f}, drift {drift:.2e}, batch diff {diff:.1e}")
        return
    with sf.session("aero_lbm", device=a.device) as s:
        with s.loop("solve", cycles=a.cases, m=1) as lp:
            parts = [solve(angles[i:i + lp.m], **kw) for i in range(0, a.cases, lp.m)]
        with s.stage("checker"):
            lift = torch.cat([p[0] for p in parts]).cpu()
            check(angles, lift, max(p[1] for p in parts))
        # shortcut: batched float sums differ in the last bits (~1e-6 rel), so the digest compares
        # lift rounded to 1e-4 absolute (~0.3% of max lift); a value on a rounding edge can still flip.
        s.output(torch.round(lift * 1e4).to(torch.int64))


if __name__ == "__main__":
    main(sys.argv[1:])
