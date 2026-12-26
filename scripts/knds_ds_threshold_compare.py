"""Read the de Sitter threshold map (knds_ds_threshold.py) against its one-line prediction.

    python scripts/knds_ds_threshold_compare.py MAP.jsonl

Prediction, fixed before the map ran: alpha = 2H, H = sqrt(Lambda/3), whatever the spin, so
this family crosses beta = 1/2 where kappa_-(a, Q, Lambda) = 4H. kappa_- moves with Lambda,
so that is solved as a root. The measured crossing is interpolated between the two samples
that bracket it; a row with no bracket says so instead of extrapolating.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bhsim.physics.kerr_de_sitter import KerrDeSitter


def q_ext(a, L):
    lo, hi = 0.0, 1.2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if "inner" in KerrDeSitter(1.0, a, L, Q=mid).horizons() else (lo, mid)
    return lo


def predicted(a, f):
    """Lambda where 2H / kappa_- = 1/2, by bisection in log Lambda."""
    def b(L):
        return 2 * np.sqrt(L / 3) / KerrDeSitter(1.0, a, L, Q=f * q_ext(a, L)).surface_gravity("inner")
    lo, hi = 1e-5, 2e-2
    if not b(lo) < 0.5 < b(hi):
        return float("nan")
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if b(mid) < 0.5 else (lo, mid)
    return float(np.sqrt(lo * hi))


def crossing(L, beta):
    for i in range(len(L) - 1):
        if beta[i] < 0.5 <= beta[i + 1]:
            t = (0.5 - beta[i]) / (beta[i + 1] - beta[i])      # beta ~ sqrt(L) here: linear in sqrt(L), not log L
            return float((L[i] ** 0.5 + t * (L[i + 1] ** 0.5 - L[i] ** 0.5)) ** 2)
    return float("nan")


if __name__ == "__main__":
    D = [json.loads(s) for s in open(sys.argv[1])]
    good = [d for d in D if d["ok"]]
    print(f"{len(D)} solves, {len(good)} with both grids agreeing")
    for d in D:
        if not d["ok"]:
            print("  NOT CONVERGED", {k: d[k] for k in ("a", "f", "L", "m", "dz", "alpha_2H")})
    if good:
        w = max(good, key=lambda d: abs(d["alpha_2H"] - 1))
        print(f"largest |alpha/2H - 1| = {abs(w['alpha_2H'] - 1):.1e} at a={w['a']} f={w['f']} L={w['L']} m={w['m']}")
    print("   a   Q/Qext  m  n   Lambda_c measured  predicted   ratio")
    for a, f, m in sorted({(d["a"], d["f"], d["m"]) for d in good}):
        r = sorted((d["L"], d["beta"]) for d in good if (d["a"], d["f"], d["m"]) == (a, f, m))
        c, p = crossing(*map(list, zip(*r))), predicted(a, f)
        print(f"  {a:<5} {f:<6} {m:+d} {len(r):2d}   " + (f"{c:.6f}" if c == c else "no bracket") + f"   {p:.6f}  {c / p:.4f}")
