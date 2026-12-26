"""Where the de Sitter dipole restores censorship for a SPINNING charged hole.

    python -u scripts/knds_ds_threshold.py OUT.jsonl SPINS QFRACS LAMBDAS [MS] [WORKERS]

Coupled gravito-electromagnetic Kerr-Newman-de Sitter. For each (a, Q/Q_ext,
Lambda, m) the mode nearest -2iH, H = sqrt(Lambda/3), is found by shift-invert on
two grids that differ in n_r, n_u AND where the radius is cut; a point counts
only if both agree. beta <= alpha/kappa_- is an UPPER bound from this one family,
so "beta < 1/2" is a sound verdict and "> 1/2" says only that this family does
not restore censorship.

One JSON line per solve, flushed; points already in OUT are skipped.
"""
import json
import os
import resource
import sys
import time
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, ".")
from bhsim.physics.kerr_de_sitter import KerrDeSitter
from bhsim.physics.knds_qnm2d import KNdS2DQNM

GRIDS = ((56, 12, (0.5,)), (48, 14, (0.3, 0.7)))
# At Q/Q_ext = 0.999 (Lambda = 2e-4..7e-4) all 40 solves on those grids disagreed. The map
# z ~ 1 - r+/r leaves everything beyond r = 10, where a de Sitter mode lives, in z > 0.9, so
# KNDS_CUTS="40:12:0.5,0.9,0.975;36:14:0.4,0.8,0.95" puts the cuts there instead.
if os.environ.get("KNDS_CUTS"):
    GRIDS = tuple((int(g.split(":")[0]), int(g.split(":")[1]), tuple(float(c) for c in g.split(":")[2].split(",")))
                  for g in os.environ["KNDS_CUTS"].split(";"))


def q_ext(a, L):
    lo, hi = 0.0, 1.2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if "inner" in KerrDeSitter(1.0, a, L, Q=mid).horizons() else (lo, mid)
    return lo


def solve(t):
    a, f, L, m = t
    t0, c0 = time.time(), time.process_time()
    Q, H = f * q_ext(a, L), np.sqrt(L / 3)
    bg = KerrDeSitter(1.0, a, L, Q=Q)
    # offset: an exact hit on the eigenvalue makes the shifted matrix singular
    sig = -2j * H * (1 + 1e-3) + 1e-3 * H
    found = []
    for n_r, n_u, cut in GRIDS:
        e = KNdS2DQNM(max(a, 1e-12), Q, L, m, splits=cut).near(sig, n_r, n_u, k=6)
        found.append(e[np.argsort(abs(e - sig))])
    z = found[0][0]
    dz = float(np.min(abs(found[1] - z)))
    km = float(bg.surface_gravity("inner"))
    return dict(a=a, f=f, L=L, m=m, Q=Q, re=z.real, im=z.imag, dz=dz, kappa=km,
                alpha_2H=-z.imag / (2 * H), beta=-z.imag / km, ok=bool(dz < 1e-3 * H),
                near=[[float(v.real), float(v.imag)] for v in found[0]],
                wall=time.time() - t0, cpu=time.process_time() - c0,
                gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576)


if __name__ == "__main__":
    out = sys.argv[1]
    A, F, LL = ([float(v) for v in s.split(",")] for s in sys.argv[2:5])
    MS = [int(v) for v in (sys.argv[5] if len(sys.argv) > 5 else "0,1").split(",")]
    nw = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    done = set()
    if os.path.exists(out):
        done = {(d["a"], d["f"], d["L"], d["m"]) for d in map(json.loads, open(out))}
    todo = [t for t in ((a, f, L, m) for a in A for f in F for L in LL for m in MS) if t not in done]
    print(f"{len(todo)} to do, {len(done)} already done", flush=True)
    # one process per solve, so gb is that solve's own peak
    with get_context("spawn").Pool(nw, maxtasksperchild=1) as pool, open(out, "a") as fh:
        for d in pool.imap_unordered(solve, todo):
            fh.write(json.dumps(d) + "\n"); fh.flush()
            print(f"a={d['a']} Q/Qext={d['f']} L={d['L']} m={d['m']:+d}: w={d['re']:+.8f}{d['im']:+.8f}i "
                  f"dz={d['dz']:.0e} alpha/2H={d['alpha_2H']:.6f} beta<={d['beta']:.5f} ok={d['ok']} "
                  f"| {d['wall']:.0f}s wall {d['cpu']:.0f}s cpu {d['gb']:.2f} GB", flush=True)
    print("ALL_DONE", flush=True)
