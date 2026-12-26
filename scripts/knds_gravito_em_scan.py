"""The coupled gravito-electromagnetic Kerr-Newman-de Sitter censorship scan.

    python scripts/knds_gravito_em_scan.py 0.02 0.995 0,0.1,0.2,0.3,0.45,0.6,0.75,0.9
    python scripts/knds_gravito_em_scan.py 0.02 0.995 0.22,0.24 56:12,72:16,88:14
                                                          # several minutes a job

beta = alpha / kappa_- at Q = QFRAC * Q_ext(a), alpha the least damping over
m = MLIST (default 0..6) and the complete spectrum in l >= 2 at each. The
table on the experiments page is this script at Q/Q_ext = 0.995 and 0.999.

MODES ARE ACCEPTED ONLY ACROSS GRIDS DIFFERING IN BOTH n_r AND n_u. Varying
n_r alone is not enough here: 1/alpha_- = 3(rb^2 M - rb Q^2) - Q^2 rb* vanishes
on the equator at r = 4Q^2/3, inside [r+, rc] once a != 0, and beside that pole
the grid invents weakly damped modes that converge in n_r at fixed n_u. At
a = 0.2, Q/Q_ext = 0.995 two of them agreed to six figures across n_r = 56, 72,
88 and would have put beta at 0.139 instead of 0.540 -- erasing the violation
this scan measures -- while moving to -0.052i at n_u = 14, -0.087i at 16 and a
GROWING +0.0174i at 10. `checks.py` keeps that artefact as a standing guard.

The electromagnetic dipole (l = 1) IS in the coupled system: it reproduces the spherical
solver's dipole to 5.2e-8 (`checks.py`). An earlier version of this docstring denied it.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, ".")
from bhsim.physics.kerr_de_sitter import KerrDeSitter
from bhsim.physics.knds_qnm2d import KNdS2DQNM

L = float(sys.argv[1])
QFRAC = float(sys.argv[2])
SPINS = [float(v) for v in sys.argv[3].split(",")]
GRIDS = [tuple(int(u) for u in g.split(":")) for g in
         (sys.argv[4] if len(sys.argv) > 4 else "56:12,72:16").split(",")]
MLIST = [int(v) for v in os.environ.get("MLIST", "0,1,2,3,4,5,6").split(",")]


def q_ext(a):
    """The charge at which the inner and event horizons merge, at this spin."""
    lo, hi = 0.0, 1.2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if "inner" in KerrDeSitter(1.0, a, L, Q=mid).horizons() else (lo, mid)
    return lo


def job(args):
    a, m = args
    t0 = time.time()
    Q = QFRAC * q_ext(a)
    q = KNdS2DQNM(a, Q, L, m)
    spec = [q.spectrum(n_r, n_u) for n_r, n_u in GRIDS]
    first, rest = spec[0], spec[1:]
    ok = sorted((z for z in first if -1.0 < z.imag < 1.0 and abs(z.real) < 3 and abs(z) > 1e-7
                 and all(np.min(np.abs(s - z)) < 1e-5 * max(1, abs(z)) for s in rest)),
                key=lambda z: -z.imag)
    dz = [max(float(np.min(np.abs(s - z))) for s in rest) for z in ok[:3]]
    return a, m, Q, ok[:3], dz, time.time() - t0


if __name__ == "__main__":
    print(f"Lambda = {L}, Q/Q_ext = {QFRAC}, grids {GRIDS}, m in {MLIST}", flush=True)
    tasks = [(a, m) for a in SPINS for m in MLIST]
    res = []
    with Pool(2) as pool:                      # 2 workers: see the THP note in the atoms
        for r in pool.imap_unordered(job, tasks):
            a, m, Q, ok, dz, dt = r
            res.append(r)
            lead = ", ".join(f"{z.real:+.6f}{z.imag:+.7f}i ({d:.0e})" for z, d in zip(ok, dz)) or "none"
            print(f"  a={a} m={m} Q={Q:.6f}: {lead}  {dt:.0f}s", flush=True)

    print("\n  a        Q         kappa_-     beta     gap w                m")
    for a in SPINS:
        cand = [(ok[0], m, Q) for (aa, m, Q, ok, _, _) in res if aa == a and ok]
        if not cand:
            print(f"  {a:5.3f}   (no confirmed mode)", flush=True)
            continue
        z, m, Q = max(cand, key=lambda t: t[0].imag)
        km = KerrDeSitter(1.0, a, L, Q=Q).surface_gravity("inner")
        tag = "  GROWING" if z.imag > 0 else ""
        print(f"  {a:5.3f}  {Q:.6f}  {km:.6e}  {-z.imag / km:7.4f}  "
              f"{z.real:+.6f}{z.imag:+.7f}i  {m}{tag}", flush=True)
