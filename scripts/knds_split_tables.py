"""Section 4.4 of the KNdS note where one radial domain does not converge: the slowest modes near
known targets, on two grids that differ in both directions and in where the radius is cut.

    python -u scripts/knds_split_tables.py [WORKERS]      # ~2 GB a worker

Rows: Lambda = 0.01 at spins 0.1, 0.2, 0.24, 0.3 (m = 1, 2, 3), then a = 0 at small Lambda
(m = 1 near the de Sitter dipole 2H, m = 2 near the photon-sphere mode). Q/Q_ext = 0.995.
Each line prints as it is done. A targeted search: it finds the modes near the targets, no others.
"""
import json
import os
import sys
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np

sys.path.insert(0, ".")
from bhsim.physics.kerr_de_sitter import KerrDeSitter
from bhsim.physics.knds_qnm2d import KNdS2DQNM
from scripts.knds_mode_count import q_ext

F = 0.995
GRIDS = ((56, 12, (0.5,)), (48, 14, (0.3, 0.7)))
# targets at Lambda = 0.02 (knds_gravito_em_scan.py), close enough to find the same mode at 0.01
SEED = {(0.1, 1): 0.434 - 0.0748j, (0.1, 2): 0.441 - 0.0723j, (0.1, 3): 0.71 - 0.0747j,
        (0.2, 1): 0.46 - 0.069j, (0.2, 2): 0.485 - 0.0595j, (0.2, 3): 0.76 - 0.0635j,
        (0.24, 1): 0.475 - 0.0668j, (0.24, 2): 0.507 - 0.0523j, (0.24, 3): 0.79 - 0.0575j,
        (0.3, 1): 0.49 - 0.0633j, (0.3, 2): 0.547 - 0.0411j, (0.3, 3): 0.84 - 0.0473j}


def solve(t):
    a, L, m, z0 = t
    t0 = time.time()
    Q = F * q_ext(a, L)
    km = float(KerrDeSitter(1.0, a, L, Q=Q).surface_gravity("inner"))
    s1, s2 = (KNdS2DQNM(max(a, 1e-12), Q, L, m, splits=cut).near(z0, n, u, k=8) for n, u, cut in GRIDS)
    ok = [z for z in s1 if z.imag < 0 and np.min(abs(s2 - z)) < 1e-5 * max(1, abs(z))]
    out = dict(a=a, L=L, m=m, kappa=km, two_H=2 * (L / 3) ** 0.5)
    if ok:
        z = max(ok, key=lambda w: w.imag)
        out.update(re=float(z.real), im=float(z.imag), dz=float(np.min(abs(s2 - z))), beta=float(-z.imag / km))
    return dict(out, n_ok=len(ok), wall=round(time.time() - t0, 1))


if __name__ == "__main__":
    tasks = [(a, 0.01, m, z) for (a, m), z in SEED.items()]
    for L in (0.005, 0.0032, 0.0025, 0.002):
        H = (L / 3) ** 0.5
        tasks += [(0.0, L, 1, -2j * H * 1.001 + 1e-3 * H), (0.0, L, 2, 0.41 - 0.079j)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for r in p.imap_unordered(solve, tasks):
            print(json.dumps(r), flush=True)
