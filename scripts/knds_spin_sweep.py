"""Does a slower mode appear BETWEEN the spins counted in section 4.4, or beyond its ranges?

    python scripts/knds_spin_sweep.py F A M [FLOOR] [VS] [REMAX] [NB]

One count 1% above the crossing kappa_- = 4H, at charge F = Q/Q_ext and spin A. The floor is
beta = 0.55, not 0.5: modes move continuously with spin, so to dip below 1/2 between two counted spins
one must first cross the band 0.5 - 0.55. Each count should hold the 2H dipole (m = 0, 1) and
otherwise only modes that are then found and followed. REMAX defaults to 3, or 0.4 (m + 1) if larger:
the co-rotating photon-sphere modes of multipole m lie near |Re w| = 0.3 (m + 1/2).
"""
import json
import sys
import time

import numpy as np

sys.path[:0] = [".", "scripts"]
from bhsim.physics.knds_separated import WIDE, KNdSSeparated, count
from knds_boundary_end import crossing
from knds_mode_count import q_ext


if __name__ == "__main__":
    f, a, m = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    opt = sys.argv[4:]
    floor = float(opt[0]) if len(opt) > 0 else 0.55
    vs = int(opt[1]) if len(opt) > 1 else 1
    remax = float(opt[2]) if len(opt) > 2 else max(3.0, round(0.4 * (m + 1), 2))
    nb = int(opt[3]) if len(opt) > 3 else 18
    L = 1.01 * crossing(a, f)
    Q = f * q_ext(a, L)
    P, P2 = (KNdSSeparated(a, Q, L, m, vs, n_th=n, **WIDE) for n in (36, 44))
    t = time.time()
    d = count(P, P2, floor, remax, nb, maxpts=30000)
    print(json.dumps(dict(f=f, a=a, L=L, m=m, vs=vs, bottom=floor, remax=remax, nb=nb, dipole=2 * np.sqrt(L / 3) / P.kappa_m,
                          **d, wall=round(time.time() - t, 1))), flush=True)
