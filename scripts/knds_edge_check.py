"""Do the edge spins of sections 4.1, 4.3 and 4.5 hold in the second method?

    python scripts/knds_edge_check.py roots     # the m = 2 frequencies on either side of each edge
    python scripts/knds_edge_check.py counts [EDGE M VS]   # modes with beta < 1/2, m = 0-6, either side

EDGE (0-4), M and VS (1 or -1) pick one part, so the parts can run side by side. Both sectors hold
the same modes, so their counts must be equal.

The edges were computed with the 2D collocation solver only. Here the separated system
(bhsim/physics/knds_separated.py) recomputes the mode that sets each one, and counts by winding
number how many modes lie below the threshold: none on the violating side, some on the other.
"""
import json
import sys
import time

import numpy as np

sys.path[:0] = [".", "scripts"]
from bhsim.physics.knds_separated import WIDE, KNdSSeparated, count
from knds_boundary_end import root
from knds_mode_count import q_ext

# L, Q/Q_ext, threshold, (spin, stored w of the 2D solver) on either side
EDGES = [
    (0.02, 0.9925, 0.5, (0.065, 0.427354 - 0.0757130j), (0.07, 0.429121 - 0.0753297j)),
    (0.02, 0.995, 0.5, (0.22, 0.495231 - 0.0560300j), (0.24, 0.506660 - 0.0522736j)),
    (0.02, 0.9975, 0.5, (0.305, 0.554548 - 0.0339133j), (0.31, 0.558796 - 0.0329191j)),
    (0.02, 0.999, 0.5, (0.345, 0.595493 - 0.0195161j), (0.35, 0.600609 - 0.0189061j)),
    (0.10, 0.9995, 0.5, (0.34, 0.515994 - 0.0111777j), (0.35, 0.525956 - 0.0104942j)),
]


def roots():
    for L, f, k, *pts in EDGES:
        beta = []
        for a, w0 in pts:
            P = KNdSSeparated(a, f * q_ext(a, L), L, 2)
            e = P.lambdas(np.array([w0]))[0]
            e = e[np.argsort(abs(e))][:12]
            # start off the stored value, on whichever branch W is smallest, so agreement is found, not fed in
            lam = e[np.argmin(abs(P.W(np.full(len(e), w0), e)))]
            r = root(P, w0 * (1 + 1e-3), lam)
            if r is None:
                print(f"L={L} f={f} a={a}: NO ROOT", flush=True)
                beta.append(np.nan)
                continue
            beta.append(-r[0].imag / P.kappa_m)
            print(f"L={L} f={f} a={a}: w={r[0]:.7f} beta={beta[-1]:.4f} |w - w_2D|={abs(r[0] - w0):.1e}", flush=True)
        (a0, _), (a1, _) = pts
        print(f"   edge {a0 + (beta[0] - k) / (beta[0] - beta[1]) * (a1 - a0):.4f}", flush=True)


def counts(edges, ms, vs):
    for L, f, k, *pts in edges:
        for a, _ in pts:
            Q = f * q_ext(a, L)
            for m in ms:
                P, P2 = KNdSSeparated(a, Q, L, m, vs, n_th=36, **WIDE), KNdSSeparated(a, Q, L, m, vs, n_th=44, **WIDE)
                t = time.time()
                remax, nb = (1.25, 12) if m < 4 else (3.0, 18)
                try:
                    d = count(P, P2, k, remax, nb, maxpts=30000)
                except Exception as ex:
                    d = dict(error=repr(ex))
                print(json.dumps(dict(a=a, f=f, L=L, m=m, vs=vs, bottom=k, remax=remax, nb=nb, **d, wall=round(time.time() - t, 1))), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "roots":
        roots()
    elif len(sys.argv) > 2:
        counts([EDGES[int(sys.argv[2])]], [int(sys.argv[3])], int(sys.argv[4]))
    else:
        for vs in (1, -1):
            counts(EDGES, range(7), vs)
