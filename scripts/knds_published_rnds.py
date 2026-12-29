"""Table 1 of Dias, Reall and Santos (arXiv:1808.02895): 21 gravito-EM modes of a spherical hole with beta = 2.04.

    python scripts/knds_published_rnds.py [N_R N_X]

r+/rc = 0.2, Q/Q_ext = 0.98 with Q_ext at fixed r+ and rc; their units rc = 1. Compared with ALL the least
damped modes of the time-domain operator at a = 0, m = 0 (every l at once), so a mode they did not list,
or one of theirs missing here, would show.
The near-extremal (NE) family needs a fine radius (110 6: all within 6e-5), the de Sitter (dS) one a coarser
radius and more angle (50 8: all within 1e-4). The one unlisted slow mode, -0.29432i, is the first overtone
of (2, -) NE: rnds_axial has it at -0.294324i.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from bhsim.physics.knds_timedomain import KNdSEvolution

TABLE = {  # (l, sector): NE, PS, dS
    (1, "+"): (-0.294455j, 1.90727 - 0.34830j, -1.62849j),
    (2, "+"): (-0.397250j, 3.10274 - 0.35888j, -2.44384j), (2, "-"): (-0.200374j, 1.85991 - 0.36246j, -2.49383j),
    (3, "+"): (-0.499491j, 4.24555 - 0.36316j, -3.25871j), (3, "-"): (-0.303216j, 3.05802 - 0.36729j, -3.28702j),
    (4, "+"): (-0.601530j, 5.36805 - 0.36530j, -4.07350j), (4, "-"): (-0.405476j, 4.20146 - 0.36923j, -4.09286j)}


def hole(y=0.2, frac=0.98):
    """Q, L, rc for M = 1: roots 1, y, r-, -(1 + y + r-) with Q = frac * Q(r- = y)."""
    def par(rm):
        r = np.array([1.0, y, rm, -(1 + y + rm)])
        e2 = sum(r[i] * r[j] for i in range(4) for j in range(i))
        e3 = sum(np.prod(np.delete(r, i)) for i in range(4))
        x = -1 / e2
        return -x * e3 / 2, np.sqrt(-x * np.prod(r)), 3 * x
    Qe, lo, hi = par(y)[1], 0.0, y
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if par(mid)[1] < frac * Qe else (lo, mid)
    M, Q, L = par(lo)
    return Q / M, L * M * M, 1 / M


if __name__ == "__main__":
    n = tuple(map(int, sys.argv[1:3])) or (50, 8)
    Q, L, rc = hole()
    E = KNdSEvolution(0.0, Q, L, 0, *n)
    w = 1j * np.linalg.eigvals(E.matrix()) * rc
    print(f"M=1: Q={Q:.6f} Lambda={L:.6f}  kappa_- rc = {E.kappa_m * rc:.6f} (paper 0.098005), grid {n}")
    worst = 0
    for (l, s), row in TABLE.items():
        d = [float(np.min(abs(w - z))) for z in row]
        worst = max(worst, *d)
        print(f"l={l} {s}: NE {d[0]:.1e}  PS {d[1]:.1e}  dS {d[2]:.1e}")
    print(f"largest difference {worst:.1e}; slowest beta {np.min(-w.imag) / (E.kappa_m * rc):.4f} (paper 2.04)")
    known = np.array([z for row in TABLE.values() for z in row])
    slow = [z for z in w if z.imag > -0.35 and np.min(abs(np.append(known, -known.conj()) - z)) > 1e-4]
    print("modes slower than 0.35 not in the table:", np.round(slow, 5))
