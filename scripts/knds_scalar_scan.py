"""Neutral massless scalar on Kerr-Newman-de Sitter: the comparison row of the KNdS note.

    python scripts/knds_scalar_scan.py LAMBDA F SPIN[,SPIN...] [LMAX]

beta = min over l <= LMAX and every |m| <= l of -Im w / kappa_-, modes kept only if two grids
agree. A finite LMAX gives an upper bound: for the co-rotating family beta falls towards the
short-wavelength limit of scripts/knds_eikonal.py, which sets the edge.

Grids 60/80 are not enough at l >= 6: they agree inside the solver's 3e-4 tolerance and still leave
beta wrong in the third digit (0.4677 for 0.4455 at a = 0.9, l = 8). About 20 s a mode at 100/120.
"""
import sys

sys.path.insert(0, ".")
from bhsim.physics.kds_qnm import KdSScalarQNM
from bhsim.physics.kerr_de_sitter import KerrDeSitter
from scripts.knds_eikonal import beta
from scripts.knds_mode_count import q_ext

if __name__ == "__main__":
    L, f = float(sys.argv[1]), float(sys.argv[2])
    lmax = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    for a in map(float, sys.argv[3].split(",")):
        Q = f * q_ext(a, L)
        km = KerrDeSitter(1.0, a, L, Q=Q).surface_gravity("inner")
        best, by_l, none = None, [], []
        for l in range(lmax + 1):
            row = []
            for m in range(-l, l + 1) if a else (0,):
                w = KdSScalarQNM(1.0, a, L, ell=l, m=m, Q=Q).modes(n=100, n2=120)
                w = [z for z in w if abs(z) > 1e-6]             # w = 0 is the constant solution
                if w:
                    row.append((-w[0].imag / km, l, m))
                else:
                    none.append((l, m))
            by_l.append(round(min(row)[0], 4) if row else None)
            best = min([best] * bool(best) + row, default=None)
        print(f"a={a} beta={best[0]:.4f} at l={best[1]} m={best[2]}; l -> inf {beta(a or 1e-6, f, L, [1])[0]:.4f}; "
              f"by l {by_l}; no converged mode {none}", flush=True)
