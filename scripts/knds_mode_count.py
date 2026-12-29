"""How MANY gravito-EM modes lie in a strip? Winding number of the separated system.

    python scripts/knds_mode_count.py A F LAMBDA M BETA_BOTTOM[,BETA_BOTTOM...] [VS] [REMAX] [NB] [MAXPTS]

Counts zeros of prod_j W(w, lambda_j(w)) over the NB angular branches of smallest |lambda| at
w = 0, inside |Re w| < REMAX, -BETA_BOTTOM kappa_- < Im w < 0.12. Branches cross as w varies
(l = 2 runs from +2.47 to -1.43 for m = 2 at spin 0.2), so each is followed by continuity
round the contour and only their total is a count; the set must map onto itself on closing.
Every step must match the local rate d log W/dw measured at both its ends, to 0.5 rad. Asking
only that a step LOOK small is not enough: the horizon phases turn at ~ ln(w/kappa_c)/kappa_c,
hundreds of radians per unit w at small Lambda, and a near-full turn passes for none. That gave
12 and 24 "modes", the same number on each of 12 branches, at Q/Q_ext = 0.999 (25 Dec 2026). m < 0 is the mirror
image w -> -conj(w). REMAX > 1.25 uses the WIDE settings, and its count should be repeated with
VS = -1: the two sectors hold the same modes. A count of zero means no mode, not "none found".
"""
import json
import sys
import time

sys.path.insert(0, ".")
from bhsim.physics.kerr_de_sitter import KerrDeSitter
from bhsim.physics.knds_separated import WIDE, KNdSSeparated, count

def q_ext(a, L):                    # as in knds_ds_threshold.py, which imports a Linux-only module
    lo, hi = 0.0, 1.2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if "inner" in KerrDeSitter(1.0, a, L, Q=mid).horizons() else (lo, mid)
    return lo


if __name__ == "__main__":
    a, f, L = map(float, sys.argv[1:4])
    m = int(sys.argv[4])
    vs = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    remax = float(sys.argv[7]) if len(sys.argv) > 7 else 1.25
    nb = int(sys.argv[8]) if len(sys.argv) > 8 else 12
    maxpts = int(sys.argv[9]) if len(sys.argv) > 9 else 6000
    Q = f * q_ext(a, L)
    kw = WIDE if remax > 1.25 else {}
    P, P2 = KNdSSeparated(a, Q, L, m, vs, n_th=36, **kw), KNdSSeparated(a, Q, L, m, vs, n_th=44, **kw)
    for b in map(float, sys.argv[5].split(",")):
        t = time.time()
        d = count(P, P2, b, remax, nb, maxpts=maxpts)
        print(json.dumps(dict(a=a, f=f, L=L, m=m, vs=vs, bottom=b, remax=remax, nb=nb, kappa=[P.kappa_m, P.kappa_p, P.kappa_c], **d, wall=round(time.time() - t, 1))), flush=True)
