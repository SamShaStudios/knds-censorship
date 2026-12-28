"""How badly does RNdS fail determinism, and in which differentiability class?

A Cauchy-horizon extension of class C^k needs beta > k (Christodoulou's
formulation is the k = 1/2 case). At a = 0 the spherical solver gives the TRUE
gap over the whole gravito-EM sector, so this is the one place beta is a
measurement rather than an upper bound.

    python -u scripts/rnds_ck_scan.py    # env LAMS, QFRACS, LMAX, NS, TOL

MIND THE l = 1 BRANCH. Chandrasekhar's pair is q_{1,2} = 3M +- sqrt(9M^2 +
4 Q^2 mu^2) with mu^2 = (l-1)(l+2), so at l = 1 they are 6M and 0. The physical
ELECTROMAGNETIC dipole is the q = 0 branch -- `which=1` here, V = f(2/r^2 +
4Q^2/r^4), which reduces to the test-field f*2/r^2 at Q = 0. `which=2` at l = 1
is f(2/r^2 - 6M/r^3), the l = 1 Regge-Wheeler potential, which carries no
dynamics; reading its modes as the dipole is what produced the retracted claim
that l = 1 sets the gap at beta = 0.919 and lies outside the coupled system.
It does not: `checks.py` now pins the dipole against KNdS2DQNM to 5e-8.

Reports, per (Lambda, charge), the least-damped confirmed mode over all l, the
family that sets it, and the largest k with beta > k. Tolerance matters:
purely imaginary modes converge more slowly than oscillatory ones here, and at
1e-7 the genuine l = 2 EM mode at Lambda = 0.1 is rejected while the next mode
up is reported as the gap (beta 2.2053 instead of 2.0749). Their real part is zero up to
rounding of EITHER sign, so the filter must not be `z.real >= 0`: that dropped the same mode.
"""
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from bhsim.physics.kerr_de_sitter import KerrDeSitter
from bhsim.physics.knds_qnm2d import rnds_axial

LAMS = [float(v) for v in os.environ.get("LAMS", "0.02").split(",")]
QFRACS = [float(v) for v in os.environ.get(
    "QFRACS", "0.99,0.995,0.999,0.9995,0.9999,0.99999").split(",")]
LMAX = int(os.environ.get("LMAX", "8"))
NS = [int(v) for v in os.environ.get("NS", "120,150,200").split(",")]
TOL = float(os.environ.get("TOL", "1e-5"))


def q_ext(a, L):
    lo, hi = 0.0, 1.2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if "inner" in KerrDeSitter(1.0, a, L, Q=mid).horizons() else (lo, mid)
    return lo


print(f"l <= {LMAX}, grids n = {NS}", flush=True)
print("\n Lambda   Q/Q_ext    kappa_-     kappa_+     alpha       beta     family        largest k",
      flush=True)
for L, fr in [(_L, _f) for _L in LAMS for _f in QFRACS]:
    Q = fr * q_ext(0.0, L)
    bg = KerrDeSitter(1.0, 0.0, L, Q=Q)
    if "inner" not in bg.horizons():
        print(f"  {L:6.3f}  {fr:7.5f}   (no inner horizon at this charge)", flush=True)
        continue
    km, kp = bg.surface_gravity("inner"), bg.surface_gravity("event")
    best = None
    for l in range(1, LMAX + 1):
        for which in (1, 2):
            if l == 1 and which == 2:
                continue                      # non-dynamical at l = 1; see the docstring
            sp = [np.asarray(rnds_axial(Q, L, l, which, n=n)) for n in NS]
            if any(s.size == 0 for s in sp):
                continue                      # a grid returned nothing to compare against
            base, rest = sp[0], sp[1:]
            ok = [z for z in base if -0.5 < z.imag < -1e-9 and z.real > -1e-9
                  and all(np.min(np.abs(s - z)) < TOL * max(1, abs(z)) for s in rest)]
            for z in ok:
                if best is None or z.imag > best[0].imag:
                    best = (z, l, which)
    if best is None:
        print(f"  {L:6.3f}  {fr:7.5f}  {km:.4e}  {kp:.4e}   (nothing confirmed)", flush=True)
        continue
    z, l, which = best
    beta = -z.imag / km
    fam = (f"l = 1, EM dipole" if l == 1 else
           f"l = {l}, {'EM-led' if which == 2 else 'grav-led'}")
    k = int(np.floor(beta)) if beta >= 1 else ("1/2" if beta > 0.5 else "none")
    print(f"  {L:6.3f}  {fr:7.5f}  {km:.4e}  {kp:.4e}  {-z.imag:.6f}  {beta:7.4f}  {fam:14s}  {k}",
          flush=True)
