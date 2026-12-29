"""Checks of the solvers and of the numbers the note quotes.

    python checks.py [WORKERS]        # default 4; 9 minutes with 2 on a GitHub machine, about 1.5 GB each

Every expected value is either from a source that shares no code with what is tested, or a value
printed in NOTE.md. The full tables take hours: NOTE.md section 6 gives those commands.
"""
import os
import sys
import time
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np

from bhsim.physics import knds_separated as sep
from bhsim.physics.kds_qnm import KdSScalarQNM
from bhsim.physics.kerr_de_sitter import KerrDeSitter
from bhsim.physics.knds_qnm2d import KNdS2DQNM, rnds_axial
from bhsim.physics.knds_timedomain import KNdSEvolution, last_ripples
from bhsim.physics.np_oracle import knds_identity_test
from bhsim.physics.teukolsky import kerr_qnm_track
from scripts.knds_eikonal import beta as beta_eikonal, orbit
from scripts.knds_mode_count import q_ext


def nearest(v, z):
    return v[np.argmin(np.abs(v - z))]


def kappa_minus(a, Q, L):
    return KerrDeSitter(1.0, a, L, Q=Q).surface_gravity("inner")


def beta_2d(a, f, L, m, grids):
    """Least damping on two grids that differ in both directions, over kappa_-."""
    Q = f * q_ext(a, L)
    q = KNdS2DQNM(a, Q, L, m)
    s1, s2 = (q.spectrum(*g) for g in grids)
    ok = [z for z in s1 if -1 < z.imag < -1e-7 and abs(z.real) < 3 and np.min(np.abs(s2 - z)) < 1e-5 * max(1, abs(z))]
    return -max(z.imag for z in ok) / kappa_minus(a, Q, L)


# each returns (measured, expected, absolute tolerance)
def field_equations():
    """equations: exact local solutions of Einstein-Maxwell-Lambda satisfy both rows"""
    return max(knds_identity_test("4/5", "2/5", "1/10", "5/2", "13/10")[1:]), 0, 1e-11


def separation():
    """equations: the separated system of arXiv:2611.09606 separates (T1-T3)"""
    return max(max(sep.separation_residual(*p)) for p in (
        (0.2, 0.97, 0.003, 1, 0.4, -1, 3.31, 2.23), (0.5, 0.7, 0.02, 0, 0.3, 1, 4.71, 0.9))), 0, 1e-8


def no_spin():
    """limit a -> 0: Chandrasekhar's Reissner-Nordstrom potentials, separate 1D solver"""
    s = KNdS2DQNM(1e-12, 0.5, 0.02, 2).spectrum(40, 12)
    d = [abs(nearest(s, z) - z) for w, g in ((2, 0.349 - 0.083j), (1, 0.452 - 0.089j))
         for z in [nearest(np.array(rnds_axial(0.5, 0.02, 2, w)), g)]]
    return max(d), 0, 1e-6


def no_lambda():
    """limit Lambda -> 0: Leaver's Kerr value, by extrapolation"""
    k = kerr_qnm_track(0.3, 2, 2, s=-2)
    w = []
    for L, n in ((0.02, 68), (0.01, 80), (0.005, 100)):
        s = KNdS2DQNM(0.3, 0.0, L, 2).spectrum(n, 12)
        w.append(nearest(s[(s.imag < 0) & (s.imag > -0.3)], k))
    return abs((8 * w[2] - 6 * w[1] + w[0]) / 3 - k), 0, 1e-4


def published_mode():
    """second method: a frequency tabulated in arXiv:2611.09606"""
    p, P = 0.489254736 - 0.090072251j, sep.KNdSSeparated(0.2, 0.4, 3 / 225, 2)

    def f(w):
        return P.W(w, nearest(P.lambdas(np.array([w]))[0], -4.1833))[0]
    x, y = p + 1e-3, p + 1.1e-3
    fx, fy = f(x), f(y)
    for _ in range(8):
        x, fx, y = y, fy, y - fy * (y - x) / (fy - fx)
        if abs(y - x) < 1e-10:
            break
        fy = f(y)
    return abs(y - p), 0, 5e-9


def rotation_edge():
    """4.1: beta at spin 0.3, Lambda = 0.02, Q/Q_ext = 0.995 (gravito-EM)"""
    return beta_2d(0.3, 0.995, 0.02, 2, ((56, 12), (72, 16))), 0.4079, 1e-3


def scalar_row():
    """4.1: beta at the same point, massless scalar, l = -m = 8"""
    Q = 0.995 * q_ext(0.3, 0.02)
    w = [z for z in KdSScalarQNM(1.0, 0.3, 0.02, ell=8, m=-8, Q=Q).modes(n=80, n2=100) if abs(z) > 1e-6]
    return -w[0].imag / kappa_minus(0.3, Q, 0.02), 0.5530, 1e-3


def short_waves():
    """short waves: Schwarzschild orbit exactly, then beta = 1/2 at spin 0.330"""
    b = 27 ** 0.5
    w, d, _ = orbit(1e-9, 0, 1e-12, 1)
    assert abs(w * b - 1) < 1e-7 and abs(2 * b * d - 1) < 1e-7
    return beta_eikonal(0.330, 0.995, 0.02, [1])[0], 0.5, 2e-3


def c2_edge():
    """4.5: beta at spin 0.15, Lambda = 0.10, Q/Q_ext = 0.9995 (below 2: no C^2 extension)"""
    return beta_2d(0.15, 0.9995, 0.10, 2, ((40, 12), (56, 16))), 1.835, 2e-3


def pole_artefact():
    """hygiene: the alpha_- artefact moves with n_theta, a real mode does not"""
    q = KNdS2DQNM(0.2, 0.995 * q_ext(0.2, 0.02), 0.02, 0)
    fake, real = (abs(np.subtract(*(nearest(q.near(z, 56, n, k=4), z) for n in (12, 14))))
                  for z in (-0.01754j, 0.418801 - 0.0765066j))
    return float(fake > 1e-2 and real < 1e-6), 1, 0


def split_grid():
    """hygiene: three radial domains reproduce the single-domain gap"""
    Q, z = 0.995 * q_ext(0.0, 0.02), 0.406547 - 0.0796648j
    u = nearest(KNdS2DQNM(1e-12, Q, 0.02, 2).near(z, 56, 12, k=6), z)
    v = nearest(KNdS2DQNM(1e-12, Q, 0.02, 2, splits=(0.2, 0.6)).near(z, 48, 12, k=6), z)
    return abs(u - v), 0, 1e-5


def dipole():
    """hygiene: the l = 1 dipole, spherical solver against the coupled system"""
    Q = 0.999 * q_ext(0.0, 0.02)
    z = nearest(np.array(rnds_axial(Q, 0.02, 1, 1, n=150)), 0.4094 - 0.0786j)
    return abs(nearest(KNdS2DQNM(1e-12, Q, 0.02, 1).near(z, 56, 12, k=6), z) - z), 0, 1e-6


def de_sitter_mode():
    """4.4: the de Sitter dipole is damped at 2H"""
    L = 0.0025
    H = (L / 3) ** 0.5
    q = KNdS2DQNM(1e-12, 0.995 * q_ext(0.0, L), L, 0, splits=(0.5,))
    return -nearest(q.near(-2j * H, 56, 12, k=6), -2j * H).imag / (2 * H), 1, 1e-4


def _count(bottom):
    L = 0.002464                                    # 1% above the crossing kappa_- = 4H at this spin
    Q = 0.995 * q_ext(0.2, L)
    return sep.count(*(sep.KNdSSeparated(0.2, Q, L, 0, n_th=n) for n in (36, 44)), bottom, 0.3, 4)["count"]


def count_zero():
    """4.4: just above the crossing, spin 0.2, m = 0: no mode with beta < 1/2 (|Re w| < 0.3)"""
    return _count(0.5), 0, 1e-6


def count_one():
    """4.4: the same count with the floor at beta = 0.545 sees the dipole"""
    return _count(0.545), 1, 1e-6


def sectors():
    """3: far from Re w = 0 the two spin sectors of the second method agree (40 false modes when they did not)"""
    return sep.sector_drift(0.34, 0.9995 * q_ext(0.34, 0.10), 0.10, 6, 3.0, js=(0, 17), n=7)[0], 0, 1e-4


def evolution_mode():
    """third method: the generator of the time steps has the same tabulated frequency"""
    p = 0.489254736 - 0.090072251j
    return abs(nearest(1j * np.linalg.eigvals(KNdSEvolution(0.2, 0.4, 3 / 225, 2, 40, 10).matrix()), p) - p), 0, 5e-9


def evolution_dipole():
    """4.4: random data evolved in time just above the crossing, spin 0.2, m = 0: beta of the last ripple is the dipole's"""
    L = 0.002464
    E = KNdSEvolution(0.2, 0.995 * q_ext(0.2, L), L, 0, 40, 6)
    s = E.evolve(E.bump(), 400.0, 1.0)[1]
    return -last_ripples(s[-80:], 1.0)[0][0].imag / E.kappa_m, 2 * (L / 3) ** 0.5 / E.kappa_m, 2e-5


CHECKS = [no_lambda, field_equations, rotation_edge, sectors, count_zero, count_one, scalar_row, c2_edge, split_grid, no_spin,
          pole_artefact, dipole, published_mode, de_sitter_mode, short_waves, separation,
          evolution_mode, evolution_dipole]


def run(f):
    t = time.time()
    try:
        x, want, tol = f()
        ok, got = bool(abs(x - want) <= tol), f"{x:.6g}, expected {want:g} within {tol:g}"
    except Exception as e:                          # a crash is a failure, and is shown as one
        ok, got = False, repr(e)
    return ok, f"[{'PASS' if ok else 'FAIL'}] {f.__doc__}\n       {got}  ({time.time() - t:.0f} s)"


if __name__ == "__main__":
    good = 0
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        for ok, line in p.imap_unordered(run, CHECKS):
            good += ok
            print(line, flush=True)
    print(f"RESULT: {good}/{len(CHECKS)} checks passed")
    sys.exit(good != len(CHECKS))
