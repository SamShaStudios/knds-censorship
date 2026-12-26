"""Short-wavelength limit of beta on Kerr-Newman-de Sitter, every orbit inclination.

    python scripts/knds_eikonal.py

As l -> infinity, scalar and gravito-EM modes share one limit, fixed by the unstable photon
orbits. With mu = m/L (L = l + 1/2) and w scaled by L:
    R(r)     = K_r^2 - Delta_r C,             K_r = Xi((r^2+a^2) w - a mu),      R = R' = 0
    Theta(t) = Delta_t C - Xi^2 (a w sin t - mu/sin t)^2,   (1/pi) int sqrt(Theta)/Delta_t dt = 1 - |mu|
    damping of the slowest overtone = Delta_r sqrt(2 R'') / (2 |dR/dw|),   dC/dw taken along the angular condition.
Conventions as the note: M = 1, e^{-iwt + im phi}. mu = 1 is the equatorial prograde orbit.
Prints beta_eik(mu), its minimum at every point where modes were counted, and where the
minimum crosses 1/2 at Lambda = 0.02.
"""
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, ".")
from bhsim.physics.kerr_de_sitter import KerrDeSitter
from scripts.knds_mode_count import q_ext

GX, GW = np.polynomial.chebyshev.chebgauss(400)


def orbit(a, Q, L, mu):
    """(w, damping, r) of the unstable orbit with w > 0 at inclination mu in (-1, 1]."""
    bg = KerrDeSitter(1.0, a, L, Q=Q)
    h, X = bg.horizons(), bg.Xi
    rp, rc = h["event"], h["cosmo"]
    D, dD = bg.delta_r, bg.d_delta_r
    rs = rp * (1 + 1e-9) + (min(rc * (1 - 1e-9), 8.0) - rp) * np.linspace(0, 1, 500) ** 3     # fine near r+
    d2D = lambda r: 2 - 2 * L * a * a / 3 - 4 * L * r * r

    def radial(w, mu):              # r, C from R = R' = 0 : K = 4 Xi r w Delta / Delta'
        g = lambda r: X * ((r * r + a * a) * w - a * mu) * dD(r) - 4 * X * r * w * D(r)
        v = g(rs)
        out = []
        for i in np.where(v[1:] * v[:-1] < 0)[0]:
            r = brentq(g, rs[i], rs[i + 1], xtol=1e-14)
            C = (X * ((r * r + a * a) * w - a * mu)) ** 2 / D(r)
            out.append((r, C))
        return max(out, key=lambda t: t[1] if t[0] > rp else -1) if out else None

    def I(w, mu, C):                # angular action / pi, in u = cos t; turning points +-u0
        P = lambda u2: (1 - u2) * (1 + L * a * a * u2 / 3) * C - X * X * (a * w * (1 - u2) - mu) ** 2
        # P is quadratic in u^2 = z
        al = L * a * a / 3
        c2 = -al * C - X * X * a * a * w * w
        c1 = (al - 1) * C + 2 * X * X * a * w * (a * w - mu)
        c0 = C - X * X * (a * w - mu) ** 2
        if c0 <= 0:
            return c0               # no polar motion possible; sign steers the root search
        z = np.roots([c2, c1, c0]) if abs(c2) > 1e-14 else np.array([-c0 / c1])
        z0 = min(x.real for x in z if x.real > 0)
        u2 = z0 * GX ** 2
        return float(np.sum(GW * np.sqrt(np.maximum(P(u2), 0) / np.maximum(1 - GX ** 2, 1e-300)) * z0 ** 0.5
                            * (1 - GX ** 2) / ((1 - u2) * (1 + al * u2))) / np.pi)

    def eq(w):
        s = radial(w, mu)
        return I(w, mu, s[1]) - (1 - abs(mu))
    if abs(mu) == 1:
        f = lambda w: radial(w, mu)[1] - X * X * (a * w - mu) ** 2
    else:
        f = eq
    ws = np.linspace(0.05, 0.75, 36)
    if mu > 0:                      # at high spin the orbit sits just above mu Omega_H
        ws = np.sort(np.append(ws, mu * a / (rp * rp + a * a) + np.geomspace(1e-5, 0.1, 30)))
    v = [f(w) if radial(w, mu) else np.nan for w in ws]
    i = next(i for i in range(len(ws) - 1) if v[i] < 0 <= v[i + 1])
    w = brentq(f, ws[i], ws[i + 1], xtol=1e-13)
    r, C = radial(w, mu)
    e = 1e-6
    if abs(mu) == 1:                # C - Xi^2(aw - mu)^2 -> 0 with the action: the latitude oscillation is O(1/L)
        dC = 2 * X * X * a * (a * w - mu)
    else:
        dC = -(I(w + e, mu, C) - I(w - e, mu, C)) / (I(w, mu, C + e) - I(w, mu, C - e))
    K = X * ((r * r + a * a) * w - a * mu)
    R2 = 2 * (2 * X * r * w) ** 2 + 2 * K * 2 * X * w - d2D(r) * C
    dR = 2 * K * X * (r * r + a * a) - D(r) * dC
    return w, D(r) * np.sqrt(2 * R2) / (2 * abs(dR)), r


def beta(a, f, L, mus):
    Q = f * q_ext(a, L)
    km = KerrDeSitter(1.0, a, L, Q=Q).surface_gravity("inner")
    return np.array([orbit(a, Q, L, mu)[1] / km for mu in mus])


if __name__ == "__main__":
    b = 3 * 3 ** 0.5                                          # Schwarzschild: w = 1/b, damping 1/(2b)
    print("Schwarzschild, relative error of w and damping:", *[f"{orbit(1e-9, 0, 1e-12, m)[k] * s - 1:.1e}"
                                                               for m in (1, 0.5, -1) for k, s in ((0, b), (1, 2 * b))])
    mus = [1, 0.999, 0.9, 0.7, 0.4, 0.1, -0.1, -0.4, -0.7, -0.999, -1]
    print("beta_eik; mu =", mus)
    for a, f, L in [(.1, .995, .0027445), (.2, .995, .002464), (.22, .995, .0023916), (.24, .995, .0023149),
                    (.1, .999, .00043915), (.2, .999, .00039845), (.3, .999, .00033956), (.35, .999, .00030643)]:
        v = beta(a, f, L, mus)
        print(f"a={a} f={f} L={L}: min {v.min():.4f} at mu={mus[int(v.argmin())]} |", *[f"{x:.3f}" for x in v], flush=True)
    print("Lambda = 0.02, Q/Q_ext = 0.995, mu = 1:", *[f"{a}:{beta(a, .995, .02, [1])[0]:.4f}" for a in (1e-6, .1, .2, .3, .45, .6, .75, .9)])
    print("crosses 1/2 at spin", round(brentq(lambda a: beta(a, .995, .02, [1])[0] - .5, .25, .4, xtol=1e-6), 4))
