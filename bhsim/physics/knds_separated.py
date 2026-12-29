"""Second, independent route to the Kerr-Newman-de Sitter gravito-EM modes: count them.

:mod:`bhsim.physics.knds_qnm2d` discretises coupled PDEs and returns eigenvalues, some of
them noise, so "no slow mode was found" is a statement about a search. Here the SEPARATED
first-order system of arXiv:2611.09606 (Sarkar et al., eqs 3-4 and their appendices) is
solved by Frobenius series plus ODE integration, giving a function W(w) that is analytic in
w and vanishes exactly at the modes. The winding number of W round a region then COUNTS the
modes inside it. Nothing is shared with the 2D solver: not the equations, the variables,
the grid, nor the way a mode is recognised.

The printed formulas are not trusted: `separation_residual` checks, at arbitrary points,
that the matrix X separates their chiral system with the functions coded here (conditions
T1-T3). That the chiral system itself is Einstein-Maxwell is tested by agreement with the
2D solver, whose operator came from another derivation.

Gauge. Their radial functions carry sqrt(Delta_0), the Lambda = 0 horizon function, whose
branch point sits O(Lambda) inside r+ and would strangle the series at small Lambda. It is
pure gauge (X -> X exp(-f(r) sigma_2)); dropping psi_r removes it. The radial functions
used here come from evaluating X at the equator.
"""
from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.special import loggamma

from .qnm import barycentric_diff_matrix, chebyshev_gauss_nodes

__all__ = ["KNdSSeparated", "separation_residual", "branches", "count"]

_r, _s, _a, _Q, _M, _al = sp.symbols("r s a Q M alpha")      # s stands for sqrt(Delta_r)
_S2 = np.array([[0, -1j], [1j, 0]])


def _consts(a, Q, M, al):
    nu = sp.sqrt((M ** 2 - Q ** 2) ** 2 + al * Q ** 2 * (2 * (M ** 2 + Q ** 2) + al * Q ** 2))
    return nu, 2 * Q ** 2 / (M ** 2 - Q ** 2 + al * Q ** 2 + nu)


def _radial_symbolic():
    """alpha_r + alpha_theta(pi/2) and C = -X^-1 F X^dagger^-1 at the equator, psi_r = 0."""
    r, s, a, Q, M, al = _r, _s, _a, _Q, _M, _al
    K, vs, th, W = sp.symbols("K varsigma theta W")
    nu, eta = _consts(a, Q, M, al)
    D = (r ** 2 + a ** 2) * (1 - al * r ** 2 / a ** 2) - 2 * M * r + Q ** 2
    dD = sp.diff(D, r)
    c, sn = sp.cos(th), sp.sin(th)
    sqt = sp.sqrt(1 + al * c ** 2)
    q = sp.sqrt((1 - al * eta * c ** 2) / (1 + al * eta * r ** 2 / a ** 2))
    rb, rs = r + sp.I * a * c, r - sp.I * a * c

    def X(sgn):         # sgn = -1: the hermitian conjugate's entries, before transposing
        i = sgn * sp.I
        b, bs = (rb, rs) if sgn > 0 else (rs, rb)
        return sp.Matrix([[i * Q * (q * s + a * sn * sqt / q) / b, (q * (M * r - Q ** 2) + i * a * M * c / q) / b],
                          [-(q * (M * r - Q ** 2) - i * a * M * c / q) / bs, i * Q * (q * s - a * sn * sqt / q) / bs]]) / sp.sqrt(nu)
    X0 = X(1)
    eq = {th: sp.pi / 2}
    Xe = X0.subs(eq)
    A = sp.Matrix([[0, -sp.I * Q * rs / rb ** 2], [sp.I * Q * rb / rs ** 2, 0]]).subs(eq)
    # sqrt(Delta) d_r acting on s = sqrt(Delta): Delta'/2
    DX = (s * X0.diff(r) + dD / 2 * X0.diff(s) - sp.I * sqt * X0.diff(th)).subs(eq)
    adj = lambda m: sp.Matrix([[m[1, 1], -m[0, 1]], [-m[1, 0], m[0, 0]]])
    T = adj(Xe) * (DX - A * Xe)                 # = (alpha_r + alpha_theta') sigma_2
    b = -vs * W + 3 * sp.I * a / r              # cot terms vanish at the equator
    cc = sp.I * vs * K / s + 3 * s / r - 3 * dD / (4 * s)
    B = sp.I * sp.Matrix([[b, 3 * (M * r - Q ** 2) / (Q * r)], [3 * Q / r, -b]])
    F = cc * sp.eye(2) - B
    C = -adj(Xe) * F * adj(X(-1).subs(eq).T)
    args = (r, s, a, Q, M, al, K, W, vs)
    return (sp.lambdify(args, sp.I * T[0, 1], "numpy", cse=True),
            sp.lambdify(args, (C[0, 0] + C[1, 1]) / 2, "numpy", cse=True),
            sp.lambdify(args, (C[0, 1] - C[1, 0]) / 2, "numpy", cse=True), sp.lambdify(args, T, "numpy"))


_FNS = None


def _fns():
    global _FNS
    if _FNS is None:
        _FNS = _radial_symbolic()
    return _FNS


class KNdSSeparated:
    """M = 1. `vs` = varsigma, the spin sector; both hold the same modes, +1 is better conditioned."""

    def __init__(self, a, Q, L, m, vs=1, n_th=40, order=60, start=2.4, rtol=1e-9):
        """`start`: the horizon series are summed at 1/start of their safe radius. 2.4 with rtol =
        1e-9 is right near the real axis for |Re w| up to about 1.25. For wide contours use WIDE:
        summed at 2.4, the series lose about a digit per 0.3 in Re w to cancellation, on the side
        Re w < 0 for m > 0, and W(vs = +1) then has zeros that are no modes (40 of them at
        Lambda = 0.1, Q/Q_ext = 0.9995, a = 0.34, m = 6, |Re w| < 3; found 28 Dec 2026)."""
        self.start, self.rtol = start, rtol
        self.a, self.Q, self.L, self.m, self.vs, self.match = a, Q, L, m, vs, None
        self.al = L * a * a / 3
        self.hz = np.roots([-L / 3, 0, 1 - L * a * a / 3, -2.0, a * a + Q * Q])
        real = np.sort(self.hz[abs(self.hz.imag) < 1e-9].real)
        self.rm, self.rp, self.rc = real[-3:]
        self.nu = float(np.sqrt((1 - Q * Q) ** 2 + self.al * Q * Q * (2 * (1 + Q * Q) + self.al * Q * Q)))
        self.eta = 2 * Q * Q / (1 - Q * Q + self.al * Q * Q + self.nu)
        kap = lambda r: abs(self.dDelta(r)) / (2 * (1 + self.al) * (r * r + a * a))
        self.kappa_m, self.kappa_p, self.kappa_c = kap(self.rm), kap(self.rp), kap(self.rc)
        # alpha_theta(pi/2) + psi_theta'(pi/2), to be removed from the equatorial trace
        h = 1e-5
        dpsi = (np.log(self._e2ipsi(np.pi / 2 + h)) - np.log(self._e2ipsi(np.pi / 2 - h))) / (4j * h)
        self.a0 = float(self.angular_fns(np.array([np.pi / 2]))[0][0].real - dpsi.real)
        self.n_th, self.order = n_th, order
        self._ends = {+1: self._taylor(self.rp, +1), -1: self._taylor(self.rc, -1)}

    def Delta(self, r):
        return (r * r + self.a ** 2) * (1 - self.L * r * r / 3) - 2 * r + self.Q ** 2

    def dDelta(self, r):
        return 2 * r * (1 - self.L * r * r / 3) - (r * r + self.a ** 2) * 2 * self.L * r / 3 - 2

    # ---------- angular ----------
    def _e2ipsi(self, th):
        a, Q, al, e = self.a, self.Q, self.al, self.eta
        c, s = np.cos(th), np.sin(th)
        H0, H = self._H(th)
        return a * a * (Q * c - 1j * s) / (np.sqrt(H0 * H) * (1 - al * e * c * c)) * (
            Q * c * (1 - al - 2 * al * e + al * (2 + e - al * e) * c * c) + 1j * np.sqrt(1 + al * c * c) * s * (1 + al * e * c * c))

    def _H(self, th):
        a, Q, al = self.a, self.Q, self.al
        c2, s2 = np.cos(th) ** 2, np.sin(th) ** 2
        H0 = a * a * (s2 + Q * Q * c2)
        return H0, H0 + al * a * a * c2 * (s2 + (al + 2) * Q * Q)

    def angular_fns(self, th):
        """alpha_theta, and Theta_0, Theta_1 as (constant, coefficient of w)."""
        a, Q, al, m, vs, nu = self.a, self.Q, self.al, self.m, self.vs, self.nu
        n0 = 1 - Q * Q
        c, s = np.cos(th), np.sin(th)
        c2, s2 = c * c, s * s
        H0, H = self._H(th)
        q = np.sqrt(1 + al * c2)
        alt = Q / 2 * (1 - q + al + a * a * c2 * (nu / H - n0 / H0 * q) + al * (2 + al) * a * a * c2 * nu / H)
        x = vs * (1 + al)
        rt, sq = np.sqrt(H0 / H), np.sqrt(H0 * H)
        t0c = 1.5 * c / s / rt / q + x * rt * m / (s * q) + x * a * a / sq * m * (
            s * (n0 / nu - 1 / q) + al * Q * Q * (s * (1 + 2 * c2) / nu - c2 * (1 - 2 * c2) / (s * q)))
        t0w = -x * rt * a * (1 + Q * Q) * s / nu + x * a * a / sq * a * Q * Q * s * (
            c2 * ((1 + al) / q - n0 / nu) - al * (1 + c2) / nu)
        t1c = -1.5 / Q / rt / q + x * a * a * Q * c / sq * m * (
            n0 / nu - 1 / q + al * (Q * Q * (1 + 2 * c2) / nu + (1 - 2 * c2) / q))
        t1w = -2 / nu * a * Q * c * x * rt - x * a * a * Q * c / sq * a / nu * (
            s2 * (nu / q - n0) + al * (Q * Q * (1 + c2) + nu * s2 / q))
        return alt + 0j, (t0c, t0w), (t1c, t1w)

    def lambdas(self, w):
        """Separation constants at each w, shape (len(w), 2 n_th), sorted by real part."""
        if not hasattr(self, "_ang"):
            x = chebyshev_gauss_nodes(self.n_th)
            D = barycentric_diff_matrix(x)
            th = np.arccos(x)
            s, q = np.sin(th), np.sqrt(1 + self.al * x * x)
            alt, (t0c, t0w), (t1c, t1w) = self.angular_fns(th)
            p, k = 1.5 + self.vs * self.m, 1.5 - self.vs * self.m      # Theta_0 ~ p/th, -k/(pi - th)
            # (d - Theta_0) V regular: V ~ th^p, U ~ th^(p+1) if p > 0; else U ~ th^-p, V ~ th^(1-p)
            eU, eV = (p + 1, p) if p > 0 else (-p, 1 - p)
            fU, fV = (k + 1, k) if k > 0 else (-k, 1 - k)
            pre = lambda e, f: (1 - x) ** (e / 2) * (1 + x) ** (f / 2)
            dlog = lambda e, f: s * (e / 2 / (1 - x) - f / 2 / (1 + x))    # d/dth of log pre
            PU, PV = pre(eU, fU), pre(eV, fV)
            dU = -s[:, None] * D + np.diag(dlog(eU, fU))
            dV = -s[:, None] * D + np.diag(dlog(eV, fV))
            Z = np.zeros_like(D)
            rUV, rVU = (PV / PU)[:, None], (PU / PV)[:, None]
            base = np.block([[np.diag(alt - t1c), 1j * rUV * (q[:, None] * dV - np.diag(t0c))],
                             [1j * rVU * (q[:, None] * dU + np.diag(t0c)), np.diag(alt + t1c)]])
            wm = np.block([[np.diag(-t1w), -1j * rUV * np.diag(t0w)], [1j * rVU * np.diag(t0w), np.diag(t1w)]])
            self._ang = base, wm
        base, wm = self._ang
        e = np.linalg.eigvals(base[None] + np.atleast_1d(w)[:, None, None] * wm[None])
        return np.take_along_axis(e, np.argsort(e.real, axis=1), axis=1)

    # ---------- radial ----------
    def _B(self, r, s):
        """Delta dR/dr = (B0 + lam B1 + w B2) R, with s = sqrt(Delta) supplied."""
        fT, f0, f1, _ = _fns()
        g = (r, s, self.a, self.Q, 1.0, self.al)
        X = 1 + self.al
        al_r = fT(*g, 0, 0, 0) - self.a0
        kw = [(X * self.a * self.m, X * self.m), (X * (self.a * self.m - r * r - self.a ** 2), X * (self.m - self.a))]
        R = [(f0(*g, K, W, self.vs), f1(*g, K, W, self.vs)) for K, W in kw]
        r0, r1 = R[0]
        w0, w1 = R[1][0] - r0, R[1][1] - r1
        z, o = np.zeros_like(r + 0j), np.ones_like(r + 0j)
        mk = lambda d, p, q: s * np.array([[d, p - 1j * q], [p + 1j * q, -d]])
        return mk(al_r * o, r0, r1), mk(o, z, z), mk(z, w0, w1)

    def _taylor(self, rh, sg, N=256):
        """Taylor coefficients of the series matrix in y, r = rh + sg y^2."""
        sing = [0.0, *[z for z in self.hz if abs(z - rh) > 1e-9]]
        if self.al * self.eta != 0:
            sing += [1j * self.a / np.sqrt(self.al * self.eta), -1j * self.a / np.sqrt(self.al * self.eta)]
        rho = 0.8 * np.sqrt(min(abs(np.array(sing) - rh)))
        y = rho * np.exp(2j * np.pi * np.arange(N) / N)
        r = rh + sg * y * y
        others = [z for z in self.hz if abs(z - rh) > 1e-9]
        G = -self.L / 3 * sg * np.prod([r - z for z in others], axis=0)      # Delta = y^2 G
        # continuous branch of sqrt(G) round the circle, positive at y = 0
        g0 = (-self.L / 3 * sg * np.prod([rh - z for z in others])).real
        s = y * np.sqrt(g0) * np.prod([np.sqrt((r - z) / (rh - z)) for z in others], axis=0)
        assert np.allclose(s * s, y * y * G) and g0 > 0
        A = [np.fft.fft(2 * sg * y * y / (s * s) * b, axis=-1) / N / rho ** np.arange(N) for b in self._B(r, s)]
        return rho, sg, rh, [np.moveaxis(c[..., :self.order + 1], -1, 0) for c in A]

    def _start(self, end, w, lam):
        """The physical solution (regular in the horizon's own chart) at y = y1; the radius; log 1/Gamma."""
        rho, sg, rh, (A0, A1, A2) = self._ends[end]
        n = self.order
        E = A0[0][None] + w[:, None, None] * A2[0][None]            # lam enters at O(y) only
        K = (1 + self.al) * (self.a * self.m - (rh * rh + self.a ** 2) * w)
        mu = self._exponent(end, w, K)
        ev = E[:, 0, 0] * E[:, 1, 1] - E[:, 0, 1] * E[:, 1, 0]
        assert np.allclose(-ev, mu ** 2) and np.allclose(E[:, 0, 0] + E[:, 1, 1], 0)     # mu solves the indicial equation
        A = lambda k: A0[k][None] + lam[:, None, None] * A1[k][None] + w[:, None, None] * A2[k][None]
        I = np.eye(2)[None]
        N0 = E - mu[:, None, None] * I
        x0 = np.stack([-N0[:, 0, 1], N0[:, 0, 0]], 1)               # null vector
        x0 = x0 / np.where(abs(x0[:, :1]) > 0, x0[:, :1], 1)
        xs, y1 = [x0], rho / self.start
        Ak = [A(k) for k in range(n + 1)]
        tot = x0.copy()
        for k in range(1, n + 1):
            rhs = sum(np.einsum("nij,nj->ni", Ak[j], xs[k - j]) for j in range(1, k + 1))
            Mk = (mu + k)[:, None, None] * I - E
            det = Mk[:, 0, 0] * Mk[:, 1, 1] - Mk[:, 0, 1] * Mk[:, 1, 0]
            xk = np.stack([Mk[:, 1, 1] * rhs[:, 0] - Mk[:, 0, 1] * rhs[:, 1],
                           Mk[:, 0, 0] * rhs[:, 1] - Mk[:, 1, 0] * rhs[:, 0]], 1) / det[:, None]
            xs.append(xk)
            tot = tot + xk * y1 ** k
        self.tail = float(np.max(abs(xs[-1] * y1 ** n) / np.max(abs(tot), axis=1, keepdims=True)))
        d = -2 * mu                      # other minus chosen exponent; resonance at d = 1, 3, 5, ...
        return tot, rh + sg * y1 * y1, -loggamma((1 - d) / 2)

    def _exponent(self, end, w, K):
        """+-(3/2 + 2 i vs K/Delta') in y; the sign is that of the physical solution.

        The phase is e^{-i(w - m Omega) r*} at r+ and e^{+i(w - m Omega) r*} at rc, that is
        Delta^(+-i K/Delta'); the indicial equation +-(i vs K/Delta' - 3/4) then fixes the 3/4.
        """
        dD = self.dDelta(self.rp if end > 0 else self.rc)
        return (-self.vs if end > 0 else self.vs) * (1.5 + 0j) + 2j * K / dD * (1 if end > 0 else -1)

    def W(self, w, lam, rtol=None):
        """Analytic in w; zero exactly at a mode.

        The 1/Gamma factors cancel the poles of the series at w - m Omega = -i n kappa. Should
        a pole be absent there, the factor leaves a zero that is no mode, at a known place.
        """
        v, lg = self._WL(w, lam, rtol)
        return v * np.exp(lg)

    def logW(self, w, lam, rtol=None):
        """log W, imaginary part modulo 2 pi. The two 1/Gamma factors grow like exp(pi |Re w| / 2 kappa),
        each past 1e200 at |Re w| = 3.5, Q/Q_ext = 0.999, where W itself overflows."""
        v, lg = self._WL(w, lam, rtol)
        return np.log(v) + lg

    def _WL(self, w, lam, rtol):
        rtol = self.rtol if rtol is None else rtol
        w, lam = np.broadcast_arrays(np.atleast_1d(w).astype(complex), np.atleast_1d(lam).astype(complex))
        (u, r1, l1), (v, r2, l2) = self._start(+1, w, lam), self._start(-1, w, lam)
        t = lambda r: np.log((r - self.rp) / (self.rc - r))
        # Leaving the end where its exponent is the singular one (r+ for vs = +1, rc for -1), the
        # physical solution is swamped by the other, so match next to that end. That does not
        # cure strong damping: at rc the unwanted wave is y^(2 g/kappa_c - 3 vs) below the
        # wanted one (g = -Im w), so vs = -1 was 2e-3 off a published mode at Lambda = 3/40^2 with
        # rtol = 1e-9, 2e-5 at 1e-11, 3e-7 at 1e-13. vs = +1 hit all four to 2e-9 at 1e-9.
        x = self.match if self.match is not None else (0.05 if self.vs > 0 else 0.95)
        tm = (1 - x) * t(r1) + x * t(r2)
        n = len(w)

        def rhs(tt, z):
            e = np.exp(tt)
            r = (self.rp + self.rc * e) / (1 + e)
            jac = (self.rc - r) * (r - self.rp) / (self.rc - self.rp)
            D = self.Delta(r)
            B0, B1, B2 = self._B(r, np.sqrt(D))
            z = z.reshape(2, n)
            f = jac / D
            return (f * np.stack([(B0[i, 0] + lam * B1[i, 0] + w * B2[i, 0]) * z[0]
                                  + (B0[i, 1] + lam * B1[i, 1] + w * B2[i, 1]) * z[1] for i in (0, 1)])).ravel()
        go = lambda z, r0: solve_ivp(rhs, (t(r0), tm), z.T.ravel(), method="DOP853", rtol=rtol, atol=1e-13).y[:, -1].reshape(2, n)
        p, q = go(u, r1), go(v, r2)
        return p[0] * q[1] - p[1] * q[0], l1 + l2


def _logW(P, w, lam, size=9000):
    """P.logW in chunks: a long contour in one ODE solve took 2.5 GB."""
    return np.concatenate([P.logW(w[k:k + size], lam[k:k + size]) for k in range(0, len(w), size)])


def _wrap(z):
    """z with its imaginary part brought into (-pi, pi]."""
    return z - 2j * np.pi * np.round(z.imag / (2 * np.pi))


WIDE = dict(start=4.8, rtol=1e-12)      # settings for |Re w| > 1.25; vs = +1 and -1 then agree

DW = 1e-6           # step of the measured d log W / dw


def branches(P, P2, w):
    """Separation constants both angular grids agree on (drops the +3M/2Q artefact)."""
    out = []
    pairs = (p for k in range(0, len(w), 500) for p in zip(P.lambdas(w[k:k + 500]), P2.lambdas(w[k:k + 500])))
    for x, y in pairs:
        x = x[abs(x) < 400]    # 25, then 70, lost converged branches: they grow as |w|/nu_0 (25, 29 Dec)
        out.append(x[np.min(abs(x[:, None] - y[None]), axis=1) < 1e-6 * (1 + abs(x))])
    return out


def follow(P, P2, w, start):
    """Continue the set `start` along the path w; returns lam[len(w), nb] and the worst ambiguity.

    The next value is predicted with the complex slope d lambda/dw, which also holds round a corner.
    """
    B, lam, amb = branches(P, P2, w), [start], 0.0
    for k, b in enumerate(B[1:], 1):
        pred = lam[-1] if k < 2 else lam[-1] + (lam[-1] - lam[-2]) * (w[k] - w[k - 1]) / (w[k - 1] - w[k - 2])
        D = abs(b[:, None] - pred[None])
        i = np.argmin(D, axis=0)
        if len(set(i)) < len(i):
            return None, 9.0
        two = np.sort(D, axis=0)[:2]
        amb = max(amb, float(np.max(two[0] / two[1])))
        lam.append(b[i])
    return np.array(lam), amb


def sector_drift(a, Q, L, m, remax, kw=WIDE, js=(0, 5, 11, 17), n=9):
    """How far W(+1)/W(-1) strays from constant along Im w = -kappa_-/2, |Re w| < remax; and at which Re w.

    The error of the worse sector, on the branches js in order of |lambda| at Re w = 0.
    See scripts/knds_sector_agreement.py.
    """
    P = [KNdSSeparated(a, Q, L, m, vs, n_th=44, **kw) for vs in (1, -1)]
    y, worst = -0.5j * P[0].kappa_m, (0.0, 0.0)
    for side in (-1, 1):
        k = max(8, int(remax / 0.005) // (n - 1)) * (n - 1)
        path = np.linspace(0, side * remax, k + 1) + y
        rows = P[0].lambdas(path)
        lam = [rows[0][np.argsort(abs(rows[0]))][list(js)]]
        for r in rows[1:]:
            p = lam[-1] if len(lam) < 2 else 2 * lam[-1] - lam[-2]
            lam.append(r[np.argmin(abs(r[:, None] - p[None]), axis=0)])
        s = slice(None, None, k // (n - 1))
        w, l = path[s], np.array(lam)[s]
        V = [p.logW(np.repeat(w, len(js)), l.ravel()).reshape(l.shape) for p in P]
        r = V[0] - V[1]
        d = np.max(abs(np.exp(r - r[0]) - 1), axis=1)
        d[~np.isfinite(d)] = np.inf
        worst = max(worst, (float(d.max()), float(w[np.argmax(d)].real)))
    return worst


def count(P, P2, bottom, remax, nb, top=0.12, maxpts=6000):
    """Modes in |Re w| < remax, -bottom kappa_- < Im w < top, over nb angular branches.

    P, P2: the same hole on two angular grids. Method and traps: scripts/knds_mode_count.py.
    """
    y0, y1 = -bottom * P.kappa_m, top
    c = [0 + 1j * y1, -remax + 1j * y1, -remax + 1j * y0, remax + 1j * y0, remax + 1j * y1, 0 + 1j * y1]
    path = np.concatenate([np.linspace(p, q, max(8, int(abs(q - p) / 0.02)), endpoint=False) for p, q in zip(c, c[1:])] + [[c[-1]]])
    e0 = branches(P, P2, path[:1])[0]
    e0 = e0[np.argsort(abs(e0))][:nb]
    # separation constants vary fast; get the labels right on a finer path than W needs
    W = {}
    for _ in range(14):
        lam, amb = follow(P, P2, path, e0)
        if lam is None or amb > 0.35:
            path = np.concatenate([np.stack([path[:-1], (path[:-1] + path[1:]) / 2], 1).ravel(), path[-1:]])
            if len(path) > maxpts:
                return dict(count=None, why=f"branches ambiguous {amb}")
            continue
        todo = [k for k, w in enumerate(path) if w not in W]
        if todo:
            ww = np.repeat(path[todo], nb)
            v = _logW(P, ww, lam[todo].ravel()).reshape(-1, nb)
            near = branches(P, P2, path[todo] + DW)
            l2 = np.array([b[np.argmin(abs(b[:, None] - lam[k][None]), axis=0)] for b, k in zip(near, todo)])
            rate = _wrap(_logW(P, ww + DW, l2.ravel()).reshape(-1, nb) - v) / DW
            for k, x, g in zip(todo, v, rate):
                W[path[k]] = (lam[k], x, g)
        # a branch may have been re-ordered between passes: match values by lambda
        order = [np.argmin(abs(W[w][0][:, None] - l[None]), axis=0) for w, l in zip(path, lam)]
        val = np.array([W[w][1][i] for w, i in zip(path, order)])
        g = np.array([W[w][2][i] for w, i in zip(path, order)])
        if not (np.isfinite(val).all() and np.isfinite(g).all()):     # a NaN would pass every test below
            return dict(count=None, why="W not finite")
        dw = np.diff(path)[:, None]
        pred = (dw * (g[1:] + g[:-1]) / 2).imag
        step = np.diff(val, axis=0).imag
        step = step + 2 * np.pi * np.round((pred - step) / (2 * np.pi))
        bad = np.where(np.max((abs(pred - step) > 0.5) | (abs(dw * np.diff(g, axis=0)) > 1.5), axis=1))[0]
        if len(bad) == 0:
            closed = float(np.max(np.min(abs(lam[-1][:, None] - lam[0][None]), axis=1)))
            return dict(count=float(step.sum() / (2 * np.pi)), closed=closed, points=len(path), amb=amb, worst_mismatch=float(np.max(abs(pred - step))),
                        per_branch=[round(float(s), 3) for s in step.sum(axis=0) / (2 * np.pi)], lam0=[round(float(x.real), 3) for x in e0])
        path = np.insert(path, bad + 1, (path[bad] + path[bad + 1]) / 2)
    return dict(count=None, why="phase not resolved", left=[str(path[k]) for k in bad[:5]])


def separation_residual(a, Q, L, m, w, vs, r, th):
    """(T1, T2, T3) residuals at a point, for X = X0 exp(i psi_theta sigma_2), psi_r = 0."""
    P = KNdSSeparated.__new__(KNdSSeparated)
    KNdSSeparated.__init__(P, a, Q, L, m, vs)
    al, nu, eta = P.al, P.nu, P.eta

    def X(r, th):
        c, sn = np.cos(th), np.sin(th)
        sq, st = np.sqrt(P.Delta(r)), np.sqrt(1 + al * c * c)
        q = np.sqrt((1 - al * eta * c * c) / (1 + al * eta * r * r / a ** 2))
        rb = r + 1j * a * c
        X0 = np.array([[1j * Q * (q * sq + a * sn * st / q) / rb, (q * (r - Q * Q) + 1j * a * c / q) / rb],
                       [-(q * (r - Q * Q) - 1j * a * c / q) / rb.conjugate(), 1j * Q * (q * sq - a * sn * st / q) / rb.conjugate()]]) / np.sqrt(nu)
        psi = np.log(P._e2ipsi(th)) / 2j                        # real; exp(i psi sigma_2) is hermitian^-1-free
        psi = psi.real
        return X0 @ (np.cos(psi) * np.eye(2) + 1j * np.sin(psi) * _S2)
    c, sn = np.cos(th), np.sin(th)
    D, st = P.Delta(r), np.sqrt(1 + al * c * c)
    sq = np.sqrt(D)
    x, h = X(r, th), 1e-4
    d4 = lambda f: (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)
    DX = sq * d4(lambda e: X(r + e, th)) - 1j * st * d4(lambda e: X(r, th + e))
    rb = r + 1j * a * c
    A = np.array([[0, -1j * Q * rb.conjugate() / rb ** 2], [1j * Q * rb / rb.conjugate() ** 2, 0]])
    fT, f0, f1, _ = _fns()
    g = (r, sq, a, Q, 1.0, al)
    alt, (t0c, t0w), (t1c, t1w) = P.angular_fns(np.array([th]))
    ar = fT(*g, 0, 0, 0) - P.a0
    T2 = DX - A @ x - x @ _S2 * (ar + alt[0])
    KK = (1 + al) * (a * m - (r * r + a * a) * w)
    WW = (1 + al) * (m - a * w * sn * sn) / (st * sn)
    b = -vs * WW - 1.5 * c * (1 + al * np.cos(2 * th)) / (st * sn) + 3j * a * st * sn / rb.conjugate()
    F = (1j * vs * KK / sq + 3 * sq / rb.conjugate() - 0.75 * P.dDelta(r) / sq) * np.eye(2) - 1j * np.array(
        [[b, 3 * (rb - Q * Q) / (Q * rb)], [3 * Q * rb / rb.conjugate() ** 2, -b]])
    C = -np.linalg.inv(x) @ F @ np.linalg.inv(x.conj().T)
    X1 = 1 + al
    R0, R1 = (f(*g, KK, X1 * (m - a * w), vs) for f in (f0, f1))
    T0, T1 = t0c[0] + w * t0w[0], t1c[0] + w * t1w[0]
    want = np.array([[R0 + 1j * T0, R1 + 1j * T1], [-R1 + 1j * T1, R0 - 1j * T0]])
    n = np.linalg.norm
    return abs(np.linalg.det(x) - 1), n(T2) / n(DX), n(C - want) / n(C)
