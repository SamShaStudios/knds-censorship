"""Coupled gravito-electromagnetic quasinormal modes of Kerr-Newman, in 2D.

Kerr-Newman perturbations do not separate: gravitational and electromagnetic
modes couple. Dias, Godazgar & Santos (arXiv:1501.04625) reduced the problem to
two coupled PDEs for two gauge-invariant Newman-Penrose fields,

    (F_-2 + Q^2 G_-2) psi_-2 + Q^2 H_-2 psi_-1 = 0
    (F_-1 + Q^2 G_-1) psi_-1 + Q^2 H_-1 psi_-2 = 0,

psi_-2 = rb*^4 Psi_4, psi_-1 ~ (2 Phi_1 Psi_3 - 3 Psi_2 Phi_2), with F, G, H
built from Chandrasekhar's operators (their eqs 7-8; the same table, and the
positive-spin partner, in Mark, Yang, Zimmerman & Chen, arXiv:1409.5800).
This module solves them on a (zeta, x) grid, zeta = r+/r, x = cos theta, as a
quadratic eigenproblem through :class:`bhsim.physics.qnm2d._Pencil2D`. It is
step 2b.1 toward the de Sitter case, which does not appear in the literature.

Construction
------------
Operators are composed SYMBOLICALLY as coefficient dictionaries, one
first-order factor at a time, after each field is written
psi_s = P_s(r) W_s(theta) phi_s with its behaviour factored out:
(r - r+)^{-s - i sigma} at the horizon, e^{i w r} r^{-(2s+1) + 2 i w M} at
infinity, (1 - x)^{|m+s|/2} (1 + x)^{|m-s|/2} at the poles. Composing
numerically instead would differentiate functions with poles at the domain
edge. Every resulting coefficient is regular at the horizon and the poles and
bounded at infinity (measured), and is evaluated in mpmath -- the horizon
cancellations are exact there -- then split into powers of w exactly.

Validation
----------
    Q = 0 (both fields decoupled) vs Leaver, a = 0.7:  grav (2,2) 6e-11,
        and psi_-1 carries the Kerr ELECTROMAGNETIC spectrum, 3e-13
    a = 0 vs Chandrasekhar's decoupled RN potentials (rn_axial_qnm, an
        independent 1D route anchored to Schwarzschild RW and EM at 1e-11):
        both families, l = 2, 3, m = 0, 2: 1e-11
    a = 0.5, Q = 0.3: the negative- and positive-spin systems, transcribed
        independently, agree on every low mode to 5e-9

Horizon conditioning, which decides the sign to use
---------------------------------------------------
In Boyer-Lindquist form, once the ingoing exponent is factored out the
unwanted solution goes as (r - r+)^{s + 2 i sigma}. For s = -2 that is
singular and the collocation excludes it; for s = +2 it is twice
differentiable, polynomials half-represent it, and convergence is geometric
but slow (grav (2,2): 2e-3, 4e-5, 1e-6, 3e-8 at n_r = 20, 28, 36, 44, against
6e-10 already at 20 for s = -2). At a COSMOLOGICAL horizon the roles flip, so
a de Sitter version has one slow boundary whichever sign it uses -- which is
also why kds_teukolsky's s = +2 reads to ~1e-4 and its s = -2 never converged.
"""
from __future__ import annotations

import mpmath as mp
import numpy as np
import sympy as sp
from scipy.linalg import eig as _dense_eig

from .qnm import barycentric_diff_matrix, chebyshev_gauss_nodes
from .qnm2d import _Pencil2D

__all__ = ["build", "KerrNewman2DQNM", "rn_axial_qnm"]

mp.mp.dps = 40

r, x, y, w = sp.symbols("r x y w")
a, rp, rm = sp.symbols("a r_p r_m", positive=True)
I = sp.I
M = (rp + rm) / 2
Q2 = rp * rm - a ** 2
Delta = (r - rp) * (r - rm)
_SYM_A, _SYM_RP, _SYM_RM = a, rp, rm
rb = r + I * a * x
rbs = r - I * a * x


def d_th(c):
    """d/dtheta of an expression in x = cos th, y = sin th."""
    return -y * sp.diff(c, x) + x * sp.diff(c, y)


class Op:
    """sum_{(i,j)} c_ij d_r^i d_th^j, applied to a field phi."""

    def __init__(self, terms):
        self.t = {k: v for k, v in terms.items() if v != 0}

    @staticmethod
    def ident(c=1):
        return Op({(0, 0): sp.sympify(c)})

    def mul(self, f):
        return Op({k: f * v for k, v in self.t.items()})

    def dr(self):
        out = {}
        for (i, j), c in self.t.items():
            out[(i + 1, j)] = out.get((i + 1, j), 0) + c
            out[(i, j)] = out.get((i, j), 0) + sp.diff(c, r)
        return Op(out)

    def dth(self):
        out = {}
        for (i, j), c in self.t.items():
            out[(i, j + 1)] = out.get((i, j + 1), 0) + c
            out[(i, j)] = out.get((i, j), 0) + d_th(c)
        return Op(out)

    def __add__(self, o):
        out = dict(self.t)
        for k, v in o.t.items():
            out[k] = out.get(k, 0) + v
        return Op(out)

    def scale(self, f):
        return self.mul(f)


def field_exponents(s, m):
    sigma = (w * (rp ** 2 + a ** 2) - a * m) / (rp - rm)
    e = -s - I * sigma                         # horizon exponent
    p = -(2 * s + 1) + 2 * I * w * M - e       # so e + p is the infinity power
    g = e / (r - rp) + I * w + p / r           # P_s'/P_s
    k1, k2 = sp.Rational(abs(m + s), 2), sp.Rational(abs(m - s), 2)
    h = (k1 * (1 + x) - k2 * (1 - x)) / y      # W_s'/W_s
    return g, h, (e, p, k1, k2)


def build(m: int, sign: int = -1):
    """Row equations as {row s: {field s': Op}}, conjugated per row.

    sign = -1: Dias-Godazgar-Santos (psi_-2, psi_-1); sign = +1: the
    positive-spin partner from Mark et al. Table I (psi_2, psi_1). The two
    must be isospectral -- an independent transcription to check against.
    """
    Kr = a * m - (r ** 2 + a ** 2) * w
    Kt = m / y - a * w * y
    cot = x / y
    alp = 1 / (3 * (rb ** 2 * M - rb * Q2) + Q2 * rbs)
    alm = 1 / (3 * (rb ** 2 * M - rb * Q2) - Q2 * rbs)
    ex = {s: field_exponents(s, m) for s in ((-2, -1) if sign < 0 else (2, 1))}

    def ops(s):
        g, h, _ = ex[s]

        def D(j):
            return lambda o: o.dr() + o.mul(g + I * Kr / Delta + 2 * j * (r - M) / Delta)

        def Dd(j):
            return lambda o: o.dr() + o.mul(g - I * Kr / Delta + 2 * j * (r - M) / Delta)

        def L(j):
            return lambda o: o.dth() + o.mul(h + Kt + j * cot)

        def Ld(j):
            return lambda o: o.dth() + o.mul(h - Kt + j * cot)

        def mul(f):
            return lambda o: o.mul(f)
        return D, Dd, L, Ld, mul

    def chain(seq, start):
        """Apply the operator sequence right-to-left (seq is written left-to-right)."""
        o = start
        for f in reversed(seq):
            o = f(o)
        return o

    def ratio(s_row, s_col):
        """P_col W_col / (P_row W_row), rational."""
        (_, _, (e1, p1, a1, b1)) = ex[s_row]
        (_, _, (e2, p2, a2, b2)) = ex[s_col]
        radial = (r - rp) ** sp.simplify(e2 - e1) * r ** sp.simplify(p2 - p1)
        d1, d2 = a2 - a1, b2 - b1              # half-integers
        # (1-x)^d1 (1+x)^d2 with y = sqrt(1-x^2)
        ang = sp.Integer(1)
        if (d1 * 2) % 2 == 0 and (d2 * 2) % 2 == 0:
            ang = (1 - x) ** d1 * (1 + x) ** d2
        else:
            # one sqrt of each: (1-x)^d1 (1+x)^d2 = (1-x)^(d1-1/2) (1+x)^(d2-1/2) y
            ang = (1 - x) ** (d1 - sp.Rational(1, 2)) * (1 + x) ** (d2 - sp.Rational(1, 2)) * y
        return radial * ang

    rows = {}
    if sign > 0:
        one = Op.ident()
        # ---- row 2: F = Delta D1 D2^+ + L_-1^+ L2 + 6 i w rb
        D, Dd, L, Ld, mul = ops(2)
        F = chain([mul(Delta), D(1), Dd(2)], one) + chain([Ld(-1), L(2)], one) \
            + one.mul(6 * I * w * rb)
        G = chain([mul(3), Ld(-1), mul(alp * I * a * y)], one) \
            + chain([mul(-1), Ld(-1), mul(alp * rbs), L(2)], one) \
            + chain([D(0), mul(alm * Delta * rbs), Dd(2)], one) \
            + chain([mul(-3), D(0), mul(alm * Delta)], one)
        R = Op.ident(ratio(2, 1))
        H = chain([Ld(-1), mul(alp * rbs), D(0)], R) \
            + chain([mul(3), Ld(-1), mul(alp)], R) \
            + chain([D(0), mul(alm * rbs), Ld(-1)], R) \
            + chain([mul(3), D(0), mul(alm * I * a * y)], R)
        rows[2] = {2: F + G.mul(Q2), 1: H.mul(Q2)}
        # ---- row 1: F = Delta D2^+ D0 + L2 L_-1^+ + 6 i w rb
        D, Dd, L, Ld, mul = ops(1)
        F = chain([mul(Delta), Dd(2), D(0)], one) + chain([L(2), Ld(-1)], one) \
            + one.mul(6 * I * w * rb)
        G = chain([mul(-Delta), Dd(2), mul(alp * rbs), D(0)], one) \
            + chain([mul(-3 * Delta), Dd(2), mul(alp)], one) \
            + chain([L(2), mul(alm * rbs), Ld(-1)], one) \
            + chain([mul(3), L(2), mul(alm * I * a * y)], one)
        R = Op.ident(ratio(1, 2))
        H = chain([mul(-3 * Delta), Dd(2), mul(alp * I * a * y)], R) \
            + chain([mul(Delta), Dd(2), mul(alp * rbs), L(2)], R) \
            + chain([L(2), mul(alm * Delta * rbs), Dd(2)], R) \
            + chain([mul(-3), L(2), mul(alm * Delta)], R)
        rows[1] = {1: F + G.mul(Q2), 2: H.mul(Q2)}
        return rows, ex
    # ---- row -2
    D, Dd, L, Ld, mul = ops(-2)
    one = Op.ident()
    F = chain([mul(Delta), Dd(-1), D(0)], one) + chain([L(-1), Ld(2)], one) \
        + one.mul(-6 * I * w * rb)
    G = chain([mul(Delta), Dd(-1), mul(alm * rbs), D(0)], one) \
        + chain([mul(-3 * Delta), Dd(-1), mul(alm)], one) \
        + chain([mul(-1), L(-1), mul(alp * rbs), Ld(2)], one) \
        + chain([mul(3), L(-1), mul(alp * I * a * y)], one)
    R = Op.ident(ratio(-2, -1))
    H = chain([mul(-Delta), Dd(-1), mul(alm * rbs), L(-1)], R) \
        + chain([mul(-3 * Delta), Dd(-1), mul(alm * I * a * y)], R) \
        + chain([mul(-1), L(-1), mul(alp * rbs * Delta), Dd(-1)], R) \
        + chain([mul(-3), L(-1), mul(alp * Delta)], R)
    rows[-2] = {-2: F + G.mul(Q2), -1: H.mul(Q2)}
    # ---- row -1
    D, Dd, L, Ld, mul = ops(-1)
    F = chain([mul(Delta), D(1), Dd(-1)], one) + chain([Ld(2), L(-1)], one) \
        + one.mul(-6 * I * w * rb)
    G = chain([mul(-1), D(0), mul(alp * rbs * Delta), Dd(-1)], one) \
        + chain([mul(-3), D(0), mul(alp * Delta)], one) \
        + chain([Ld(2), mul(alm * rbs), L(-1)], one) \
        + chain([mul(3), Ld(2), mul(alm * I * a * y)], one)
    R = Op.ident(ratio(-1, -2))
    H = chain([mul(-1), D(0), mul(alp * rbs), Ld(2)], R) \
        + chain([mul(3), D(0), mul(alp * I * a * y)], R) \
        + chain([mul(-1), Ld(2), mul(alm * rbs), D(0)], R) \
        + chain([mul(3), Ld(2), mul(alm)], R)
    rows[-1] = {-1: F + G.mul(Q2), -2: H.mul(Q2)}
    return rows, ex


def to_x(op: Op):
    """d_th -> x derivatives: d_th = -y d_x, d_th^2 = y^2 d_x^2 - x d_x."""
    out = {}
    for (i, j), c in op.t.items():
        if j == 0:
            out[(i, 0)] = out.get((i, 0), 0) + c
        elif j == 1:
            out[(i, 1)] = out.get((i, 1), 0) - y * c
        elif j == 2:
            out[(i, 2)] = out.get((i, 2), 0) + y ** 2 * c
            out[(i, 1)] = out.get((i, 1), 0) - x * c
        else:
            raise ValueError(j)
    return out



# ------------------------------------------------------------- the pencil
W_SAMPLES = (0, 1, -1)
W_CHECK = mp.mpc(0.7, -0.4)


class KerrNewman2DQNM(_Pencil2D):
    """Coupled gravito-electromagnetic QNMs of Kerr-Newman (M = 1), fixed m.

    ``sign = -1`` (default) solves the Dias-Godazgar-Santos system for
    (psi_-2, psi_-1); ``sign = +1`` its positive-spin partner. Same
    spectrum; the negative-spin one converges fastest here (see the
    module docstring).
    """

    def __init__(self, a: float, Q: float, m: int, M: float = 1.0, sign: int = -1):
        assert M == 1.0
        a_, Q_ = mp.mpf(a), mp.mpf(Q)
        disc = mp.sqrt(1 - a_ ** 2 - Q_ ** 2)
        self.rp, self.rm = 1 + disc, 1 - disc
        self.a, self.Q, self.m = a, Q, m
        # module symbols by alias: the argument ``a`` shadows the symbol ``a``
        self.pr = {_SYM_A: a_, _SYM_RP: self.rp, _SYM_RM: self.rm}
        rows, _ = build(m, sign)
        self.fields = sorted(rows, key=lambda s: -abs(s))
        self.fns = {}
        for s, blk in rows.items():
            for sc, op in blk.items():
                for key, c in to_x(op).items():
                    expr = sp.sympify(c).subs(self.pr)
                    self.fns[(s, sc, key)] = sp.lambdify((r, x, y, w), expr, "mpmath")
        self._cache = {}

    def _coeffs(self, zeta, xs):
        """{(s, sc, key): (c0, c1, c2)} as arrays on the tensor grid."""
        out = {}
        worst = 0.0
        for kk, f in self.fns.items():
            c = np.zeros((3, len(zeta), len(xs)), complex)
            for i, z in enumerate(zeta):
                rr = self.rp / mp.mpf(z)
                for j, xx in enumerate(xs):
                    xx = mp.mpf(xx)
                    yy = mp.sqrt(1 - xx * xx)
                    v0, v1, vm = (f(rr, xx, yy, mp.mpf(wv)) for wv in W_SAMPLES)
                    c0 = v0
                    c1 = (v1 - vm) / 2
                    c2 = (v1 + vm) / 2 - v0
                    vc = f(rr, xx, yy, W_CHECK)
                    err = abs(vc - (c0 + c1 * W_CHECK + c2 * W_CHECK ** 2))
                    worst = max(worst, float(err / (1 + abs(vc))))
                    c[:, i, j] = [complex(c0), complex(c1), complex(c2)]
            out[kk] = c
        if worst > 1e-25:
            raise RuntimeError(f"coefficient not quadratic in w: {worst:.1e}")
        return out

    def matrices(self, n_r: int, n_u: int):
        key = (n_r, n_u)
        if key in self._cache:
            return self._cache[key]
        xi = chebyshev_gauss_nodes(n_r)
        zeta = 0.5 * (1.0 + xi)
        Dz = 2.0 * barycentric_diff_matrix(xi)
        xs = chebyshev_gauss_nodes(n_u)
        Dx = barycentric_diff_matrix(xs)
        rp = float(self.rp)
        Ir, Ix = np.eye(n_r), np.eye(n_u)
        # r-derivatives in zeta
        dr = np.diag(-zeta ** 2 / rp) @ Dz
        drr = np.diag(zeta ** 4 / rp ** 2) @ Dz @ Dz + np.diag(2 * zeta ** 3 / rp ** 2) @ Dz
        R = {0: Ir, 1: dr, 2: drr}
        X = {0: Ix, 1: Dx, 2: Dx @ Dx}
        C = self._coeffs(zeta, xs)
        N = n_r * n_u
        idx = {s: k for k, s in enumerate(self.fields)}
        B = [np.zeros((2 * N, 2 * N), complex) for _ in range(3)]
        for (s, sc, (i, j)), c in C.items():
            base = np.kron(R[i], X[j])
            r0, c0 = idx[s] * N, idx[sc] * N
            for p in range(3):
                B[p][r0:r0 + N, c0:c0 + N] += c[p].reshape(-1)[:, None] * base
        self._cache[key] = tuple(B)
        return self._cache[key]



# ------------------------------------------- Reissner-Nordstrom, 1D, reference


def _rn_operator(Q, l, which):
    M = sp.Integer(1)
    Qs = sp.nsimplify(Q)
    disc = sp.sqrt(1 - Qs ** 2)
    rp, rm = 1 + disc, 1 - disc
    mu2 = (l - 1) * (l + 2)
    root = sp.sqrt(9 * M ** 2 + 4 * Qs ** 2 * mu2)
    q = {1: 3 * M + root, 2: 3 * M - root}
    i, j = (1, 2) if which == 1 else (2, 1)
    Delta = (r - rp) * (r - rm)
    V = Delta / r ** 5 * ((mu2 + 2) * r - q[j] * (1 + q[i] / (mu2 * r)))
    kp = rp ** 2 / (rp - rm)
    lnP = -sp.I * w * kp * sp.log(r - rp) + (2 * sp.I * w * M + sp.I * w * kp) * sp.log(r) + sp.I * w * r
    g = sp.diff(lnP, r)
    f = Delta / r ** 2                      # dr*/dr = 1/f
    # (f d_r)(f d_r) Z + (w^2 - V) Z with Z = P phi -> divide by P:
    # f^2 (phi'' + 2 g phi' + (g' + g^2) phi) + f f' (phi' + g phi) + (w^2 - V) phi
    fp = sp.diff(f, r)
    c2 = f ** 2
    c1 = 2 * g * f ** 2 + f * fp
    c0 = f ** 2 * (sp.diff(g, r) + g ** 2) + f * fp * g + w ** 2 - V
    # regularise: divide by f (keeps the horizon regular singular point tame)
    return [sp.lambdify((r, w), sp.together(c / f), "mpmath") for c in (c0, c1, c2)], float(rp)


def _rn_spectrum(Q, l, which, n):
    (f0, f1, f2), rp = _rn_operator(Q, l, which)
    xi = chebyshev_gauss_nodes(n)
    zeta = 0.5 * (1 + xi)
    Dz = 2 * barycentric_diff_matrix(xi)
    dr = np.diag(-zeta ** 2 / rp) @ Dz
    drr = np.diag(zeta ** 4 / rp ** 2) @ Dz @ Dz + np.diag(2 * zeta ** 3 / rp ** 2) @ Dz
    B = [np.zeros((n, n), complex) for _ in range(3)]
    for k, (fk, Dk) in enumerate(((f0, np.eye(n)), (f1, dr), (f2, drr))):
        for i, z in enumerate(zeta):
            rr = mp.mpf(rp) / mp.mpf(z)
            v0, v1, vm = (fk(rr, mp.mpf(wv)) for wv in (0, 1, -1))
            cs = (v0, (v1 - vm) / 2, (v1 + vm) / 2 - v0)
            for p in range(3):
                B[p][i, :] += complex(cs[p]) * Dk[i, :]
    Z, Id = np.zeros((n, n)), np.eye(n)
    ev = _dense_eig(np.block([[Z, Id], [-B[0], -B[1]]]), np.block([[Id, Z], [Z, B[2]]]), right=False)
    return ev[np.isfinite(ev)]


def rn_axial_qnm(Q, l, which, n1=30, n2=40, near=None):
    """Reissner-Nordstrom (M = 1) gravito-EM mode from Chandrasekhar's
    decoupled axial potential Z_which (1: EM-led, 2: gravity-led),
    confirmed at two resolutions; least damped, or nearest ``near``.
    """
    s1, s2 = _rn_spectrum(Q, l, which, n1), _rn_spectrum(Q, l, which, n2)
    ok = [z for z in s1 if z.imag < 0 and z.real > 0.05
          and np.min(np.abs(s2 - z)) < 1e-7 * max(1, abs(z))]
    if near is not None:
        return min(ok, key=lambda z: abs(z - near))
    return max(ok, key=lambda z: z.imag)

