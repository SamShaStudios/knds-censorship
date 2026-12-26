"""Coupled gravito-electromagnetic quasinormal modes of Kerr-Newman-de Sitter.

Derived independently on 2026-09-11; arXiv:2611.09606 (6 November 2026) has
since published a separated form, and its tables agree with this solver to
2e-9 - 2e-6. The equations are the
Dias-Godazgar-Santos Chandrasekhar-form Kerr-Newman system
(:mod:`bhsim.physics.kn_qnm2d`) with Carter's tetrad blocks,

    D_j  = d_r + i K_r/Dr + j Dr'/Dr,                K_r  = Xi (a m - (r^2+a^2) w)
    L_j  = sqrt(Dth) d_th + K_th + j (sqrt(Dth) sin th)'/sin th,
                                                     K_th = Xi (m/sin th - a w sin th)/sqrt(Dth)
    Delta -> Dr,  i a sin th -> i a sin th sqrt(Dth),  -6 i w rb -> -6 i Xi w rb,
    alpha_pm unchanged (Psi_2 and Phi_1 keep their Kerr-Newman forms),

plus -2 Lambda Sigma on the psi_-2 row and -4 Lambda Sigma on the psi_-1 row.

How they were obtained -- derived, then proven, rather than transcribed
----------------------------------------------------------------------
The published NP-form equations (arXiv:2205.13072 eqs 2.19, 2.21) carry
misprints, so the de Sitter system was built by generalising the verified
Chandrasekhar form and letting :mod:`bhsim.physics.np_oracle` -- random exact
local solutions of the linearised Einstein-Maxwell-Lambda equations -- measure
what was missing. It found exactly -2 Lambda Sigma and -4 Lambda Sigma (and
which of four candidate i a sin th generalisations is right), and the result
then sits within 2e-15 - 8e-14 of the true-equation space at eight generic
(a, Q, Lambda, r, theta), spin up to 0.9 and Lambda up to 0.2, with nothing
fitted.

Boundary behaviour factored out: (r - r+)^{-s + i K_r(r+)/Dr'(r+)} at the
event horizon, (rc - r)^{-i K_r(rc)/Dr'(rc)} at the cosmological horizon (no
spin shift there, as in :mod:`bhsim.physics.kds_teukolsky`), and
(1 - x)^{|m+s|/2} (1 + x)^{|m-s|/2} at the poles. Every coefficient is then
regular at all four boundaries (measured). At rc the unwanted solution is the
twice-differentiable one, so radial convergence is slower there.
"""
from __future__ import annotations

import mpmath as mp
import numpy as np
import sympy as sp

from .kn_qnm2d import Op, d_th, to_x
from .qnm import barycentric_diff_matrix, chebyshev_gauss_nodes


def _radau(n, include):
    """Chebyshev-Gauss-Radau nodes on [-1, 1], ascending, containing one end."""
    x = np.sort(np.cos(2.0 * np.pi * np.arange(n) / (2.0 * n - 1.0)))   # has +1
    return x if include == +1 else np.sort(-x)


def _lobatto(n):
    return np.sort(np.cos(np.pi * np.arange(n) / (n - 1.0)))
from .qnm2d import _Pencil2D

__all__ = ["build", "KNdS2DQNM", "knds_horizons", "rnds_axial"]

mp.mp.dps = 40
r, x, y, w = sp.symbols("r x y w")
a, rp, rc, M, L = sp.symbols("a r_p r_c M Lambda", positive=True)
Q = sp.symbols("Q", positive=True)
I = sp.I
Xi = 1 + L * a ** 2 / 3
Dr = (r ** 2 + a ** 2) * (1 - L * r ** 2 / 3) - 2 * M * r + Q ** 2
dDr = sp.diff(Dr, r)
Dth = 1 + L * a ** 2 * x ** 2 / 3
sq = sp.sqrt(Dth)
rb = r + I * a * x
rbs = r - I * a * x
Sig = r ** 2 + a ** 2 * x ** 2
Q2 = Q ** 2


def build(m: int, sign: int = -1):
    assert sign == -1
    Kr = Xi * (a * m - (r ** 2 + a ** 2) * w)
    Kt = Xi * (m / y - a * w * y) / sq
    # (sqrt(Dth) sin)'/sin with d/dth = -y d/dx + x d/dy:  sqrt(Dth) cot + d_th sqrt(Dth)
    cotg = sq * x / y + d_th(sq)
    alp = 1 / (3 * (rb ** 2 * M - rb * Q2) + Q2 * rbs)
    alm = 1 / (3 * (rb ** 2 * M - rb * Q2) - Q2 * rbs)
    ias = I * a * y * sq

    def ex(s):
        Krp = Kr.subs(r, rp)
        Krc = Kr.subs(r, rc)
        ep = -s + I * Krp / dDr.subs(r, rp)
        ec = -I * Krc / dDr.subs(r, rc)
        g = ep / (r - rp) - ec / (rc - r)
        k1, k2 = sp.Rational(abs(m + s), 2), sp.Rational(abs(m - s), 2)
        h = (k1 * (1 + x) - k2 * (1 - x)) / y
        return g, h, (ep, ec, k1, k2)
    E = {s: ex(s) for s in (-2, -1)}

    def ops(s):
        g, h, _ = E[s]
        D = lambda j: (lambda o: o.dr() + o.mul(g + I * Kr / Dr + j * dDr / Dr))
        Dd = lambda j: (lambda o: o.dr() + o.mul(g - I * Kr / Dr + j * dDr / Dr))
        Lo = lambda j: (lambda o: o.dth().mul(1) if False else _Lop(o, h, Kt, cotg, j, +1))
        Ld = lambda j: (lambda o: _Lop(o, h, Kt, cotg, j, -1))
        mul = lambda fct: (lambda o: o.mul(fct))
        return D, Dd, Lo, Ld, mul

    def chain(seq, start):
        o = start
        for fn in reversed(seq):
            o = fn(o)
        return o

    def ratio(s_row, s_col):
        (_, _, (e1p, e1c, a1, b1)) = E[s_row]
        (_, _, (e2p, e2c, a2, b2)) = E[s_col]
        radial = (r - rp) ** sp.simplify(e2p - e1p) * (rc - r) ** sp.simplify(e2c - e1c)
        d1, d2 = a2 - a1, b2 - b1
        if (d1 * 2) % 2 == 0 and (d2 * 2) % 2 == 0:
            ang = (1 - x) ** d1 * (1 + x) ** d2
        else:
            ang = (1 - x) ** (d1 - sp.Rational(1, 2)) * (1 + x) ** (d2 - sp.Rational(1, 2)) * y
        return radial * ang

    one = Op.ident()
    rows = {}
    D, Dd, Lo, Ld, mul = ops(-2)
    F = chain([mul(Dr), Dd(-1), D(0)], one) + chain([Lo(-1), Ld(2)], one) \
        + one.mul(-6 * I * Xi * w * rb - 2 * L * Sig)
    G = chain([mul(Dr), Dd(-1), mul(alm * rbs), D(0)], one) \
        + chain([mul(-3 * Dr), Dd(-1), mul(alm)], one) \
        + chain([mul(-1), Lo(-1), mul(alp * rbs), Ld(2)], one) \
        + chain([mul(3), Lo(-1), mul(alp * ias)], one)
    R = Op.ident(ratio(-2, -1))
    H = chain([mul(-Dr), Dd(-1), mul(alm * rbs), Lo(-1)], R) \
        + chain([mul(-3 * Dr), Dd(-1), mul(alm * ias)], R) \
        + chain([mul(-1), Lo(-1), mul(alp * rbs * Dr), Dd(-1)], R) \
        + chain([mul(-3), Lo(-1), mul(alp * Dr)], R)
    rows[-2] = {-2: F + G.mul(Q2), -1: H.mul(Q2)}
    D, Dd, Lo, Ld, mul = ops(-1)
    F = chain([mul(Dr), D(1), Dd(-1)], one) + chain([Ld(2), Lo(-1)], one) \
        + one.mul(-6 * I * Xi * w * rb - 4 * L * Sig)
    G = chain([mul(-1), D(0), mul(alp * rbs * Dr), Dd(-1)], one) \
        + chain([mul(-3), D(0), mul(alp * Dr)], one) \
        + chain([Ld(2), mul(alm * rbs), Lo(-1)], one) \
        + chain([mul(3), Ld(2), mul(alm * ias)], one)
    R = Op.ident(ratio(-1, -2))
    H = chain([mul(-1), D(0), mul(alp * rbs), Ld(2)], R) \
        + chain([mul(3), D(0), mul(alp * ias)], R) \
        + chain([mul(-1), Ld(2), mul(alm * rbs), D(0)], R) \
        + chain([mul(3), Ld(2), mul(alm)], R)
    rows[-1] = {-1: F + G.mul(Q2), -2: H.mul(Q2)}
    return rows, E


def _Lop(o, h, Kt, cotg, j, sgn):
    """(sqrt(Dth) (d_th + h) + sgn K_th + j cotg) applied to Op o."""
    return o.dth().mul(sq) + o.mul(sq * h + sgn * Kt + j * cotg)


_A, _Q, _L, _M, _RP, _RC = a, Q, L, M, rp, rc


def knds_horizons(a, Q, L, M=1.0):
    c = [-L / 3, 0, 1 - L * a ** 2 / 3, -2 * M, a ** 2 + Q ** 2]
    rts = sorted(float(z.real) for z in np.roots(c) if abs(z.imag) < 1e-9 and z.real > 0)
    f = lambda rr: (rr ** 2 + a ** 2) * (1 - L * rr ** 2 / 3) - 2 * M * rr + Q ** 2
    return [mp.findroot(f, mp.mpf(h)) for h in rts]


class KNdS2DQNM(_Pencil2D):
    """Coupled gravito-EM QNMs of Kerr-Newman-de Sitter (M = 1), fixed m,
    on (zeta, cos theta), zeta affine between r+ and rc."""

    def __init__(self, a, Q, L, m, rmap: str = "inverse", grav_only: bool = False,
                 splits: tuple = ()):
        # splits (inverse map only): interior z at which the radius is cut into
        # sub-domains of n_r nodes EACH. A single long domain fails at small Lambda
        # and near-extremal charge in a telling way -- more nodes make it WORSE
        # (n_r = 110-170 wander 7e-4 where 56 vs 72 agree to 1e-8), which is
        # spectral-differentiation roundoff, not missing resolution. Cutting it
        # keeps each polynomial's degree low. The r+ and rc ends are still never
        # collocated (every coefficient vanishes there): end domains use Radau
        # nodes holding only their interface end, interior domains Lobatto, and
        # each interface replaces its two coincident PDE rows by continuity of the
        # value and of d/dz. Those rows carry no w, so B2 is singular and the dense
        # path takes QZ; shift-invert is unaffected. Validated 2026-09-12: the
        # Lambda = 0.02 gap to 1e-7 for splits (0.5,) and (0.2, 0.6), and the de
        # Sitter dipole on 2H to 2e-5 at Lambda = 0.0025, split-independently.
        self.splits = tuple(splits)
        if self.splits and rmap != "inverse":
            raise ValueError("splits needs rmap='inverse'")
        # grav_only (Q = 0 only): keep just the psi_-2 row. At Q = 0 the psi_-1 row
        # carries the ELECTROMAGNETIC spectrum, which a gravitational gap must not see
        if grav_only and Q != 0:
            raise ValueError("grav_only needs Q = 0: with charge the fields couple")
        # 'inverse': z = (1/r+ - 1/r)/(1/r+ - 1/rc) puts resolution near the hole and
        # compresses the far region -- on the long small-Lambda domains the affine
        # map moved a mode 1e-2 between n_r = 56 and 72
        self.rmap = rmap
        hz = knds_horizons(a, Q, L)
        self.rp, self.rc = hz[-2], hz[-1]
        self.a, self.Q, self.L, self.m = a, Q, L, m
        pr = {_A: mp.mpf(a), _Q: mp.mpf(Q), _L: mp.mpf(L), _M: 1, _RP: self.rp, _RC: self.rc}
        rows, _ = build(m)
        if grav_only:
            rows = {-2: {-2: rows[-2][-2]}}
        self.fields = sorted(rows)
        self.fns = {}
        for s, blk in rows.items():
            for sc, op in blk.items():
                for key, c in to_x(op).items():
                    self.fns[(s, sc, key)] = sp.lambdify((r, x, y, w), sp.sympify(c).subs(pr), "mpmath")
        self._cache = {}

    def matrices(self, n_r, n_u):
        if self.splits:
            return self._matrices_multidomain(n_r, n_u)
        if (n_r, n_u) in self._cache:
            return self._cache[(n_r, n_u)]
        xi = chebyshev_gauss_nodes(n_r)
        zeta = 0.5 * (1 + xi)
        span = self.rc - self.rp
        Dz = 2 * barycentric_diff_matrix(xi)
        if self.rmap == "inverse":
            ip, ic = 1 / self.rp, 1 / self.rc
            rnodes = [1 / (ip - (ip - ic) * mp.mpf(z)) for z in zeta]
            # z'(r) = 1/((ip - ic) r^2), z''(r) = -2/((ip - ic) r^3)
            zr = np.array([float(1 / ((ip - ic) * rr ** 2)) for rr in rnodes])
            zrr = np.array([float(-2 / ((ip - ic) * rr ** 3)) for rr in rnodes])
        else:
            rnodes = [self.rp + span * mp.mpf(z) for z in zeta]
            zr = np.full(n_r, float(1 / span))
            zrr = np.zeros(n_r)
        xs = chebyshev_gauss_nodes(n_u)
        Dx = barycentric_diff_matrix(xs)
        R = {0: np.eye(n_r), 1: np.diag(zr) @ Dz,
             2: np.diag(zr ** 2) @ Dz @ Dz + np.diag(zrr) @ Dz}
        X = {0: np.eye(n_u), 1: Dx, 2: Dx @ Dx}
        N = n_r * n_u
        idx = {s: k for k, s in enumerate(self.fields)}
        nf = len(self.fields)
        B = [np.zeros((nf * N, nf * N), complex) for _ in range(3)]
        for (s, sc, (i, j)), f in self.fns.items():
            c = np.zeros((3, n_r, n_u), complex)
            for ii, rr in enumerate(rnodes):
                for jj, xx in enumerate(xs):
                    xx = mp.mpf(xx); yy = mp.sqrt(1 - xx * xx)
                    v0, v1, vm = (f(rr, xx, yy, mp.mpf(wv)) for wv in (0, 1, -1))
                    c[:, ii, jj] = [complex(v0), complex((v1 - vm) / 2), complex((v1 + vm) / 2 - v0)]
            base = np.kron(R[i], X[j])
            r0, c0 = idx[s] * N, idx[sc] * N
            for p in range(3):
                B[p][r0:r0 + N, c0:c0 + N] += c[p].reshape(-1)[:, None] * base
        self._cache[(n_r, n_u)] = tuple(B)
        return self._cache[(n_r, n_u)]

    def _matrices_multidomain(self, n_r, n_u):
        key = (n_r, n_u, self.splits)
        if key in self._cache:
            return self._cache[key]
        edges = (0.0,) + self.splits + (1.0,)
        nd = len(edges) - 1
        ip, ic = 1 / self.rp, 1 / self.rc
        doms, starts, off = [], [], 0
        for d in range(nd):
            xi = _radau(n_r, +1) if d == 0 else (_radau(n_r, -1) if d == nd - 1 else _lobatto(n_r))
            lo, hi = edges[d], edges[d + 1]
            doms.append((lo + (hi - lo) * (1 + xi) / 2, (2.0 / (hi - lo)) * barycentric_diff_matrix(xi)))
            starts.append(off)
            off += n_r
        NR = off
        zall = np.concatenate([z for z, _ in doms])
        rnodes = [1 / (ip - (ip - ic) * mp.mpf(float(z))) for z in zall]
        zr = np.array([float(1 / ((ip - ic) * rr ** 2)) for rr in rnodes])
        zrr = np.array([float(-2 / ((ip - ic) * rr ** 3)) for rr in rnodes])
        Dz = np.zeros((NR, NR))
        for s0, (_, D) in zip(starts, doms):
            Dz[s0:s0 + n_r, s0:s0 + n_r] = D
        xs = chebyshev_gauss_nodes(n_u)
        Dx = barycentric_diff_matrix(xs)
        R = {0: np.eye(NR), 1: np.diag(zr) @ Dz,
             2: np.diag(zr ** 2) @ Dz @ Dz + np.diag(zrr) @ Dz}
        X = {0: np.eye(n_u), 1: Dx, 2: Dx @ Dx}
        N = NR * n_u
        idx = {s: k for k, s in enumerate(self.fields)}
        nf = len(self.fields)
        Bm = [np.zeros((nf * N, nf * N), complex) for _ in range(3)]
        for (s, sc, (i, j)), f in self.fns.items():
            c = np.zeros((3, NR, n_u), complex)
            for ii, rr in enumerate(rnodes):
                for jj, xx in enumerate(xs):
                    xx = mp.mpf(xx); yy = mp.sqrt(1 - xx * xx)
                    v0, v1, vm = (f(rr, xx, yy, mp.mpf(wv)) for wv in (0, 1, -1))
                    c[:, ii, jj] = [complex(v0), complex((v1 - vm) / 2), complex((v1 + vm) / 2 - v0)]
            base = np.kron(R[i], X[j])
            r0, c0 = idx[s] * N, idx[sc] * N
            for p in range(3):
                Bm[p][r0:r0 + N, c0:c0 + N] += c[p].reshape(-1)[:, None] * base
        for d in range(nd - 1):
            a_last, b_first = starts[d] + n_r - 1, starts[d + 1]
            for s in self.fields:
                f0 = idx[s] * N
                for ju in range(n_u):
                    rv, rd = f0 + a_last * n_u + ju, f0 + b_first * n_u + ju
                    for p in range(3):
                        Bm[p][rv, :] = 0.0
                        Bm[p][rd, :] = 0.0
                    Bm[0][rv, rv] = 1.0                                # value continuity
                    Bm[0][rv, rd] = -1.0
                    for k in range(n_r):                               # d/dz continuity
                        Bm[0][rd, f0 + (starts[d] + k) * n_u + ju] += Dz[a_last, starts[d] + k]
                        Bm[0][rd, f0 + (starts[d + 1] + k) * n_u + ju] -= Dz[b_first, starts[d + 1] + k]
        self._cache[key] = tuple(Bm)
        return self._cache[key]


def rnds_axial(Q, L, l, which, n=90):
    """Reissner-Nordstrom-de Sitter gravito-EM modes from Chandrasekhar's
    decoupled axial potentials, Lambda entering through f only -- the
    independent 1D reference for the a -> 0 limit."""
    from ..metrics import ReissnerNordstromDeSitter
    from .qnm import ScalarQNM
    met = ReissnerNordstromDeSitter(M=1.0, Q=Q, Lambda=L)
    mu2 = (l - 1) * (l + 2)
    root = np.sqrt(9 + 4 * Q ** 2 * mu2)
    q = {1: 3 + root, 2: 3 - root}
    i, j = (1, 2) if which == 1 else (2, 1)
    f = lambda rr: 1 - 2 / rr + Q ** 2 / rr ** 2 - L * rr ** 2 / 3
    V = lambda rr: f(rr) * ((mu2 + 2) / rr ** 2 - q[j] / rr ** 3 + 4 * Q ** 2 / rr ** 4)
    return ScalarQNM(met, ell=l, potential=V).modes(n=n)

