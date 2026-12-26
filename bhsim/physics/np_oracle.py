"""An exact local-solution oracle for NP-form perturbation equations.

A master equation derived from the Newman-Penrose identities is a LOCAL
identity: it holds for every solution of the linearised Einstein-Maxwell-
Lambda equations at every point. This module tests candidate equations that
way, with nothing taken on trust:

  1. Taylor jets (order K) of h_ab and a_a at a point P; the linearised field
     equations on the jets are a linear system whose null space is the space
     of exact local solutions (dim ~800 of 980 at K = 4).
  2. For each solution: perturbed tetrad, perturbed Weyl and Maxwell scalars
     by first-order dual arithmetic; the gauge-invariant
     phi_-2 = Psi_4, phi_-1 = 2 Phi_1 Psi_3 - 3 Psi_2 Phi_2.
  3. An operator on (phi_-2, phi_-1) at P is 30 numbers (value, 4 first and
     10 second derivatives per field). The TRUE equations are the null space
     of ~64 solutions' values -- 2-dimensional, with a clean gap (1e-2 ->
     1e-15). A candidate's distance from that space is its error; unknown
     corrections are fitted onto it.

Controls it passes: pure-gauge perturbations give phi = 0 (5e-16); the
textbook Teukolsky equation (Q = 0) and Dias-Godazgar-Santos's
Chandrasekhar-form Kerr-Newman system (1e-14). It is how the Kerr-Newman-de
Sitter coupled system in :mod:`bhsim.physics.kn_qnm2d` was derived, and how
the misprints in the published NP forms were found. Built 2026-09-11.

Metric and potential as scripts/verify_knds_metric.py (field-equation
verified, k = 1/Xi), NP signature (+,-,-,-), Carter's tetrad.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
import sympy as sp

t_, r_, th_, ph_ = sp.symbols("t r theta phi", real=True)
XS = [t_, r_, th_, ph_]
t, r, th, ph = t_, r_, th_, ph_
R4 = range(4)
rng = range(4)
PAIRS = [(i, j) for i in R4 for j in R4 if i <= j]


def background(M, a, L, Q):
    Xi = 1 + L * a ** 2 / 3
    rho2 = r ** 2 + a ** 2 * sp.cos(th) ** 2
    s2 = sp.sin(th) ** 2
    Dr = (r ** 2 + a ** 2) * (1 - L * r ** 2 / 3) - 2 * M * r + Q ** 2
    Dth = 1 + L * a ** 2 * sp.cos(th) ** 2 / 3
    e0 = [1, 0, 0, -a * s2]
    e3 = [a, 0, 0, -(r ** 2 + a ** 2)]
    g = sp.zeros(4, 4)
    for i in rng:
        for j in rng:
            g[i, j] = (-Dr / (Xi ** 2 * rho2) * e0[i] * e0[j]
                       + Dth * s2 / (Xi ** 2 * rho2) * e3[i] * e3[j])
    g[1, 1] = rho2 / Dr
    g[2, 2] = rho2 / Dth
    g = -g                                    # NP signature (+,-,-,-)
    A = [-(Q / Xi) * r / rho2 * e for e in e0]
    I = sp.I
    rb = r + I * a * sp.cos(th)
    l = [Xi * (r ** 2 + a ** 2) / Dr, 1, 0, Xi * a / Dr]
    n = [Xi * (r ** 2 + a ** 2) / (2 * rho2), -Dr / (2 * rho2), 0, Xi * a / (2 * rho2)]
    mm = [I * Xi * a * sp.sin(th), 0, Dth, I * Xi / sp.sin(th)]
    m = [c / (sp.sqrt(2) * rb * sp.sqrt(Dth)) for c in mm]
    mb = [sp.conjugate(c) for c in m]
    return dict(g=g, A=A, l=l, n=n, m=m, mb=mb, Xi=Xi, Dr=Dr, Dth=Dth, rho2=rho2)



NV = 4
t_, r_, th_, ph_ = sp.symbols("t r theta phi", real=True)
XS = [t_, r_, th_, ph_]


# ---------------------------------------------------------------- jets
class Space:
    def __init__(self, K):
        self.K = K
        self.mi = [m for d in range(K + 1) for m in itertools.product(range(d + 1), repeat=NV) if sum(m) == d]
        self.mi = sorted(set(self.mi), key=lambda m: (sum(m), m))
        self.ix = {m: i for i, m in enumerate(self.mi)}
        self.n = len(self.mi)
        P, Qq, R = [], [], []
        for i, a in enumerate(self.mi):
            for j, b in enumerate(self.mi):
                c = tuple(x + y for x, y in zip(a, b))
                if sum(c) <= K:
                    P.append(i); Qq.append(j); R.append(self.ix[c])
        self.P, self.Q, self.R = map(np.array, (P, Qq, R))
        self.dsrc, self.dfac = [], []
        for v in range(NV):
            src = np.zeros(self.n, int); fac = np.zeros(self.n)
            for i, a in enumerate(self.mi):
                b = list(a); b[v] += 1; b = tuple(b)
                if b in self.ix:
                    src[i] = self.ix[b]; fac[i] = b[v]
                else:
                    src[i] = 0; fac[i] = 0.0
            self.dsrc.append(src); self.dfac.append(fac)


class Jet:
    """Truncated Taylor jet; arr shape (n, *extra)."""
    S: Space = None

    def __init__(self, arr):
        self.a = arr

    @classmethod
    def const(cls, c, extra=()):
        a = np.zeros((cls.S.n,) + extra, complex)
        a[0] = c
        return cls(a)

    @classmethod
    def zero(cls, extra=()):
        return cls(np.zeros((cls.S.n,) + extra, complex))

    def __add__(self, o):
        if not isinstance(o, Jet):
            b = self.a.copy(); b[0] = b[0] + o; return Jet(b)
        return Jet(_bc_add(self.a, o.a))

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.a)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.a * o)
        S = self.S
        A, B = self.a, o.a
        if A.ndim == 1 and B.ndim == 1:
            out = np.zeros(S.n, complex)
            np.add.at(out, S.R, A[S.P] * B[S.Q])
            return Jet(out)
        # one side carries extra dims
        if A.ndim == 1:
            A, B = B, A
        extra = A.shape[1:]
        out = np.zeros((S.n,) + extra, complex)
        prod = A[S.P] * B[S.Q].reshape((-1,) + (1,) * len(extra))
        np.add.at(out, S.R, prod)
        return Jet(out)

    __rmul__ = __mul__

    def d(self, v):
        S = self.S
        f = S.dfac[v].reshape((-1,) + (1,) * (self.a.ndim - 1))
        return Jet(self.a[S.dsrc[v]] * f)

    def inv(self):
        """1/f for a jet with extra = () (background only)."""
        c0 = self.a[0]
        x = Jet.const(1 / c0)
        for _ in range(self.S.K + 1):         # Newton: x <- x (2 - f x)
            x = x * (2 - self * x)
        return x

    @property
    def v(self):
        return self.a[0]


def _bc_add(A, B):
    if A.ndim == B.ndim:
        return A + B
    if A.ndim < B.ndim:
        A, B = B, A
    Bb = np.zeros_like(A)
    Bb[...] = B.reshape(B.shape + (1,) * (A.ndim - B.ndim))
    return A + Bb


class Dual:
    """background + eps * perturbation; both Jets."""

    def __init__(self, b, p=None):
        self.b = b
        self.p = p

    def __add__(self, o):
        if not isinstance(o, Dual):
            return Dual(self.b + o, self.p)
        return Dual(self.b + o.b, _padd(self.p, o.p))

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.b, None if self.p is None else -self.p)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, Dual):
            return Dual(self.b * o, None if self.p is None else self.p * o)
        p = _padd(None if self.p is None else self.p * o.b, None if o.p is None else self.b * o.p)
        return Dual(self.b * o.b, p)

    __rmul__ = __mul__

    def d(self, v):
        return Dual(self.b.d(v), None if self.p is None else self.p.d(v))


def _padd(x, y):
    if x is None:
        return y
    if y is None:
        return x
    return x + y


# ---------------------------------------------------------- background
def taylor_jet(expr, r0, th0):
    """Jet of a sympy expression in (r, theta) at (r0, th0)."""
    S = Jet.S
    arr = np.zeros(S.n, complex)
    e = sp.sympify(expr)
    cache = {}
    for i, m in enumerate(S.mi):
        if m[0] or m[3]:
            continue
        key = (m[1], m[2])
        de = e
        for _ in range(m[1]):
            de = sp.diff(de, r_)
        for _ in range(m[2]):
            de = sp.diff(de, th_)
        val = complex(sp.N(de.subs({r_: r0, th_: th0}), 30))
        arr[i] = val / (math.factorial(m[1]) * math.factorial(m[2]))
    return Jet(arr)


def setup(M, a, L, Q, r0, th0, K):
    Jet.S = Space(K)
    bg = background(M, a, L, Q)
    # NP-signature metric and its inverse, exact
    gNP = bg["g"]
    gi = sp.simplify(gNP.inv())
    J = lambda e: taylor_jet(e, r0, th0)
    G = [[J(gNP[i, j]) for j in range(4)] for i in range(4)]
    GI = [[J(gi[i, j]) for j in range(4)] for i in range(4)]
    tet = {k: [J(c) for c in bg[k]] for k in ("l", "n", "m", "mb")}
    A = [J(c) for c in bg["A"]]
    return dict(G=G, GI=GI, tet=tet, A=A, L=L, bg=bg)


# ------------------------------------------------ geometry with duals
def christoffel(g, gi):
    """Gam^a_{bc} from lower g and inverse gi (lists of Dual)."""
    R4 = range(4)
    low = [[[(g[a][b].d(c) + g[a][c].d(b) - g[b][c].d(a)) * 0.5 for c in R4] for b in R4] for a in R4]
    return [[[sum((gi[a][s] * low[s][b][c] for s in R4), Dual(Jet.zero())) for c in R4] for b in R4] for a in R4]


def riemann_up(Gam):
    R4 = range(4)
    out = {}
    for a, b, c, d in itertools.product(R4, R4, R4, R4):
        if c >= d:
            continue
        v = Gam[a][d][b].d(c) - Gam[a][c][b].d(d)
        for e in R4:
            v = v + Gam[a][c][e] * Gam[e][d][b] - Gam[a][d][e] * Gam[e][c][b]
        out[a, b, c, d] = v
        out[a, b, d, c] = -v
    for a, b, c in itertools.product(R4, R4, R4):
        out[a, b, c, c] = Dual(Jet.zero())
    return out


def fields(bgd, hpert, apert):
    """Build Dual metric (NP signature), inverse, tetrad, potential."""
    R4 = range(4)
    G, GI = bgd["G"], bgd["GI"]
    hNP = None if hpert is None else [[-hpert[i][j] for j in R4] for i in R4]
    g = [[Dual(G[i][j], None if hNP is None else hNP[i][j]) for j in R4] for i in R4]
    if hNP is None:
        gi = [[Dual(GI[i][j]) for j in R4] for i in R4]
    else:
        # delta g^{ij} = - g^{ia} h_ab g^{bj}
        gih = [[sum((GI[i][k] * hNP[k][j] for k in R4), Jet.zero(hNP[0][0].a.shape[1:])) for j in R4] for i in R4]
        dgi = [[-sum((gih[i][k] * GI[k][j] for k in R4), Jet.zero(hNP[0][0].a.shape[1:])) for j in R4] for i in R4]
        gi = [[Dual(GI[i][j], dgi[i][j]) for j in R4] for i in R4]
    # tetrad: delta e^mu = -1/2 g^{mu s} h_{s nu} e^nu
    tet = {}
    for k, vec in bgd["tet"].items():
        if hNP is None:
            tet[k] = [Dual(vec[mu]) for mu in R4]
        else:
            he = [sum((hNP[s][nu] * vec[nu] for nu in R4), Jet.zero(hNP[0][0].a.shape[1:])) for s in R4]
            de = [-0.5 * sum((GI[mu][s] * he[s] for s in R4), Jet.zero(hNP[0][0].a.shape[1:])) for mu in R4]
            tet[k] = [Dual(vec[mu], de[mu]) for mu in R4]
    A = [Dual(bgd["A"][mu], None if apert is None else apert[mu]) for mu in R4]
    return g, gi, tet, A


def contract4(Rdn, v1, v2, v3, v4):
    R4 = range(4)
    out = Dual(Jet.zero())
    for a, b, c, d in itertools.product(R4, R4, R4, R4):
        if c == d or a == b:
            continue
        out = out + Rdn[a, b, c, d] * v1[a] * v2[b] * v3[c] * v4[d]
    return out


def np_scalars(g, gi, tet, A):
    """Psi_2,3,4 and Phi_1,2 (Duals) for metric g (NP signature)."""
    R4 = range(4)
    Gam = christoffel(g, gi)
    Rup = riemann_up(Gam)
    Rdn = {k: sum((g[k[0]][e] * Rup[(e,) + k[1:]] for e in R4), Dual(Jet.zero())) for k in Rup}
    Ric = [[sum((Rup[a, b, a, d] for a in R4), Dual(Jet.zero())) for d in R4] for b in R4]
    Rs = sum((gi[b][d] * Ric[b][d] for b in R4 for d in R4), Dual(Jet.zero()))

    def C(a, b, c, d):
        return (Rdn[a, b, c, d]
                - (g[a][c] * Ric[d][b] - g[a][d] * Ric[c][b] - g[b][c] * Ric[d][a] + g[b][d] * Ric[c][a]) * 0.5
                + Rs * (g[a][c] * g[d][b] - g[a][d] * g[c][b]) * (1.0 / 6.0))
    l, n, m, mb = tet["l"], tet["n"], tet["m"], tet["mb"]

    def Cc(v1, v2, v3, v4):
        out = Dual(Jet.zero())
        for a, b, c, d in itertools.product(R4, R4, R4, R4):
            if a == b or c == d:
                continue
            out = out + C(a, b, c, d) * v1[a] * v2[b] * v3[c] * v4[d]
        return out
    psi0 = -Cc(l, m, l, m)
    psi2 = -Cc(l, m, mb, n)
    psi3 = -Cc(l, n, mb, n)
    psi4 = -Cc(n, mb, n, mb)
    F = [[A[nu].d(mu) - A[mu].d(nu) for nu in R4] for mu in R4]

    def Fc(v1, v2):
        return sum((F[mu][nu] * v1[mu] * v2[nu] for mu in R4 for nu in R4), Dual(Jet.zero()))
    phi1 = (Fc(l, n) + Fc(mb, m)) * 0.5
    phi2 = Fc(mb, n)
    return dict(psi0=psi0, psi2=psi2, psi3=psi3, psi4=psi4, phi1=phi1, phi2=phi2, Gam=Gam, Ric=Ric, Rs=Rs, F=F)



def conj(J):
    return Jet(np.conj(J.a))


def ricci(Gam):
    Z = Dual(Jet.zero())
    out = [[None] * 4 for _ in R4]
    for b, d in itertools.product(R4, R4):
        v = Z
        for a in R4:
            v = v + Gam[a][d][b].d(a) - Gam[a][a][b].d(d)
            for e in R4:
                v = v + Gam[a][a][e] * Gam[e][d][b] - Gam[a][d][e] * Gam[e][a][b]
        out[b][d] = v
    return out


def field_eqs(bgd, hp, ap):
    """E_ab (10) and Maxwell (4) as Duals, NP-signature form:
    E = Ric + Lambda gNP + 2 (F F gNP^-1 - 1/4 gNP F^2),  M^b = nabla_a F^{ab}."""
    g, gi, tet, A = fields(bgd, hp, ap)
    Gam = christoffel(g, gi)
    Ric = ricci(Gam)
    Z = Dual(Jet.zero())
    F = [[A[nu].d(mu) - A[mu].d(nu) for nu in R4] for mu in R4]
    Fup = [[sum((gi[a][c] * gi[b][d] * F[c][d] for c in R4 for d in R4), Z) for b in R4] for a in R4]
    F2 = sum((F[c][d] * Fup[c][d] for c in R4 for d in R4), Z)
    L = float(bgd["L"])
    E = {}
    for a, b in PAIRS:
        FF = sum((F[a][c] * F[b][d] * gi[c][d] for c in R4 for d in R4), Z)
        E[a, b] = Ric[a][b] + g[a][b] * L + (FF - g[a][b] * F2 * 0.25) * 2.0
    Mx = []
    for b in R4:
        v = Z
        for a in R4:
            v = v + Fup[a][b].d(a)
            for c in R4:
                v = v + Gam[a][a][c] * Fup[c][b]
        Mx.append(v)
    return E, Mx


def unknown_jets(K):
    S = Jet.S
    nunk = 14 * S.n
    hp = [[None] * 4 for _ in R4]
    k = 0
    for i, j in PAIRS:
        arr = np.zeros((S.n, nunk), complex)
        arr[:, k * S.n:(k + 1) * S.n] = np.eye(S.n)
        hp[i][j] = hp[j][i] = Jet(arr)
        k += 1
    ap = []
    for mu in R4:
        arr = np.zeros((S.n, nunk), complex)
        arr[:, k * S.n:(k + 1) * S.n] = np.eye(S.n)
        ap.append(Jet(arr))
        k += 1
    return hp, ap, nunk


def split(vec):
    """numeric unknown vector -> (h jets, a jets) with extra = ()."""
    S = Jet.S
    hp = [[None] * 4 for _ in R4]
    k = 0
    for i, j in PAIRS:
        hp[i][j] = hp[j][i] = Jet(vec[k * S.n:(k + 1) * S.n].astype(complex))
        k += 1
    ap = [Jet(vec[(10 + mu) * S.n:(11 + mu) * S.n].astype(complex)) for mu in R4]
    return hp, ap


def spin_coeffs(bgd):
    g, gi, tet, A = fields(bgd, None, None)
    Gam = christoffel(g, gi)
    b = lambda D: D.b
    G = [[b(g[i][j]) for j in R4] for i in R4]
    GM = [[[b(Gam[a][c][e]) for e in R4] for c in R4] for a in R4]
    T = {k: [b(v) for v in tet[k]] for k in tet}
    low = {k: [sum((G[mu][nu] * T[k][nu] for nu in R4), Jet.zero()) for mu in R4] for k in T}
    N = {k: [[low[k][mu].d(nu) - sum((GM[lam][nu][mu] * low[k][lam] for lam in R4), Jet.zero())
              for mu in R4] for nu in R4] for k in T}

    def dd(vec, k, other):
        return sum((T[other][mu] * T[vec][nu] * N[k][nu][mu] for mu in R4 for nu in R4), Jet.zero())
    sc = {"kappa": dd("l", "l", "m"), "pi": -dd("l", "n", "mb"),
          "eps": (dd("l", "l", "n") - dd("l", "m", "mb")) * 0.5,
          "rho": dd("mb", "l", "m"), "lam": -dd("mb", "n", "mb"),
          "alpha": (dd("mb", "l", "n") - dd("mb", "m", "mb")) * 0.5,
          "sigma": dd("m", "l", "m"), "mu": -dd("m", "n", "mb"),
          "beta": (dd("m", "l", "n") - dd("m", "m", "mb")) * 0.5,
          "nu": -dd("n", "n", "mb"),
          "gamma": (dd("n", "l", "n") - dd("n", "m", "mb")) * 0.5,
          "tau": dd("n", "l", "m")}
    return sc, T


def make_ops(T):
    def op(k):
        return lambda f: sum((T[k][mu] * f.d(mu) for mu in R4), Jet.zero(f.a.shape[1:]))
    return op("l"), op("n"), op("m"), op("mb")




def basis_indices():
    S = Jet.S
    return [i for i, m in enumerate(S.mi) if sum(m) <= 2]


def op_vector(fn, sc, T, psi2, phi1, which_row, **kw):
    """30-vector of a residual-type operator: apply to unit jets of each field."""
    S = Jet.S
    idx = basis_indices()
    vec = []
    for field in (2, 1):
        for i in idx:
            u = np.zeros(S.n, complex); u[i] = 1.0
            z = Jet(np.zeros(S.n, complex))
            p2, p1 = (Jet(u), z) if field == 2 else (z, Jet(u))
            e1, e2, _, _ = fn(sc, T, psi2, phi1, p2, p1, **kw)
            vec.append(e1 if which_row == 1 else e2)
    return np.array(vec)


def solution_values(Nsp, bgd, psi2, phi1, nsol, rng):
    S = Jet.S
    idx = basis_indices()
    V = []
    for _ in range(nsol):
        z = Nsp @ rng.standard_normal(Nsp.shape[1])
        hq, aq = split(z)
        g1, gi1, tet1, A1 = fields(bgd, hq, aq)
        s1 = np_scalars(g1, gi1, tet1, A1)
        p2 = s1["psi4"].p
        p1 = phi1 * s1["psi3"].p * 2 - psi2 * s1["phi2"].p * 3
        V.append(np.concatenate([p2.a[idx], p1.a[idx]]))
    return np.array(V)




def vec_of(fn):
    """30-vector of an operator fn(p2, p1) -> Jet, via unit jets."""
    S = Jet.S
    idx = basis_indices()
    out = []
    for field in (2, 1):
        for i in idx:
            u = np.zeros(S.n, complex); u[i] = 1.0
            z = Jet(np.zeros(S.n, complex))
            p2, p1 = (Jet(u), z) if field == 2 else (z, Jet(u))
            out.append(fn(p2, p1).v)
    return np.array(out)




def true_space(M, a, L, Q, r0, th0, K=4, nsol=64, seed=3, verbose=False):
    """The space of true second-order equations on (phi_-2, phi_-1) at P.

    Returns (NS, bg): NS is 30 x dim with orthonormal columns (dim should be
    2), bg the background jets needed to build candidate operators (spin
    coefficients, tetrad T, Psi_2, Phi_1).
    """
    t0 = time.time()
    bgd = setup(M, a, L, Q, r0, th0, K)
    S = Jet.S
    hp, ap, nunk = unknown_jets(K)
    E, Mx = field_eqs(bgd, hp, ap)
    deg = np.array([sum(m) for m in S.mi])
    keep = deg <= K - 2
    Cr = np.vstack([E[k].p.a[keep] for k in E] + [v.p.a[keep] for v in Mx]).real
    U, sv, Vt = np.linalg.svd(Cr)
    rank = int(np.sum(sv > sv[0] * 1e-10))
    Nsp = Vt[rank:].T
    sc, T = spin_coeffs(bgd)
    g0, gi0, tet0, A0 = fields(bgd, None, None)
    s0 = np_scalars(g0, gi0, tet0, A0)
    psi2, phi1 = s0["psi2"].b, s0["phi1"].b
    gen = np.random.default_rng(seed)
    V = solution_values(Nsp, bgd, psi2, phi1, nsol, gen)
    Uv, sv2, Vh = np.linalg.svd(V)
    tol = sv2[0] * 1e-9
    ndim = int(np.sum(sv2 < tol)) + (V.shape[1] - len(sv2))
    NS = Vh[V.shape[1] - ndim:].conj().T
    if verbose:
        print(f"[a={a} Q={Q} L={L}] true-equation space at P: dim {ndim}; singular values tail "
              f"{', '.join(f'{x:.1e}' for x in sv2[-4:])}  ({time.time() - t0:.0f}s)", flush=True)
    return NS, dict(sc=sc, T=T, psi2=psi2, phi1=phi1, bgd=bgd)


def distance(NS, c):
    """Relative distance of a 30-vector operator from the true space."""
    return float(np.linalg.norm(c - NS @ (NS.conj().T @ c)) / np.linalg.norm(c))


# ---------------------------------------------- the derived KNdS system, as jets
T_, R_, TH_, PH_ = 0, 1, 2, 3


def knds_rows(M, a, Q, L, r0, th0):
    """Coordinate-form KNdS coupled operators at P (w -> i d_t, m -> -i d_phi),
    acting on the oracle's phi_-2 = Psi_4 and phi_-1 = 2 Phi_1 Psi_3 - 3 Psi_2 Phi_2
    via psi_-2 = rb*^4 phi_-2, psi_-1 = rb*^3 phi_-1 / (2 sqrt2 Phi_1).
    Returns rows(p2, p1) -> (row_-2 jet, row_-1 jet)."""
    J = lambda e: taylor_jet(e, r0, th0)
    Xi = 1 + L * a ** 2 / 3
    Dr = (r_ ** 2 + a ** 2) * (1 - L * r_ ** 2 / 3) - 2 * M * r_ + Q ** 2
    Dth = 1 + L * a ** 2 * sp.cos(th_) ** 2 / 3
    sq = sp.sqrt(Dth)
    rb = r_ + sp.I * a * sp.cos(th_)
    rbs = r_ - sp.I * a * sp.cos(th_)
    Q2 = Q ** 2
    f = {k: J(v) for k, v in dict(
        Dr=Dr, iDr=1 / Dr, dDr=sp.diff(Dr, r_), r2a2=Xi * (r_ ** 2 + a ** 2), aXi=Xi * a,
        rb=rb, rbs=rbs, Sig=rb * rbs, sq=sq,
        alp=1 / (3 * (rb ** 2 * M - rb * Q2) + Q2 * rbs), alm=1 / (3 * (rb ** 2 * M - rb * Q2) - Q2 * rbs),
        ias=sp.I * a * sp.sin(th_) * sq, cotg=sp.diff(sq * sp.sin(th_), th_) / sp.sin(th_),
        kphi=Xi / (sq * sp.sin(th_)), kt=Xi * a * sp.sin(th_) / sq).items()}
    Xf, Lf, Qf = float(Xi), float(L), float(Q2)
    iKr = lambda u: f["r2a2"] * u.d(T_) + f["aXi"] * u.d(PH_)
    Kth = lambda u: f["kphi"] * (u.d(PH_) * (-1j)) - f["kt"] * (u.d(T_) * 1j)
    D = lambda j: (lambda u: u.d(R_) + f["iDr"] * iKr(u) + f["dDr"] * f["iDr"] * u * j)
    Dd = lambda j: (lambda u: u.d(R_) - f["iDr"] * iKr(u) + f["dDr"] * f["iDr"] * u * j)
    Lo = lambda j: (lambda u: f["sq"] * u.d(TH_) + Kth(u) + f["cotg"] * u * j)
    Ld = lambda j: (lambda u: f["sq"] * u.d(TH_) - Kth(u) + f["cotg"] * u * j)
    Dl, alp, alm, ias = f["Dr"], f["alp"], f["alm"], f["ias"]
    rbs_, rb_ = f["rbs"], f["rb"]

    def rows(p2, p1, phi1):
        u2 = rbs_ * rbs_ * rbs_ * rbs_ * p2
        u1 = (rbs_ * rbs_ * rbs_) * (phi1 * (2 * np.sqrt(2))).inv() * p1 if Qf else \
            rbs_ * rbs_ * rbs_ * rbs_ * rbs_ * p1
        dt = lambda u: u.d(T_)
        F2 = Dl * Dd(-1)(D(0)(u2)) + Lo(-1)(Ld(2)(u2)) + rb_ * dt(u2) * (6 * Xf) - f["Sig"] * u2 * (2 * Lf)
        G2 = (Dl * Dd(-1)(alm * rbs_ * D(0)(u2)) - Dl * Dd(-1)(alm * u2) * 3
              - Lo(-1)(alp * rbs_ * Ld(2)(u2)) + Lo(-1)(alp * ias * u2) * 3)
        H2 = (-(Dl * Dd(-1)(alm * rbs_ * Lo(-1)(u1))) - Dl * Dd(-1)(alm * ias * u1) * 3
              - Lo(-1)(alp * rbs_ * Dl * Dd(-1)(u1)) - Lo(-1)(alp * Dl * u1) * 3)
        F1 = Dl * D(1)(Dd(-1)(u1)) + Ld(2)(Lo(-1)(u1)) + rb_ * dt(u1) * (6 * Xf) - f["Sig"] * u1 * (4 * Lf)
        G1 = (-D(0)(alp * rbs_ * Dl * Dd(-1)(u1)) - D(0)(alp * Dl * u1) * 3
              + Ld(2)(alm * rbs_ * Lo(-1)(u1)) + Ld(2)(alm * ias * u1) * 3)
        H1 = (-D(0)(alp * rbs_ * Ld(2)(u2)) + D(0)(alp * ias * u2) * 3
              - Ld(2)(alm * rbs_ * D(0)(u2)) + Ld(2)(alm * u2) * 3)
        return F2 + G2 * Qf + H2 * Qf, F1 + G1 * Qf + H1 * Qf
    return rows


def knds_identity_test(a, Q, L, r0, th0, M=1):
    """Distances of the two derived KNdS rows from the true-equation space at
    P = (r0, th0): ~1e-14 if the system is an exact local identity."""
    R = sp.Rational
    a, Q, L, r0, th0 = (R(v) if not isinstance(v, sp.Basic) else v for v in (a, Q, L, r0, th0))
    NS, bg = true_space(M, a, L, Q, r0, th0)
    rows = knds_rows(M, a, Q, L, r0, th0)
    phi1 = bg["phi1"]
    return (NS.shape[1],
            distance(NS, vec_of(lambda p2, p1: rows(p2, p1, phi1)[0])),
            distance(NS, vec_of(lambda p2, p1: rows(p2, p1, phi1)[1])))


def kds_teukolsky_psi0_distance(a, L, r0, th0, c2=0.0, s=2, K=4, nsol=40, seed=5):
    """Distance of the RETIRED kds_teukolsky / Teukolsky2DQNM s = +2 operator
    (coordinate form, w -> i d_t, m -> -i d_phi) from the true equation on
    Psi_0 at P. c2 adds -c2 a^2 w^2: 1 restores Teukolsky's lambda = A + a^2 w^2
    - 2 a m w, which the module dropped (exact at Lambda = 0 with c2 = 1)."""
    R = sp.Rational
    a, L, r0, th0 = (R(v) for v in (a, L, r0, th0))
    bgd = setup(1, a, L, 0, r0, th0, K)
    S = Jet.S
    hp, ap, _ = unknown_jets(K)
    E, Mx = field_eqs(bgd, hp, ap)
    deg = np.array([sum(m) for m in S.mi])
    keep = deg <= K - 2
    Cr = np.vstack([E[k].p.a[keep] for k in E] + [v.p.a[keep] for v in Mx]).real
    U, sv, Vt = np.linalg.svd(Cr)
    Nsp = Vt[int(np.sum(sv > sv[0] * 1e-10)):].T
    idx = [i for i, m in enumerate(S.mi) if sum(m) <= 2]
    gen = np.random.default_rng(seed)
    V = []
    for _ in range(nsol):
        hq, aq = split(Nsp @ gen.standard_normal(Nsp.shape[1]))
        g1, gi1, tet1, A1 = fields(bgd, hq, aq)
        V.append(np_scalars(g1, gi1, tet1, A1)["psi0"].p.a[idx])
    V = np.array(V)
    Uv, sv2, Vh = np.linalg.svd(V)
    ndim = int(np.sum(sv2 < sv2[0] * 1e-9)) + (V.shape[1] - len(sv2))
    NS = Vh[V.shape[1] - ndim:].conj().T
    al = L * a ** 2 / 3
    Xi = 1 + al
    Dr = (r_ ** 2 + a ** 2) * (1 - L * r_ ** 2 / 3) - 2 * r_
    Dth = 1 + al * sp.cos(th_) ** 2
    x = sp.cos(th_)
    qq = 1 + al * x ** 2
    om = 1 - x ** 2
    J = lambda e: taylor_jet(e, r0, th0)
    f = {k: J(v) for k, v in dict(
        Dr=Dr, dDr=sp.diff(Dr, r_), iDr=1 / Dr, r2a2=r_ ** 2 + a ** 2, r=r_, r2=r_ ** 2,
        isin=1 / sp.sin(th_), DthSin=Dth * sp.sin(th_),
        V00=(-s * (1 - al) - 2 * al * x ** 2 + (s * s) / qq - (1 + al) * s * s / om),
        Vm1=(2 * s * al * x) / qq - (1 + al) * 2 * s * x / om, Vm2=-(1 + al) ** 2 / (qq * om),
        Vx1=-2 * (1 + al) * s * x / qq, Vxm=-2 * (1 + al) / qq, Vx2=(1 + al) ** 2 * x ** 2 / qq).items()}
    Xf, alf, af, Lf = float(Xi), float(al), float(a), float(L)
    W = lambda u: u.d(0) * 1j
    Mm = lambda u: u.d(3) * (-1j)
    Kh = lambda u: (f["r2a2"] * W(u) - Mm(u) * af) * Xf

    def op(u):
        rad = (f["Dr"] * u.d(1).d(1) + f["dDr"] * u.d(1) * (s + 1)
               + f["iDr"] * (Kh(Kh(u)) - f["dDr"] * Kh(u) * (1j * s))
               + f["r"] * W(u) * (4j * s * Xf) + u * (s * (1 - alf))
               - f["r2"] * u * (2 * Lf * (s + 1) * (2 * s + 1) / 3))
        ang = (f["isin"] * (f["DthSin"] * u.d(2)).d(2)
               + f["V00"] * u + f["Vm1"] * Mm(u) + f["Vm2"] * Mm(Mm(u))
               + f["Vx1"] * W(u) * af + f["Vxm"] * Mm(W(u)) * af + f["Vx2"] * W(W(u)) * af * af
               + u * (s * (1 - alf)) + Mm(W(u)) * (4 * af) - W(W(u)) * (c2 * af * af))
        return rad + ang
    c = []
    for i in idx:
        e = np.zeros(S.n, complex); e[i] = 1.0
        c.append(op(Jet(e)).v)
    return distance(NS, np.array(c))
