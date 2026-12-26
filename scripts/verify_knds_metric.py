"""Verify, before building on it: the Kerr-Newman-de Sitter background, its
Maxwell potential's normalisation, its surface gravity, and the separated
charged-scalar equation.

Every one of these is a place where a factor of Xi = 1 + Lambda a^2/3 can go
missing, and Xi = 1 whenever Lambda a^2 = 0 -- so the a -> 0 and Lambda -> 0
limits cannot catch it (feedback_a_limit_that_kills_a_variable_cannot_anchor_it).
So nothing here is checked in a limit. Each claim is checked at generic
(a, Lambda, Q), numerically to ~30 digits, against the field equations
themselves.

Carter's form, the one kds_qnm.py and kds_teukolsky.py separate:

    g = - Delta_r/(Xi^2 rho^2) (dt - a sin^2 dphi)^2 + rho^2/Delta_r dr^2
        + rho^2/Delta_th dth^2 + Delta_th sin^2/(Xi^2 rho^2) (a dt - (r^2+a^2) dphi)^2
    Delta_r = (r^2+a^2)(1 - Lambda r^2/3) - 2Mr + Q^2
    A = - k Q r / rho^2 (dt - a sin^2 dphi)

Units G = c = 1 with G_ab + Lambda g_ab = 2 (F_ac F_b^c - g_ab F^2/4), the
normalisation in which Reissner-Nordstrom is f = 1 - 2M/r + Q^2/r^2 with
A = -Q/r dt. The question (a) answers is what k must be.

    (a) Einstein-Maxwell-Lambda residual for k = 1/Xi and k = 1, with two
        controls: a = 0 (where the two coincide, so the harness itself is
        tested) and the Newman-Janis Delta_r (which must FAIL)
    (b) Maxwell: div F = 0
    (c) surface gravity from the Killing vector chi = d_t + Omega_H d_phi,
        against |Delta_r'|/(2(r^2+a^2)) and |Delta_r'|/(2 Xi (r^2+a^2))
    (d) the charged Klein-Gordon operator separates, with
        radial   (Delta_r R')' + [K^2/Delta_r - lambda] R = 0,
                 K = Xi[(r^2+a^2) w - a m] - q Q r
        angular  (1/s)(Delta_th s S')' + [lambda - Xi^2 (a w s^2 - m)^2 / (Delta_th s^2)] S = 0

Run it with:
    python scripts/verify_knds_metric.py
"""
from __future__ import annotations

import mpmath as mp
import sympy as sp

mp.mp.dps = 40

t, r, th, ph = sp.symbols("t r theta phi", real=True)
X = [t, r, th, ph]


def build(M, a, L, Q, k, newman_janis=False):
    Xi = 1 + L * a ** 2 / 3
    rho2 = r ** 2 + a ** 2 * sp.cos(th) ** 2
    s2 = sp.sin(th) ** 2
    if newman_janis:
        Dr = r ** 2 + a ** 2 - 2 * M * r - L * r ** 4 / 3 + Q ** 2
    else:
        Dr = (r ** 2 + a ** 2) * (1 - L * r ** 2 / 3) - 2 * M * r + Q ** 2
    Dth = 1 + L * a ** 2 * sp.cos(th) ** 2 / 3
    e0 = [1, 0, 0, -a * s2]
    e3 = [a, 0, 0, -(r ** 2 + a ** 2)]
    g = sp.zeros(4, 4)
    for i in range(4):
        for j in range(4):
            g[i, j] = (-Dr / (Xi ** 2 * rho2) * e0[i] * e0[j]
                       + Dth * s2 / (Xi ** 2 * rho2) * e3[i] * e3[j])
    g[1, 1] = rho2 / Dr
    g[2, 2] = rho2 / Dth
    A = [-k * Q * r / rho2 * e for e in e0]
    return dict(g=g, A=A, Dr=Dr, Dth=Dth, Xi=Xi, rho2=rho2)


def numeric_jets(bg, r0, th0):
    """g, dg[l], ddg[l][m], A, dA[l], ddA[l][m] as mpmath objects at a point.
    Only r (index 1) and theta (index 2) derivatives are nonzero."""
    pt = {r: r0, th: th0}
    ev = lambda e: mp.mpf(sp.N(e.subs(pt), 45)) if e != 0 else mp.mpf(0)
    g, A = bg["g"], bg["A"]
    G = mp.matrix(4, 4)
    dG = [mp.matrix(4, 4) for _ in range(4)]
    ddG = [[mp.matrix(4, 4) for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(i, 4):
            e = g[i, j]
            G[i, j] = G[j, i] = ev(e)
            for l in (1, 2):
                de = sp.diff(e, X[l])
                dG[l][i, j] = dG[l][j, i] = ev(de)
                for m in (1, 2):
                    v = ev(sp.diff(de, X[m]))
                    ddG[l][m][i, j] = ddG[l][m][j, i] = v
    Av = [ev(sp.sympify(e)) for e in A]
    dA = [[mp.mpf(0)] * 4 for _ in range(4)]
    ddA = [[[mp.mpf(0)] * 4 for _ in range(4)] for _ in range(4)]
    for nu in range(4):
        e = sp.sympify(A[nu])
        for l in (1, 2):
            de = sp.diff(e, X[l])
            dA[l][nu] = ev(de)
            for m in (1, 2):
                ddA[l][m][nu] = ev(sp.diff(de, X[m]))
    return G, dG, ddG, Av, dA, ddA


def field_equations(bg, L, r0, th0):
    """Max |G + Lambda g - T| / max |G|, and max |div F| / max |F^2 terms|."""
    g, dg, ddg, A, dA, ddA = numeric_jets(bg, r0, th0)
    gi = g ** -1
    dgi = [-(gi * dg[l] * gi) for l in range(4)]
    rng = range(4)

    Gam = [[[sum(gi[a_, d] * (dg[b][d, c] + dg[c][d, b] - dg[d][b, c])
                 for d in rng) / 2 for c in rng] for b in rng] for a_ in rng]
    dGam = [[[[sum(dgi[l][a_, d] * (dg[b][d, c] + dg[c][d, b] - dg[d][b, c])
                   + gi[a_, d] * (ddg[l][b][d, c] + ddg[l][c][d, b]
                                  - ddg[l][d][b, c]) for d in rng) / 2
               for c in rng] for b in rng] for a_ in rng] for l in rng]
    Ric = mp.matrix(4, 4)
    for b in rng:
        for c in rng:
            Ric[b, c] = sum(dGam[a_][a_][b][c] - dGam[c][a_][b][a_]
                            + sum(Gam[a_][a_][d] * Gam[d][b][c]
                                  - Gam[a_][c][d] * Gam[d][b][a_] for d in rng)
                            for a_ in rng)
    Rs = sum(gi[b, c] * Ric[b, c] for b in rng for c in rng)
    Ein = Ric - g * (Rs / 2)

    F = mp.matrix(4, 4)
    for mu in rng:
        for nu in rng:
            F[mu, nu] = dA[mu][nu] - dA[nu][mu]
    Fup = gi * F * gi
    F2 = sum(F[i, j] * Fup[i, j] for i in rng for j in rng)
    T = mp.matrix(4, 4)
    for mu in rng:
        for nu in rng:
            T[mu, nu] = 2 * (sum(F[mu, al] * F[nu, be] * gi[al, be]
                                 for al in rng for be in rng)
                             - g[mu, nu] * F2 / 4)
    E = Ein + g * L - T
    scale = max(abs(Ein[i, j]) for i in rng for j in rng)
    einstein = max(abs(E[i, j]) for i in rng for j in rng) / scale

    # Maxwell: d_mu( sqrt(-g) F^{mu nu} ) = 0
    detg = mp.det(g)
    sq = mp.sqrt(-detg)
    dsq = [sq * sum(gi[i, j] * dg[l][j, i] for i in rng for j in rng) / 2
           for l in rng]
    div = []
    for nu in rng:
        acc = mp.mpf(0)
        for l in (1, 2):
            dF = mp.matrix(4, 4)
            for mu_ in rng:
                for nu_ in rng:
                    dF[mu_, nu_] = ddA[l][mu_][nu_] - ddA[l][nu_][mu_]
            dFup = dgi[l] * F * gi + gi * dF * gi + gi * F * dgi[l]
            acc += dsq[l] * Fup[l, nu] + sq * dFup[l, nu]
        div.append(abs(acc))
    fscale = max(abs(sq * Fup[i, j]) for i in rng for j in rng) or mp.mpf(1)
    maxwell = max(div) / fscale
    return einstein, maxwell


def horizons(M, a, L, Q):
    Dr = lambda x: (x * x + a * a) * (1 - L * x * x / 3) - 2 * M * x + Q * Q
    import numpy as np
    co = [-L / 3, 0, 1 - L * a * a / 3, -2 * M, a * a + Q * Q]
    rts = sorted(z.real for z in np.roots(co) if abs(z.imag) < 1e-9 and z.real > 0)
    return [mp.findroot(Dr, mp.mpf(z)) for z in rts]


def surface_gravity(bg, a, rh, eps):
    """kappa^2 = -1/2 (nabla_mu chi_nu)(nabla^mu chi^nu), chi = d_t + Om d_phi.
    For a Killing vector nabla_mu chi_nu = (d_mu chi_nu - d_nu chi_mu)/2."""
    Om = a / (rh ** 2 + a ** 2)
    g, dg, _, _, _, _ = numeric_jets(bg, rh + eps, mp.mpf("0.9"))
    gi = g ** -1
    chi = mp.matrix([1, 0, 0, Om])
    dchi = [dg[l] * chi for l in range(4)]          # d_l chi_nu
    N = mp.matrix(4, 4)
    for mu in range(4):
        for nu in range(4):
            N[mu, nu] = (dchi[mu][nu] - dchi[nu][mu]) / 2
    Nup = gi * N * gi
    k2 = -sum(N[i, j] * Nup[i, j] for i in range(4) for j in range(4)) / 2
    return mp.sqrt(k2)


def separation(M, a, L, Q, q, w, m, k, pts):
    """Residual of rho^2 (box_q Phi)/Phi minus the claimed radial + angular
    operators, at several points, for test functions R and S."""
    bg = build(M, a, L, Q, k)
    Xi, rho2, Dr, Dth = bg["Xi"], bg["rho2"], bg["Dr"], bg["Dth"]
    s2 = sp.sin(th) ** 2
    # closed-form inverse, itself checked against the matrix inverse below
    V0 = [r ** 2 + a ** 2, 0, 0, a]
    V3 = [a * s2, 0, 0, 1]
    gi = sp.zeros(4, 4)
    for i in range(4):
        for j in range(4):
            gi[i, j] = (-Xi ** 2 * V0[i] * V0[j] / Dr
                        + Xi ** 2 * V3[i] * V3[j] / (Dth * s2)) / rho2
    gi[1, 1] = Dr / rho2
    gi[2, 2] = Dth / rho2
    sqrtg = rho2 * sp.sin(th) / Xi ** 2

    R = sp.exp(sp.Rational(3, 10) * r + sp.Rational(1, 10) * r ** 2)
    S = 2 + sp.cos(th) + sp.Rational(3, 10) * sp.cos(2 * th)
    Phi = sp.exp(-sp.I * w * t + sp.I * m * ph) * R * S
    A = bg["A"]
    Dphi = [sp.diff(Phi, X[nu]) - sp.I * q * A[nu] * Phi for nu in range(4)]
    J = [sqrtg * sum(gi[mu, nu] * Dphi[nu] for nu in range(4)) for mu in range(4)]
    box = sum(sp.diff(J[mu], X[mu]) - sp.I * q * A[mu] * J[mu]
              for mu in range(4)) / sqrtg
    # e^{-iwt + im phi} cancels exactly; set t = phi = 0 so it cancels numerically
    lhs = (rho2 * box / Phi).subs({t: 0, ph: 0})

    K = Xi * ((r ** 2 + a ** 2) * w - a * m) - q * Q * r
    radial = sp.diff(Dr * sp.diff(R, r), r) / R + K ** 2 / Dr
    angular = (sp.diff(Dth * sp.sin(th) * sp.diff(S, th), th) / (sp.sin(th) * S)
               - Xi ** 2 * (a * w * s2 - m) ** 2 / (Dth * s2))
    res = sp.lambdify((r, th), lhs - radial - angular, "mpmath")
    scl = sp.lambdify((r, th), radial, "mpmath")
    inv_ok = sp.lambdify((r, th), (bg["g"] * gi - sp.eye(4)).norm(), "mpmath")
    worst, worst_inv = mp.mpf(0), mp.mpf(0)
    for (r0, t0) in pts:
        v = abs(res(mp.mpf(r0), mp.mpf(t0))) / abs(scl(mp.mpf(r0), mp.mpf(t0)))
        worst = max(worst, v)
        worst_inv = max(worst_inv, abs(inv_ok(mp.mpf(r0), mp.mpf(t0))))
    return worst, worst_inv


def main():
    M, a, L, Q = 1, sp.Rational(7, 10), sp.Rational(1, 20), sp.Rational(3, 10)
    Xi = 1 + L * a ** 2 / 3
    pts = [(mp.mpf("2.7"), mp.mpf("0.6")), (mp.mpf("4.1"), mp.mpf("1.3")),
           (mp.mpf("0.9"), mp.mpf("2.2"))]

    print("(a)+(b) Einstein-Maxwell-Lambda residual, relative to |G|")
    rows = [("k = 1/Xi", build(M, a, L, Q, 1 / Xi), L),
            ("k = 1   ", build(M, a, L, Q, 1), L),
            ("control: a = 0, k = 1 (harness)", build(M, 0, L, Q, 1), L),
            ("control: Newman-Janis Delta_r, k = 1/Xi",
             build(M, a, L, Q, 1 / Xi, newman_janis=True), L)]
    for name, bg, lam in rows:
        e_w, m_w = mp.mpf(0), mp.mpf(0)
        for (r0, t0) in pts:
            e, mx = field_equations(bg, lam, r0, t0)
            e_w, m_w = max(e_w, e), max(m_w, mx)
        print(f"  {name:42s} Einstein {mp.nstr(e_w, 3):>10s}   "
              f"Maxwell {mp.nstr(m_w, 3):>10s}")

    print("\n(c) surface gravity from the Killing vector")
    bg = build(M, a, L, Q, 1 / Xi)
    Mf, af, Lf, Qf = (mp.mpf(1), mp.mpf("0.7"), mp.mpf("0.05"), mp.mpf("0.3"))
    Xif = 1 + Lf * af ** 2 / 3
    dD = lambda x: (2 * x * (1 - Lf * x * x / 3) - (x * x + af * af) * 2 * Lf * x / 3
                    - 2 * Mf)
    for name, rh in zip(("inner", "event", "cosmo"), horizons(1.0, 0.7, 0.05, 0.3)):
        ks = [surface_gravity(bg, af, rh, mp.mpf(10) ** -p) for p in (8, 12, 16)]
        no_xi = abs(dD(rh)) / (2 * (rh ** 2 + af ** 2))
        with_xi = no_xi / Xif
        print(f"  {name:5s} r = {mp.nstr(rh, 10)}  Killing {mp.nstr(ks[-1], 12)}"
              f"  (eps-drift {mp.nstr(abs(ks[-1] - ks[-2]), 2)})"
              f"   no-Xi {mp.nstr(no_xi, 12)}   with-Xi {mp.nstr(with_xi, 12)}")
    print(f"  Xi = {mp.nstr(Xif, 12)}")

    print("\n(d) separation of the charged Klein-Gordon operator")
    for (q, w, m) in ((sp.Rational(2, 5), sp.Rational(3, 7) - sp.I / 9, 2),
                      (sp.Rational(-1, 3), sp.Rational(1, 4) - sp.I / 5, -1)):
        worst, inv = separation(M, a, L, Q, q, w, m, 1 / Xi,
                                [(2.3, 0.7), (3.9, 1.9), (1.2, 2.6)])
        print(f"  q={q}, w={w}, m={m}: residual {mp.nstr(worst, 3)}   "
              f"closed-form inverse metric {mp.nstr(inv, 3)}")
    worst, _ = separation(M, a, L, Q, sp.Rational(2, 5), sp.Rational(3, 7) - sp.I / 9,
                          2, 1, [(2.3, 0.7), (3.9, 1.9)])
    print(f"  control, k = 1 with the k = 1/Xi radial K: residual {mp.nstr(worst, 3)}"
          "   (must NOT vanish)")


if __name__ == "__main__":
    main()
