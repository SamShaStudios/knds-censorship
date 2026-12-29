"""Coupled gravito-electromagnetic ripples on Kerr-Newman-de Sitter, evolved in TIME.

The other two methods (:mod:`knds_qnm2d`, :mod:`knds_separated`) assume a frequency, impose what a
mode must do at each horizon, and look for solutions. Here nothing is assumed about frequencies: smooth
initial data are stepped forward and the late signal is whatever is left. The equations are the
unseparated first-order system in (r, theta) of arXiv:2611.09606 (their eq. for y_+-, after
arXiv:2609.33661 and 2610.20500), sector varsigma = +1, coded from the paper; no separation matrix,
no separation constant.

With u = y_+ + y_-, v = y_+ - y_-, s = sqrt(Delta_theta), D = Delta_r:

    sqrt(D) du/dr =  c u + (i s d_theta + A + B) v
    sqrt(D) dv/dr = -c v + (i s d_theta + A - B) u

u_1, v_1, u_2, v_2 are (rescaled) Psi_0, Psi_1, kappa, sigma, of spin weight 2, 1, 1, 2. It is a
symmetric hyperbolic system, unlike the second-order pair in knds_qnm2d, whose principal part is only
weakly hyperbolic.

Slicing. tau = t + h(r), dh/dr = sigma(r) (1 + alpha)(r^2 + a^2)/D with sigma = 1 at r+ and -1 at rc:
the slices cross both horizons, all signals leave through them, and there is NO boundary condition to
choose. The powers of D taken out are those that make the fields smooth across the horizons, which is
what smooth initial data means there. `spacelike` measures that the slices are spacelike.
"""
from __future__ import annotations

import numpy as np

from .qnm import barycentric_diff_matrix, chebyshev_gauss_nodes

__all__ = ["KNdSEvolution", "last_ripples"]

SPIN = (2, 1, 1, 2)         # of u1, v1, u2, v2


def _interp(x, y):
    """Matrix taking polynomial values at Chebyshev-Gauss nodes x to values at y."""
    T = np.polynomial.chebyshev.chebvander
    return T(y, len(x) - 1) @ np.linalg.inv(T(x, len(x) - 1))


class KNdSEvolution:
    """d(tau) Y = L Y; Y has shape (n_r, n): at each radius u1, v1, u2, v2 on their own x = cos theta nodes. M = 1.

    A field of spin weight k starts at l = max(|m|, k). To hold the same highest l, the weight-1
    fields need one node more than the weight-2 fields when |m| < 2. On a common grid the leftover
    pattern has no partner and shows up as slow (m = 0) or growing (m = 1) modes that move with the grid.

    One slow artefact is left at the angular cutoff, at a frequency that grows with n_x (Re w = -1.88,
    -2.38, -2.89, -3.39 for n_x = 6, 8, 10, 12 at a = 0.2, Q/Q_ext = 0.995, m = 2) while the modes stay put
    to 3e-6. `damp` adds that decay rate to the two highest Chebyshev degrees in x of each field, which
    hold the artefact and next to nothing of a resolved mode.
    """

    def __init__(self, a, Q, L, m, n_r=60, n_x=12, damp=0.5):
        self.a, self.Q, self.L, self.m = a, Q, L, m
        al = L * a * a / 3
        X = 1 + al
        hz = np.roots([-L / 3, 0, 1 - al, -2.0, a * a + Q * Q])
        self.rm, self.rp, self.rc = rm, rp, rc = np.sort(hz[abs(hz.imag) < 1e-9].real)[-3:]
        rn = -(rm + rp + rc)
        # radius: z in (0, 1), even in 1/r, neither horizon on the grid
        xi = chebyshev_gauss_nodes(n_r)
        z = (1 + xi) / 2
        ip, ic = 1 / rp, 1 / rc
        r = 1 / (ip - (ip - ic) * z)
        self.r, self.z = r, z
        self.Dr = (1 / ((ip - ic) * r * r))[:, None] * 2 * barycentric_diff_matrix(xi)
        nodes = {k: chebyshev_gauss_nodes(n_x + max(abs(m), 2) - max(abs(m), k)) for k in (1, 2)}
        self.xs = [nodes[k] for k in SPIN]
        off = np.cumsum([0] + [len(x) for x in self.xs])
        self.sl = [slice(off[i], off[i + 1]) for i in range(4)]
        self.n = n = off[-1]
        # r - r+ and rc - r from z, without cancellation
        p, q = (ip - ic) * z * r * rp, (ip - ic) * (1 - z) * r * rc
        g = L / 3 * (r - rm) * (r - rn)
        D = p * q * g
        dD = L / 3 * (q * (r - rm) * (r - rn) - p * (r - rm) * (r - rn) + p * q * (2 * r - rm - rn))
        r, p, q, g, D, dD, one_m, one_p = (k[:, None] for k in (r, p, q, g, D, dD, 2 * z, 2 * (1 - z)))
        Pk = X * (r * r + a * a) / D
        kN, kV = 1 / (q * np.sqrt(g)), 1 / (p * np.sqrt(g))
        # weight ratios as exact exponents: field = sin^1/2 (1-x)^(|m+k|/2) (1+x)^(|m-k|/2) * polynomial
        wt = lambda k, x: (1 - x) ** (abs(m + k) / 2) * (1 + x) ** (abs(m - k) / 2)
        M = np.zeros((n_r, n, n), complex)          # M Y_tau = E Y_r - K Y
        K = np.zeros((n_r, n, n), complex)
        dia = np.arange(n)
        self.spacelike = np.inf
        for t in range(4):                          # the equation for d(field t)/dr, on field t's nodes
            x, kt = self.xs[t], SPIN[t]
            sn, s = np.sqrt(1 - x * x), np.sqrt(1 + al * x * x)
            rb = r + 1j * a * x
            rs = rb.conjugate()
            up, eps = t % 2 == 0, (1 if t < 2 else -1)
            # c without its K part, minus d log(prefactor); prefactors (r-r+)^-3/4 (rc-r)^5/4 for u,
            # (r-r+)^-1/4 (rc-r)^3/4 for v
            c0 = 3 / rs - 0.75 * dD / D
            if up:
                R, k_, lap = c0 + 0.75 / p + 1.25 / q + 1j * one_m * X * a * m / D, kN, one_m * Pk
            else:
                R, k_, lap = -c0 + 0.25 / p + 0.75 / q - 1j * one_p * X * a * m / D, kV, -one_p * Pk
            G = X * a * sn / s
            self.spacelike = min(self.spacelike, float(np.min(1 - G * G / D / (one_m * one_p * Pk * Pk))))
            i = dia[self.sl[t]]
            K[:, i, i] += R
            M[:, i, i] += lap
            sg = 1 if up else -1                    # A + B for u, A - B for v
            # same component, other field: k (i s d_theta + sg i eps b); b at omega = 0, its omega part + G omega
            o = t + 1 if up else t - 1
            y, ko = self.xs[o], SPIN[o]
            I = _interp(y, x)
            ratio = wt(ko, x) / wt(kt, x)
            dlog = -sn * (-0.5 * x / (1 - x * x) - abs(m + ko) / 2 / (1 - x) + abs(m - ko) / 2 / (1 + x))
            b = -X * m / (s * sn) - 1.5 * x * (1 + al * (2 * x * x - 1)) / (s * sn) + 3j * a * s * sn / rs
            K[:, self.sl[t], self.sl[o]] += ((1j * k_ * ratio * (s * dlog + sg * eps * b))[:, :, None] * I
                                             + (-1j * k_ * ratio * s * sn)[:, :, None] * (I @ barycentric_diff_matrix(y)))
            M[:, self.sl[t], self.sl[o]] += (-sg * k_ * G * eps * ratio)[:, :, None] * I
            # other component
            o = 3 - t
            y, ko = self.xs[o], SPIN[o]
            A, B = ((-1j * Q * rs / rb ** 2, 3j * (rb - Q * Q) / (Q * rb)) if t < 2 else
                    (1j * Q * rb / rs ** 2, 3j * Q * rb / rs ** 2))
            K[:, self.sl[t], self.sl[o]] += (k_ * (A + sg * B) * wt(ko, x) / wt(kt, x))[:, :, None] * _interp(y, x)
        self.Mi = np.linalg.inv(M)
        self.MK = self.Mi @ K
        for sl, x in zip(self.sl, self.xs):
            T = np.polynomial.chebyshev.chebvander(x, len(x) - 1)
            top = np.zeros(len(x))
            top[-2:] = damp
            self.MK[:, sl, sl] += T @ np.diag(top) @ np.linalg.inv(T)
        self.kappa_m, self.kappa_p, self.kappa_c = (
            abs(2 * h * (1 - L * h * h / 3) - (h * h + a * a) * 2 * L * h / 3 - 2) / (2 * X * (h * h + a * a)) for h in (rm, rp, rc))

    def rhs(self, Y):
        return np.einsum("rij,rj->ri", self.Mi, self.Dr @ Y) - np.einsum("rij,rj->ri", self.MK, Y)

    def matrix(self):
        """L as a dense matrix (small grids, tests)."""
        nr, n = len(self.r), self.n
        A = np.einsum("rij,rs->risj", self.Mi, self.Dr).reshape(nr * n, nr * n)
        for k in range(nr):
            A[k * n:(k + 1) * n, k * n:(k + 1) * n] -= self.MK[k]
        return A

    def rate(self, n=60, seed=0):
        """Rough largest |eigenvalue| of L, by power iteration; sets the step."""
        g = np.random.default_rng(seed)
        Y = g.normal(size=(len(self.r), self.n)) + 0j
        v = []
        for _ in range(n):
            Y = Y / np.linalg.norm(Y)
            Y = self.rhs(Y)
            v.append(np.linalg.norm(Y))
        return max(v[n // 2:])

    def bump(self, z0=0.3, width=0.15, seed=0):
        """Smooth data: a Gaussian in z times random low polynomials in x, all four fields."""
        g = np.random.default_rng(seed)
        c = g.normal(size=(4, 4)) + 1j * g.normal(size=(4, 4))
        rad = np.exp(-((self.z - z0) / width) ** 2)
        return rad[:, None] * np.concatenate([np.polynomial.chebyshev.chebval(self.xs[k], c[k]) for k in range(4)])[None, :]

    def evolve(self, Y, T, dt_out, probes=None, dt=None, report=None):
        """RK4. Returns times and the fields at `probes` = [(i_r, i), ...], shape (n_t, n_probes)."""
        if probes is None:
            nr = len(self.r)
            probes = [(int(q * nr), s.start + k) for q in (0.1, 0.3, 0.5, 0.7, 0.9) for s in self.sl for k in (1, 3, 5)]
        dt = 2.0 / self.rate() if dt is None else dt
        k = int(np.ceil(dt_out / dt))
        h = dt_out / k
        ii, jj = np.array(probes).T
        ts, out = [0.0], [Y[ii, jj]]
        for n in range(1, int(round(T / dt_out)) + 1):
            for _ in range(k):
                k1 = self.rhs(Y)
                k2 = self.rhs(Y + h / 2 * k1)
                k3 = self.rhs(Y + h / 2 * k2)
                k4 = self.rhs(Y + h * k3)
                Y = Y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            ts.append(n * dt_out)
            out.append(Y[ii, jj])
            if not np.isfinite(out[-1]).all():
                break
            if report and n % report == 0:
                print(f"tau={ts[-1]:.1f} max={np.max(abs(out[-1])):.3e}", flush=True)
        self.final = Y
        return np.array(ts), np.array(out)


def last_ripples(s, dt, tol=1e-7, kmax=32, share=1e-2):
    """Frequencies left in the signals s (n_t, n_channels), slowest first, and the misfit. None is supplied.

    The channels at one time are a vector; k ripples span k directions, and one step multiplies them by
    a k x k matrix whose eigenvalues are exp(-i w dt). k is the smallest that reproduces every step, all
    weighted alike, to `tol`. Give it more channels than kmax. Among two dozen nearly equal decays the fit
    also returns exponentials that are not there, some of them slow, holding 1e-7 to 1e-3 of the signal;
    whatever holds less than `share` of it at the end is dropped. A real slower ripple cannot stay that
    small: it outlives the rest, so a longer run brings it out.
    """
    c = 1 / np.linalg.norm(s[:-1], axis=1)[:, None]
    x, y = s[:-1] * c, s[1:] * c
    _, _, Vh = np.linalg.svd(np.concatenate([x, y]), full_matrices=False)
    for k in range(1, kmax + 1):
        B = Vh[:k].conj().T
        A = np.linalg.lstsq(x @ B, y @ B, rcond=None)[0]
        miss = float(np.linalg.norm(y - x @ B @ A @ Vh[:k]) / np.linalg.norm(y))
        if miss < tol:
            break
    w = 1j * np.log(np.linalg.eigvals(A)) / dt
    t = np.arange(len(s)) * dt
    w = np.where(np.isfinite(w), w, -1e3j)
    E = np.exp(-1j * np.outer(t, w) - t[-1] * np.maximum(w.imag, 0))    # at most 1: a fast false decay overflowed
    g = 1 / np.linalg.norm(s, axis=1)[:, None]
    X = E * g
    n = np.linalg.norm(X, axis=0)
    held = np.linalg.norm(np.linalg.lstsq(X / n, s * g, rcond=None)[0], axis=1) / n * abs(E[-1]) * g[-1]
    w = w[held > share]
    return w[np.argsort(-w.imag)], miss
