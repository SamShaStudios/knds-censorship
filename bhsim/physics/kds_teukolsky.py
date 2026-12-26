"""Gravitational quasinormal modes of Kerr-de Sitter: rotating, with Lambda.

WARNING (2026-09-11): THIS OPERATOR IS WRONG. The local-solution oracle
(:mod:`bhsim.physics.np_oracle`) tests it on Psi_0 from exact solutions of the
linearised field equations: off by 2.8e-3 at Lambda = 0, exact once a^2 w^2 is
added to the separation constant (Teukolsky's lambda = A + a^2 w^2 - 2 a m w),
and off by further Lambda-dependent terms at Lambda > 0. The "Lambda -> 0 vs
Leaver 1.1e-4 .. 6e-3" below was that error, growing with spin, not
extrapolation. Use :mod:`bhsim.physics.knds_qnm2d` (``grav_only=True`` at
Q = 0), whose operator the oracle proves exact; results computed here are being
recomputed with it.

:mod:`bhsim.physics.kds_qnm` does the massless SCALAR on this background. The
case the strong-cosmic-censorship literature actually argues about is the
GRAVITATIONAL one, and that needs the full Teukolsky system at spin weight
``s = 2`` -- a radial equation with an extra ``Lambda``-and-``s`` term, and an
angular equation that is spheroidal AND carries ``Delta_theta``.

Both equations are Suzuki-Takasugi-Umetsu (gr-qc/9905040 eq. 2.8, and
gr-qc/9805064 eq. 3.1), transcribed and then verified rather than trusted.
What follows is what verification changed.

Spin weight +2, never -2
------------------------
The two carry the same frequencies. They are NOT interchangeable numerically.
Near a horizon ``Delta_r ~ D(r - r_h)`` the indicial equation is
``rho^2 + s rho + sigma^2 - i s sigma = 0`` with ``sigma = K_h/D``, whose
discriminant ``(s + 2 i sigma)^2`` is a perfect square, so the exponents are
exactly ``+i sigma`` and ``-s - i sigma``.  At ``s = -2`` factoring the physical
branch leaves the unwanted solution diverging like ``x^-2`` and NOTHING
converges -- measured, at every boundary branch and every coefficient.  At
``s = +2`` the same physics is well conditioned.

The a = 0 limit cannot validate the m-dependence
------------------------------------------------
The radial half matched Regge-Wheeler on Schwarzschild-de Sitter to ``2.3e-06``
over six ``(Lambda, l)`` before rotation was switched on.  That anchor is blind
to half the equation: EVERY ``m``-dependent term carries a factor ``a m``, so
``a = 0`` tests none of them.  When rotation went on, ``m = 0`` converged and
``m != 0`` converged to the WRONG limit, and no sign flip fixed it -- all four
combinations of ``m`` sign in the two halves failed.

The cause was the separation constant's convention.  The angular equation's own
eigenvalue is not what the radial equation wants:

    lambda_radial = lambda_angular - s(1 - alpha) - 4 a w m
                  = A_spinweighted + s - 2 a w m

the standard Teukolsky combination.  Both shifts are folded into
:func:`separation_lambda`, so callers never see the raw eigenvalue.  Without
them the Kerr limit is wrong by ``3.2e-02`` to ``1.1e-01``; with them,
``1.1e-04`` at ``a = 0.2``.

Two things that cannot be coded from the paper as printed
---------------------------------------------------------
1. The angular equation carries ``+((1+alpha)^2/alpha) xi^2`` outside a bracket
   and the same quantity negated inside it.  Both diverge as ``alpha -> 0``.
   Combined analytically they are finite::

       ((1+a)^2 xi^2/a) [1 - 1/(1 + a x^2)] = (1+a)^2 xi^2 x^2/(1 + a x^2)

   Coded literally, the entire near-Kerr regime is catastrophic cancellation
   between two large numbers.

2. The angular equation is singular at ``x = +-1``.  The exponents are derived,
   not assumed: the singular part is ``-(1+alpha)(m+-s)^2/(1-x^2)`` against
   ``p ~ 2(1+alpha)(1-x)``, so the ``(1+alpha)`` cancels and ``k = |m+-s|/2``
   for every ``alpha`` -- one prefactor regularises the whole family.

Validation
----------
    a = 0, s = 2      vs Regge-Wheeler on SdS          2.3e-06  (six Lambda, l)
    alpha = 0         vs the spin-weighted routine     exact convention relation
    xi = 0            lambda = l(l+1) - s^2            1.4e-11
    s = 0             vs the validated scalar solver   1e-12
    Lambda -> 0       vs Leaver's Kerr gravitational   1.1e-04 (a=0.2) ..
                                                       6.0e-03 (a=0.6)
"""
from __future__ import annotations

import numpy as np

from .kerr_de_sitter import KerrDeSitter
from .qnm import barycentric_diff_matrix, chebyshev_gauss_nodes
from .kds_qnm import (FIXED_POINT_TOL, factored_delta, fixed_point_settled,
                      radial_grid)

__all__ = ["separation_lambda", "KdSTeukolskyQNM", "MAX_DAMPING", "MAX_REAL"]

#: Acceptance window for a raw eigenvalue, in units of 1/M.  A limit on what
#: this module answers, not tuning -- see :mod:`bhsim.physics.kds_qnm`, which
#: documents the same window and the same reason.
MAX_DAMPING = 4.0
MAX_REAL = 6.0


# --------------------------------------------------------------- angular half
def _angular_spectrum(xi, m: int, s: int, alpha: float, n: int):
    """Every eigenvalue of the KdS spin-weighted spheroidal equation.

    Returns the equation's OWN eigenvalue.  :func:`separation_lambda` converts
    it to the constant the radial equation uses; the difference is not a
    normalisation, it changes the answer at every ``m != 0``.
    """
    xi = complex(xi)
    k1, k2 = abs(m + s) / 2.0, abs(m - s) / 2.0
    x = chebyshev_gauss_nodes(n)
    D = barycentric_diff_matrix(x)
    D2 = D @ D

    om = 1.0 - x * x
    q = 1.0 + alpha * x * x
    p = q * om
    dp = 2.0 * alpha * x * om - 2.0 * x * q

    # The two divergent xi^2 pieces are combined ANALYTICALLY here.
    V0 = (-s * (1.0 - alpha) - 2.0 * alpha * x * x
          + (1.0 + alpha) ** 2 * xi * xi * x * x / q
          + (2.0 * s * (alpha * m - (1.0 + alpha) * xi) * x
             - 2.0 * m * (1.0 + alpha) * xi + s * s) / q
          - (1.0 + alpha) ** 2 * m * m / (q * om)
          - (1.0 + alpha) * (s * s + 2.0 * s * m * x) / om)

    g = -k1 / (1.0 - x) + k2 / (1.0 + x)
    dg = -k1 / (1.0 - x) ** 2 - k2 / (1.0 + x) ** 2

    A = (np.diag(p).astype(np.complex128) @ D2
         + np.diag(2.0 * p * g + dp).astype(np.complex128) @ D
         + np.diag(p * (dg + g * g) + dp * g + V0).astype(np.complex128))
    return -np.linalg.eigvals(A)


def separation_lambda(c, m: int, s: int, l: int, lam_a2: float = 0.0,
                      n: int = 160, steps: int = 8):
    """Separation constant in the convention the RADIAL equation uses.

    ``c = a w`` and ``lam_a2 = Lambda a^2``.  Equal to ``l(l+1) - s^2`` at
    ``c = 0``, ``lam_a2 = 0`` -- the value the ``a = 0`` gravitational solver
    independently requires -- and to ``A + s - 2 c m`` in general, with ``A``
    the spin-weighted spheroidal eigenvalue.

    The branch is followed by continuation from the spherical value.  Seeding
    it with the RADIAL target rather than the angular equation's own value
    (they differ by ``s(1-alpha)``) lands on a neighbouring eigenvalue, which
    is silent and wrong.
    """
    alpha = lam_a2 / 3.0
    raw_target = l * (l + 1) - s * (s - 1)      # the ANGULAR equation's value
    shift = s * (1.0 - alpha) + 4.0 * complex(c) * m

    if abs(complex(c)) < 1e-12 and abs(alpha) < 1e-12:
        ev = _angular_spectrum(0.0, m, s, 0.0, n)
        ev = ev[np.isfinite(ev)]
        return ev[np.argmin(np.abs(ev - raw_target))] - shift

    cur = complex(raw_target)
    for t in np.linspace(0.0, 1.0, steps + 1)[1:]:
        ev = _angular_spectrum(complex(c) * t, m, s, alpha * t, n)
        ev = ev[np.isfinite(ev)]
        cur = ev[np.argmin(np.abs(ev - cur))]
    return cur - shift


# ---------------------------------------------------------------- radial half
class KdSTeukolskyQNM:
    """Teukolsky quasinormal modes on Kerr-de Sitter at spin weight ``s``.

    ``s = 2`` is gravitational and is what this exists for.  ``s = -2`` is the
    same physics and is refused: it does not converge, for the reason in the
    module docstring.
    """

    def __init__(self, M: float = 1.0, a: float = 0.0, lam: float = 0.02,
                 s: int = 2, ell: int = 2, m: int = 0,
                 mapping: str = "affine"):
        if s < 0:
            raise ValueError(
                f"s = {s} is refused. The spectrum is identical to s = {-s}, "
                "but factoring the negative-spin horizon exponent leaves the "
                "unwanted solution diverging like x^-2 and no mode converges "
                "at any boundary branch. Use s = +|s|.")
        if ell < abs(s):
            raise ValueError(f"ell = {ell} < |s| = {abs(s)} has no mode")
        self.bg = KerrDeSitter(M, a, lam)
        self.mapping = mapping
        self.s, self.ell, self.m = int(s), int(ell), int(m)
        hz = self.bg.horizons()
        for need in ("event", "cosmo"):
            if need not in hz:
                raise ValueError(
                    f"no {need} horizon for M={M}, a={a}, lam={lam}: this "
                    "solver collocates between the event and cosmological "
                    "horizons and both must exist")
        self.r_plus, self.r_cosmo = hz["event"], hz["cosmo"]
        self.dp = float(self.bg.d_delta_r(self.r_plus))
        self.dc = float(self.bg.d_delta_r(self.r_cosmo))
        self.alpha = lam * a * a / 3.0

    # -------------------------------------------------------------- operator
    def matrices(self, n: int, lam_sep: complex):
        """``(M0, M1, M2)`` for ``(M0 + w M1 + w^2 M2) psi = 0``."""
        a, s = self.bg.a, self.s
        Xi = 1.0 + self.alpha
        rp, rc = self.r_plus, self.r_cosmo
        m = self.m

        if self.mapping == "log":
            r, D1, D2, (dri, drp, drc) = radial_grid(
                n, rp, rc, self.bg.horizons().get("inner"), "log", offsets=True)
            dr, ddr, h, dp, dc = factored_delta(self.bg, r, dri, drp, drc)
        else:
            r, D1, D2 = radial_grid(n, rp, rc, None, "affine")
            drp, drc, dp, dc = r - rp, rc - r, self.dp, self.dc
        if self.mapping != "log":
            dr, ddr = self.bg.delta_r(r), self.bg.d_delta_r(r)

        # exponents: -s - i sigma at r_+, +i sigma at r_c.
        Ap = -1j * Xi * (rp * rp + a * a) / dp
        Bp = 1j * Xi * a * m / dp - s
        Ac = 1j * Xi * (rc * rc + a * a) / dc
        Bc = -1j * Xi * a * m / dc

        if self.mapping != "log":
            den = (r - rp) * (rc - r)
            h = np.empty_like(r)
            ok = np.abs(den) > 1e-13
            h[ok] = dr[ok] / den[ok]
            span = rc - rp
            h[(~ok) & (np.abs(r - rp) <= np.abs(rc - r))] = self.dp / span
            h[(~ok) & (np.abs(r - rp) > np.abs(rc - r))] = -self.dc / span

        Uh = h * (Ap * drc - Ac * drp)
        Vh = h * (Bp * drc - Bc * drp)
        Wh = h * h * (-Ap * drc ** 2 - Ac * drp ** 2)
        Yh = h * h * (-Bp * drc ** 2 - Bc * drp ** 2)

        s2 = r * r + a * a                       # K = s2 w - a m
        cs = (s + 1.0) * (2.0 * s + 1.0)         # the Lambda-s cross term
        sp1 = s + 1.0

        M2 = np.diag(Uh ** 2 + Xi ** 2 * s2 * s2).astype(np.complex128)
        M1 = (2.0 * np.diag(dr * Uh) @ D1
              + np.diag(Wh + 2.0 * Uh * Vh + sp1 * ddr * Uh
                        - 2.0 * Xi ** 2 * s2 * a * m
                        - 1j * s * Xi * ddr * s2
                        + 4j * s * Xi * dr * r)).astype(np.complex128)
        M0 = (np.diag(dr * dr) @ D2
              + np.diag(2.0 * dr * Vh + sp1 * dr * ddr) @ D1
              + np.diag(Yh + Vh ** 2 + sp1 * ddr * Vh
                        + Xi ** 2 * (a * m) ** 2
                        + 1j * s * Xi * ddr * a * m
                        + dr * (s * (1.0 - self.alpha) - lam_sep
                                - 2.0 * self.bg.lam * cs * r * r / 3.0))
              ).astype(np.complex128)
        return M0, M1, M2

    def _raw(self, n: int, lam_sep: complex):
        M0, M1, M2 = self.matrices(n, lam_sep)
        k = M0.shape[0]
        I = np.eye(k, dtype=np.complex128)
        Z = np.zeros((k, k), dtype=np.complex128)
        from scipy.linalg import eig as _eig
        w = _eig(np.block([[Z, I], [-M0, -M1]]),
                 np.block([[I, Z], [Z, M2]]), right=False)
        w = w[np.isfinite(w)]
        return w[(w.imag < -1e-9) & (w.imag > -MAX_DAMPING)
                 & (np.abs(w.real) < MAX_REAL)]

    # ------------------------------------------------------------------ modes
    def mode(self, near: complex, n: int = 105, n2: int | None = None,
             tol: float = 3e-4, max_iter: int = 12, ang_n: int = 160):
        """The mode nearest ``near``, with ``lambda`` iterated to a fixed point.

        ``near`` is required rather than optional: the spectrum has more than
        one family, and at small ``Lambda`` the least-damped modes belong to
        the de Sitter branch tied to the cosmological horizon, not the
        photon-sphere branch that continues to Kerr.
        """
        n2 = n2 or n + 25
        w = complex(near)
        steps = []
        for _ in range(max_iter):
            lam_sep = separation_lambda(self.bg.a * w, self.m, self.s,
                                        self.ell, self.bg.lam * self.bg.a ** 2,
                                        n=ang_n)
            w1, w2 = self._raw(n, lam_sep), self._raw(n2, lam_sep)
            keep = [z for z in w1
                    if np.min(np.abs(w2 - z)) < tol * max(1.0, abs(z))]
            if not keep:
                return complex("nan")
            keep.sort(key=lambda z: min(abs(z - w), abs(z + np.conj(w))))
            new = keep[0]
            # measured modulo the mirror w -> -conj(w): at m = 0 the iteration
            # can alternate between a mode and its mirror, which is one mode
            steps.append(min(abs(new - w), abs(new + np.conj(w))))
            if steps[-1] < FIXED_POINT_TOL * max(1.0, abs(new)):
                return new
            w = new
        # the last iterate of an unconverged iteration is not a mode; until
        # 2026-09-10 it was returned as one (with a 1e-11 test that the
        # round-off floor never let pass, so EVERY call returned it). One
        # stopped at its floor inside the tolerance is accepted.
        return w if fixed_point_settled(steps, w, tol) else complex("nan")

    def modes(self, n: int = 105, n2: int | None = None, tol: float = 3e-4,
              max_iter: int = 8, ang_n: int = 160, n_seeds: int = 4):
        """Converged modes, least damped first, each with its OWN ``lambda``.

        Use this for a spectral GAP, where the answer is a minimum over modes
        you do not already know; use :meth:`mode` when you have a seed.

        ``lambda`` depends on ``xi = a w`` and is therefore mode-specific.  A
        single fixed-point solve shared across the spectrum does not merely
        blur the other modes -- it can DROP a genuine, less-damped one: at
        ``(2, +2)``, ``a = 0.2``, ``Lambda = 0.01`` the tracker's mode at
        damping ``0.08472`` is absent from such a list whose least-damped entry
        is ``0.08550``.  So the fixed-``lambda`` solve here supplies seeds only,
        and each seed is run through :meth:`mode`.

        Still not a guaranteed-complete spectrum -- a mode no seed reaches is
        missed.  For a censorship bound that is the SAFE direction: a missing
        mode can only lower the true gap, so ``beta`` computed from this is an
        upper bound and ``beta < 1/2`` stays conclusive.
        """
        lam0 = complex(self.ell * (self.ell + 1) - self.s * self.s)
        try:
            raw = self._raw(n, lam0)
        except Exception:                                    # noqa: BLE001
            return []
        seeds = sorted(raw, key=lambda z: (-z.imag, abs(z.real)))[:n_seeds]

        out: list[complex] = []
        for s0 in seeds:
            w = self.mode(s0, n=n, n2=n2, tol=tol, max_iter=max_iter,
                          ang_n=ang_n)
            if not np.isfinite(w) or w.imag >= -1e-9:
                continue
            if all(abs(w - u) > 1e-8 for u in out):
                out.append(w)
        out.sort(key=lambda z: (-z.imag, abs(z.real)))
        return out

    def __repr__(self):
        return (f"KdSTeukolskyQNM(M={self.bg.M}, a={self.bg.a}, "
                f"lam={self.bg.lam}, s={self.s}, ell={self.ell}, m={self.m})")
