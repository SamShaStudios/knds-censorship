"""Kerr-de Sitter quasinormal modes: rotating, with a cosmological horizon.

This is the half of E7 that is reachable.  The charged rotating case does not
separate -- gravitational and electromagnetic perturbations couple and Teukolsky
does not decouple them -- but Kerr-de Sitter does separate, and everything it
needs is already in this package in two halves that had never been joined.

Why not Leaver
--------------
:mod:`bhsim.physics.teukolsky` solves Kerr by Leaver's continued fraction.  It
does not carry over.  Kerr's radial equation has three regular singular points
(two horizons and infinity) and yields a three-term recurrence; Kerr-de Sitter's
``Delta_r`` is a QUARTIC, so there are four, the equation is Heun rather than
confluent Heun, and the recurrence grows to five terms needing Gaussian
elimination before a continued fraction exists at all.

Collocation does not care how many singular points there are.  So the method
here is the one :mod:`bhsim.physics.qnm` already uses for Schwarzschild-de
Sitter -- factor the horizon behaviour out of the unknown and collocate on the
closed interval between the event and cosmological horizons.

The piece that turned out to be already built
---------------------------------------------
At a horizon ``Delta_r ~ Delta_r'(r_h)(r - r_h)`` and the two behaviours are
``(r - r_h)^(+- i sigma_h)`` with

    sigma_h = Xi [ (r_h^2 + a^2) w - a m ] / Delta_r'(r_h)

which is AFFINE in ``w``.  That is exactly the shape the charged-scalar
generalisation in :mod:`bhsim.physics.qnm` was built for, where the exponent
gains a ``-qQ/r_h``: an ``w``-proportional part plus a constant.  Rotation needs
the same capability for a different reason, so the quadratic eigenvalue problem
survives unchanged and only the coefficients differ.

The coupling, and why this iterates
-----------------------------------
The separation constant depends on ``w`` through ``c = a w``, so radial and
angular halves are not independent: ``lambda(w)`` must hold at the answer.  The
radial problem is solved at fixed ``lambda``, ``lambda`` is recomputed at the
resulting ``w``, and the two are iterated to a fixed point.  At ``a = 0`` the
coupling vanishes identically and one pass is exact, which is the cheapest check
that the iteration is not doing something to the answer.

The two limits are the validation
---------------------------------
    a -> 0        must reproduce ScalarQNM on Schwarzschild-de Sitter
    Lambda -> 0   must reproduce kerr_scalar_qnm on Kerr

Neither shares code with this module beyond the metric functions, and the two
approach from perpendicular directions -- one drops the rotation, the other the
cosmological horizon -- so passing both is not one check twice.

Charge: Kerr-Newman-de Sitter, and the one field that still separates
--------------------------------------------------------------------
With charge, gravitational and electromagnetic perturbations couple and nothing
separates -- except a scalar. A charged scalar ``(nabla - i q A)^2 Phi = 0``
on Kerr-Newman-de Sitter separates with the SAME angular equation and a radial
equation whose only change is

    K = Xi [ (r^2 + a^2) w - a m ] - q Q r

(``scripts/verify_knds_metric.py`` checks this against the operator itself to
1e-40, along with the potential's ``1/Xi``). So the horizon exponent stays
affine in ``w`` -- its constant part becomes ``Xi a m + q Q r_h`` -- and the
potential's ``w``-free part becomes ``(Xi a m + q Q r)^2``: one position-
dependent shift replacing a constant, and the quadratic eigenproblem survives
again. At ``Q = 0`` it is the identical code path.

A charged field can GROW. :meth:`modes` returns decaying frequencies only, so
it cannot see an instability, and on an unstable background the gap it reports
is the wrong number with nothing wrong about it -- the failure that invalidated
the first charged censorship result in this package. :meth:`growing_modes`
exists for that and must be consulted before any ``beta`` is believed.

    a -> 0        must reproduce the charged ScalarQNM on Reissner-Nordstrom-de Sitter
"""
from __future__ import annotations

import numpy as np

from .kerr_de_sitter import KerrDeSitter
from .qnm import barycentric_diff_matrix, chebyshev_gauss_nodes

__all__ = ["angular_lambda", "KdSScalarQNM", "radial_grid"]

# Acceptance window for a raw eigenvalue, in units of 1/M.
#
# These are a LIMIT ON WHAT THIS MODULE ANSWERS, not tuning. A linearised
# quadratic eigenvalue problem returns 2n eigenvalues, most of them
# discretisation artefacts that scatter far from the physical spectrum, and the
# resolution-agreement test alone lets a pair of artefacts that happen to move
# together survive. The window keeps the search in the region where the
# fundamental and the first few overtones live.
#
# The cost is explicit: an overtone damped faster than MAX_DAMPING is DISCARDED,
# not "not found". Anything asking about deep overtones has to raise these and
# re-check convergence, because the far spectrum is where the collocation is
# least accurate.
MAX_DAMPING = 4.0      # |Im w| ceiling
MAX_REAL = 6.0         # |Re w| ceiling
# The lambda(w) iteration contracts and then wanders at a round-off floor,
# and the floor is NOT one number -- measured 2026-09-10/11: ~3e-9 for a
# near-horizon mode, ~3e-8 at n = 85, 1e-5 - 8e-5 for modes on the long
# Lambda <= 0.005 domains. A non-converging iteration looks nothing like
# that: the charged case that returned a wrong 'mode' jumps by 0.9 every
# step, between two modes. So the loop runs its full budget -- as every
# published number was computed; an early exit at 1e-7 stopped slowly
# contracting near-extremal iterations 1e-6 short, visible when Im w is
# 1e-3 -- and is accepted only if its last three steps are inside tol,
# the resolution agreement that defines a mode. Anything else is refused.
# FIXED_POINT_TOL is an exit for iterations that reach round-off.
FIXED_POINT_TOL = 1e-12
FLOOR_FRACTION = 1.0


def fixed_point_settled(steps, w, tol: float) -> bool:
    """True if a lambda(w) iteration's last three steps are inside
    ``FLOOR_FRACTION * tol`` (relative): stopped at its round-off floor."""
    return (len(steps) >= 3
            and max(steps[-3:]) < FLOOR_FRACTION * tol * max(1.0, abs(w)))


def radial_grid(n: int, rp: float, rc: float, r_inner: float | None = None,
                mapping: str = "affine", offsets: bool = False):
    """``(r, D1, D2)`` on the collocation nodes between r_+ and r_c.

    ``mapping="affine"`` is the original grid, linear in r. ``mapping="log"``
    collocates in

        y = ln( (r - r_-) / (r_+ - r_-) ),     y in [0, ln((r_c - r_-)/(r_+ - r_-))]

    and is what near-extremal holes need. As the horizons merge, r_- sits a
    distance eps = r_+ - r_- outside the domain, and a singular point that
    close ruins a Chebyshev expansion in r: the solution varies on the scale
    eps near r_+ and on the scale 1 far from it, and an affine grid cannot
    afford both. In y the inner horizon is pushed to -infinity and the throat
    of width eps gets the same resolution as the far field -- a log(1/eps)
    cost instead of a 1/eps one.

    Derivatives by the chain rule: dr/dx = (r - r_-) Y/2, so D1 = diag(1 /
    (dr/dx)) D and D2 = D1 D1 (the product rule is carried by composing).
    """
    x = chebyshev_gauss_nodes(n)
    D = barycentric_diff_matrix(x)
    if mapping == "affine":
        r = 0.5 * (rc + rp) + 0.5 * (rc - rp) * x
        D1 = D * (2.0 / (rc - rp))
    elif mapping == "log":
        if r_inner is None or not (r_inner < rp):
            raise ValueError("the log map needs an inner horizon below r_+")
        eps = rp - r_inner
        Y = np.log((rc - r_inner) / eps)
        y = 0.5 * Y * (x + 1.0)
        r = r_inner + eps * np.exp(y)
        D1 = np.diag(1.0 / ((r - r_inner) * 0.5 * Y)) @ D
        if offsets:
            # the three distances WITHOUT subtracting nearly equal numbers:
            # r - r_+ = eps expm1(y) is exact where r - r_+ ~ 1e-12
            off = (eps * np.exp(y), eps * np.expm1(y),
                   -(rc - r_inner) * np.expm1(y - Y))
            return r, D1, D1 @ D1, off
    else:
        raise ValueError(f"unknown mapping {mapping!r}")
    if offsets:
        ri = r_inner if r_inner is not None else 0.0
        return r, D1, D1 @ D1, (r - ri, r - rp, rc - r)
    return r, D1, D1 @ D1


def factored_delta(bg, r, dri, drp, drc):
    """``(Delta_r, Delta_r', h, Delta_r'(r_+), Delta_r'(r_c))`` from the ROOTS.

        Delta_r = (Lambda/3)(r - r_neg)(r - r_-)(r - r_+)(r_c - r)

    Near-extremal holes need this. Evaluating the expanded quartic where
    Delta_r ~ 1e-12 keeps a few significant digits at best, and the same
    cancellation hits Delta_r'(r_+) ~ kappa_+ -- the loss that capped the
    solver near a/a_ext = 0.9995. Factored, h = Delta_r / ((r - r_+)(r_c - r))
    is (Lambda/3)(r - r_neg)(r - r_-) with no division at all, and every
    distance comes from the grid rather than from a subtraction.
    """
    hz = bg.horizons()
    rn, ri, rp, rc = hz["neg"], hz["inner"], hz["event"], hz["cosmo"]
    c = bg.lam / 3.0
    h = c * (r - rn) * dri
    hp = c * (dri + (r - rn))
    q = drp * drc
    qp = drc - drp
    dp = c * (rp - rn) * (rp - ri) * (rc - rp)
    dc = -c * (rc - rn) * (rc - ri) * (rc - rp)
    return h * q, hp * q + h * qp, h, dp, dc


def _u_matrix(m: int, lmax: int):
    """``(ls, U)`` with U the tridiagonal matrix of ``cos(theta)`` in the
    spherical-harmonic basis at fixed ``m``.  Same construction as
    :mod:`bhsim.physics.kerr_qnm`; repeated rather than imported because that
    module's copy is private to it."""
    ls = np.arange(abs(m), abs(m) + lmax + 1)
    n = len(ls)
    U = np.zeros((n, n))
    for i, l in enumerate(ls):
        if i + 1 < n:
            c = np.sqrt(((l + 1) ** 2 - m * m) /
                        ((2 * l + 1.0) * (2 * l + 3.0)))
            U[i, i + 1] = c
            U[i + 1, i] = c
    return ls, U


def angular_lambda(c, m: int, l: int, lam_a2: float = 0.0, lmax: int = 30,
                   prev: complex | None = None):
    """The ``l`` branch of the separation constant at ``c = a w``.

    Found by CONTINUATION from the spherical limit c = 0, Lambda a^2 = 0,
    where the branch is exactly l(l+1) -- or, with ``prev``, by following an
    already-tracked branch from a nearby c. Until 2026-09-10 this took the
    eigenvalue nearest l(l+1) at the target c (whatever its comment said),
    which is the trap the Kerr Teukolsky solver recorded: once |c| ~ 1 the
    shift 2 m c is comparable to the gap between branches and "nearest
    l(l+1)" lands on l + 1. It returned the Kerr a = 0.7, l = m = 4 scalar
    mode as 1.398 against Leaver's 1.2154.
    """
    c = complex(c)
    if prev is not None:
        vals = _angular_eigs(c, m, lam_a2)
        return complex(vals[np.argmin(np.abs(vals - prev))])
    # steps small enough that one step moves lambda by much less than the
    # branch spacing ~ 2(l+1): the total shift is ~ 2|m c| + |c|^2
    steps = 2 + int(np.ceil(6.0 * (2.0 * abs(m * c) + abs(c) ** 2) / (l + 1.0)))
    target = complex(l * (l + 1.0))
    for k in range(steps + 1):
        f = k / steps
        vals = _angular_eigs(c * f, m, lam_a2 * f)
        target = complex(vals[np.argmin(np.abs(vals - target))])
    return target


def _angular_eigs(c, m: int, lam_a2: float = 0.0):
    """Every eigenvalue of the angular operator -- the separation constant's
    candidates, one per l branch. for the Kerr-de Sitter angular equation.

    ``c = a w`` and ``lam_a2 = Lambda a^2``.  The operator is

        (1/sin) d/dth ( Delta_th sin dS/dth )
            + [ lambda - Xi^2 (a w sin^2 - m)^2 / (Delta_th sin^2) ] S = 0

    with ``Delta_th = 1 + (lam_a2/3) cos^2``.  At ``lam_a2 = 0`` this is the
    ordinary spheroidal problem and the routine reduces to
    :func:`bhsim.physics.kerr_qnm.spheroidal_A` up to the conventional shift
    ``A = lambda + 2 a w m - (a w)^2``.

    Solved in the spherical-harmonic basis by collocation in ``u = cos(theta)``
    rather than by a matrix element expansion, because ``Delta_th`` in the
    denominator has no clean tridiagonal form -- and a wrong matrix element is
    exactly the kind of error that reproduces the right limit and nothing else.
    """
    c = complex(c)
    xi = 1.0 + lam_a2 / 3.0
    n = 240
    # interior Gauss-Chebyshev nodes in u = cos(theta): the operator is singular
    # at the poles, so the endpoints are never collocated on
    k = np.arange(1, n + 1)
    u = np.cos((2 * k - 1) * np.pi / (2 * n))
    D = barycentric_diff_matrix(u)
    D2 = D @ D

    s2 = 1.0 - u * u                       # sin^2
    dth = 1.0 + (lam_a2 / 3.0) * u * u     # Delta_theta
    d_dth = (2.0 * lam_a2 / 3.0) * u       # d Delta_theta / du

    # In u: d/du[ Delta_th (1-u^2) dS/du ] + [ lambda - Xi^2 (c(1-u^2) - m)^2
    #                                          / (Delta_th (1-u^2)) ] S = 0
    lead = dth * s2
    dlead = d_dth * s2 - 2.0 * u * dth
    pot = -(xi ** 2) * (c * s2 - m) ** 2 / (dth * s2)

    A = (np.diag(lead).astype(complex) @ D2
         + np.diag(dlead).astype(complex) @ D
         + np.diag(pot))
    # eigenvalues of -A are lambda
    return np.linalg.eigvals(-A)


class KdSScalarQNM:
    """Massless scalar quasinormal modes of Kerr-de Sitter."""

    def __init__(self, M: float = 1.0, a: float = 0.0, lam: float = 0.02,
                 ell: int = 2, m: int = 0, Q: float = 0.0, charge: float = 0.0,
                 mapping: str = "affine", background=None):
        # background= takes any Carter-form background with delta_r,
        # d_delta_r, horizons, surface_gravity, a, lam, Q and Xi -- e.g. a
        # MassFunctionDeSitter for a spinning regular core
        self.bg = background if background is not None else KerrDeSitter(M, a, lam, Q=Q)
        self.mapping = mapping
        self.ell, self.m = int(ell), int(m)
        self.charge = float(charge)
        if self.charge != 0.0 and Q == 0.0:
            raise ValueError("a charged scalar needs a charged background; with "
                             "Q = 0 the coupling qQ vanishes identically")
        hz = self.bg.horizons()
        for need in ("event", "cosmo"):
            if need not in hz:
                raise ValueError(
                    f"no {need} horizon for M={M}, a={a}, lam={lam}: this "
                    "solver collocates on the closed interval between the "
                    "event and cosmological horizons and both must exist")
        self.r_plus, self.r_cosmo = hz["event"], hz["cosmo"]
        self.dp = float(self.bg.d_delta_r(self.r_plus))    # > 0
        self.dc = float(self.bg.d_delta_r(self.r_cosmo))   # < 0

    # ------------------------------------------------------------ the operator
    def matrices(self, n: int, lam_sep: complex):
        """``(M0, M1, M2)`` for ``(M0 + w M1 + w^2 M2) psi = 0`` at fixed
        separation constant.

        Writing ``R = (r-r_+)^(-i s_+) (r_c-r)^(-i s_c) psi`` with
        ``s_h = Xi[(r_h^2+a^2) w - a m]/Delta_r'(r_h)`` -- ingoing at the event
        horizon, outgoing at the cosmological one -- and multiplying through by
        ``Delta_r``, every coefficient below is finite on the CLOSED interval.
        The pole-clearing is the same trick as the spherical solver: the
        prefactor's logarithmic derivative has simple poles at both ends and
        ``Delta_r`` has simple zeros there.
        """
        a, Xi = self.bg.a, self.bg.Xi
        rp, rc = self.r_plus, self.r_cosmo

        if self.mapping == "log":
            r, D1, D2, (dri, drp, drc) = radial_grid(
                n, rp, rc, self.bg.horizons().get("inner"), "log", offsets=True)
            dr, ddr, h, dp, dc = factored_delta(self.bg, r, dri, drp, drc)
        else:
            r, D1, D2 = radial_grid(n, rp, rc, None, "affine")
            drp, drc, dp, dc = r - rp, rc - r, self.dp, self.dc

        if self.mapping != "log":
            dr = self.bg.delta_r(r)
            ddr = self.bg.d_delta_r(r)

        # K = Xi (r^2+a^2) w - shift(r), shift = Xi a m + q Q r. Uncharged, the
        # shift is the constant Xi a m and this is Kerr-de Sitter unchanged.
        qQ = self.charge * self.bg.Q
        shift = lambda x: Xi * a * self.m + qQ * x

        # exponents: s_h = w * Ah + Bh
        Ap = -1j * Xi * (rp * rp + a * a) / dp
        Bp = 1j * shift(rp) / dp
        # OUTGOING at the cosmological horizon, so this exponent is +i, not
        # -i: imposing ingoing at both ends is self-consistent, solvable, and
        # returns the anti-quasinormal branch in the UPPER half plane. It looks
        # like a working spectrum until you notice Im w > 0.
        Ac = 1j * Xi * (rc * rc + a * a) / dc
        Bc = -1j * shift(rc) / dc
        # R = (r-rp)^{Ap w + Bp} (rc-r)^{Ac w + Bc} psi
        #   => R'/R = (Ap w + Bp)/(r-rp) - (Ac w + Bc)/(rc-r)

        # h = Delta_r / ((r-rp)(rc-r)), regular and nonzero on the interval,
        # supplied by its limit where the quotient is 0/0
        if self.mapping != "log":
            den = (r - rp) * (rc - r)
            h = np.empty_like(r)
            ok = np.abs(den) > 1e-13
            h[ok] = dr[ok] / den[ok]
            span = rc - rp
            near_p = (~ok) & (np.abs(r - rp) <= np.abs(rc - r))
            near_c = (~ok) & (np.abs(r - rp) > np.abs(rc - r))
            if near_p.any():
                h[near_p] = self.dp / span
            if near_c.any():
                h[near_c] = -self.dc / span

        # Delta_r * (R'/R) split into w-proportional and constant parts
        Uhat = h * (Ap * drc - Ac * drp)
        Vhat = h * (Bp * drc - Bc * drp)
        # Delta_r^2 * d/dr(R'/R) likewise
        What = h * h * (-Ap * drc ** 2 - Ac * drp ** 2)
        Yhat = h * h * (-Bp * drc ** 2 - Bc * drp ** 2)

        # the potential term, Delta_r * [ K^2/Delta_r - lambda ]
        #   K = Xi (r^2+a^2) w - shift(r),  so K^2 is quadratic in w
        s = r * r + a * a
        sh = shift(r)
        K2_w2 = (Xi ** 2) * s * s
        K2_w1 = -2.0 * Xi * s * sh
        K2_w0 = sh * sh

        M2 = np.diag(Uhat ** 2 + K2_w2).astype(np.complex128)
        M1 = (2.0 * np.diag(dr * Uhat) @ D1
              + np.diag(What + 2.0 * Uhat * Vhat + ddr * Uhat
                        + K2_w1)).astype(np.complex128)
        M0 = (np.diag(dr * dr) @ D2
              + np.diag(2.0 * dr * Vhat + dr * ddr) @ D1
              + np.diag(Yhat + Vhat ** 2 + ddr * Vhat
                        + K2_w0 - lam_sep * dr)).astype(np.complex128)
        return M0, M1, M2

    def _raw(self, n: int, lam_sep: complex):
        M0, M1, M2 = self.matrices(n, lam_sep)
        k = M0.shape[0]
        I = np.eye(k, dtype=np.complex128)
        Z = np.zeros((k, k), dtype=np.complex128)
        A = np.block([[Z, I], [-M0, -M1]])
        B = np.block([[I, Z], [Z, M2]])
        from scipy.linalg import eig as _eig
        w = _eig(A, B, right=False)
        return w[np.isfinite(w)]

    def modes(self, n: int = 70, n2: int | None = None, tol: float = 3e-4,
              max_iter: int = 24, near: complex | None = None):
        """Converged quasinormal frequencies, decaying and in the lower half.

        A frequency is kept only if it survives a change of resolution, which
        is what separates a mode from a discretisation artefact.  ``lambda`` is
        iterated with ``w`` to a fixed point; at ``a = 0`` the coupling is
        identically zero and the loop exits after one pass.

        ``near`` selects which FAMILY to follow.  The spectrum has more than
        one: as ``Lambda -> 0`` the least-damped modes are the de Sitter branch
        tied to the cosmological horizon, with ``Re w`` near zero, while the
        photon-sphere branch that continues to Kerr sits further down.  Sorting
        by damping answers the cosmic-censorship question and NOT the
        ``Lambda -> 0`` comparison, so the caller says which it means: ``near``
        given tracks the branch closest to it, ``near=None`` returns the
        least-damped.

        ``tol`` is the resolution-agreement threshold, and 3e-4 is the method's
        honest accuracy on a long domain rather than a hopeful number -- at
        ``Lambda = 0.005`` the best match between n = 110 and 130 was 6.7e-05,
        so a 1e-5 threshold rejected the true mode along with the artefacts.
        """
        n2 = n2 or n + 24
        lam_sep = complex(self.ell * (self.ell + 1))
        lam_a2 = self.bg.lam * self.bg.a ** 2

        best = None
        converged = self.bg.a == 0.0
        steps = []
        for _ in range(max_iter):
            w1 = self._raw(n, lam_sep)
            w2 = self._raw(n2, lam_sep)
            keep = []
            for z in w1:
                if z.imag >= -1e-9 or z.imag < -MAX_DAMPING or abs(z.real) > MAX_REAL:
                    continue
                if np.min(np.abs(w2 - z)) < tol * max(1.0, abs(z)):
                    keep.append(z)
            if not keep:
                return []
            keep.sort(key=(lambda z: abs(z - near)) if near is not None
                      else (lambda z: (-z.imag, abs(z.real))))
            w_new = keep[0]
            # continue from c = 0 on the first pass, then follow the branch
            lam_new = angular_lambda(self.bg.a * w_new, self.m, self.ell,
                                     lam_a2, prev=(lam_sep if best is not None
                                                   else None))
            if best is not None:
                steps.append(abs(w_new - best))
            if steps and steps[-1] < FIXED_POINT_TOL * max(1.0, abs(w_new)):
                lam_sep = lam_new
                best = w_new
                converged = True
                break
            lam_sep, best = lam_new, w_new
            if self.bg.a == 0.0:
                break          # no coupling to iterate
        if not converged and fixed_point_settled(steps, best, tol):
            converged = True       # stopped at its floor, inside the tolerance
        if not converged:
            # an unconverged lambda iteration is NOT a mode: returning its last
            # iterate gave the charged l = 2 and l = 3 "modes" as the same
            # number. Refuse instead.
            return []
        # one final solve at the converged separation constant
        w1 = self._raw(n, lam_sep)
        w2 = self._raw(n2, lam_sep)
        out = []
        for z in w1:
            if z.imag >= -1e-9 or z.imag < -MAX_DAMPING or abs(z.real) > MAX_REAL:
                continue
            if np.min(np.abs(w2 - z)) < tol * max(1.0, abs(z)):
                out.append(z)
        out.sort(key=(lambda z: abs(z - near)) if near is not None
                 else (lambda z: (-z.imag, abs(z.real))))
        if self.bg.a != 0.0 and out:
            # only the TRACKED mode has its own lambda; every other eigenvalue
            # at this lambda belongs to a different w, so it is not a mode.
            # Returning them let sweeps take minima over non-modes (found by
            # the 2D solver, bhsim/physics/qnm2d.py, 2026-09-10).
            out = [min(out, key=lambda z: abs(z - best))]
        return out

    def _filtered(self, n, n2, tol, lam_sep, growing):
        """Resolution-confirmed eigenvalues at fixed separation constant, on
        one side of the real axis."""
        w1 = self._raw(n, lam_sep)
        w2 = self._raw(n2, lam_sep)
        out = []
        for z in w1:
            if growing:
                if z.imag <= 1e-9 or z.imag > MAX_DAMPING:
                    continue
            elif z.imag >= -1e-9 or z.imag < -MAX_DAMPING:
                continue
            if abs(z.real) > MAX_REAL:
                continue
            if np.min(np.abs(w2 - z)) < tol * max(1.0, abs(z)):
                out.append(z)
        return out

    def growing_modes(self, n: int = 70, n2: int | None = None,
                      tol: float = 3e-4, max_iter: int = 24):
        """Converged frequencies with ``Im w > 0`` -- perturbations that GROW.

        Each candidate from the fixed-``lambda`` solve is carried through the
        ``lambda(w)`` iteration on its own, as :mod:`kds_teukolsky` does for
        damped modes, because sharing one ``lambda`` between candidates is what
        dropped real modes there. A candidate that crosses into the lower half
        plane under iteration is not a growing mode and is not returned.

        For superradiance the necessary condition is
        ``0 < Re w < superradiant_bound()`` (or the mirror for negative
        bound); a returned mode outside it should be treated as suspect.
        """
        n2 = n2 or n + 24
        lam_a2 = self.bg.lam * self.bg.a ** 2
        lam0 = complex(self.ell * (self.ell + 1))
        out = []
        for z in self._filtered(n, n2, tol, lam0, True):
            lam_sep, w = lam0, z
            steps = []
            if self.bg.a != 0.0:
                for _it in range(max_iter):
                    lam_new = angular_lambda(self.bg.a * w, self.m, self.ell, lam_a2,
                                             prev=(lam_sep if _it else None))
                    cand = self._filtered(n, n2, tol, lam_new, True)
                    if not cand:
                        w = None
                        break
                    w_new = min(cand, key=lambda c: abs(c - w))
                    steps.append(abs(w_new - w))
                    done = steps[-1] < FIXED_POINT_TOL * max(1.0, abs(w_new))
                    lam_sep, w = lam_new, w_new
                    if done:
                        break
                else:
                    if not fixed_point_settled(steps, w, tol):
                        w = None       # never converged: not a mode
            if w is not None and all(abs(w - o) > 1e-8 for o in out):
                out.append(w)
        return out

    def superradiant_bound(self) -> float:
        """``(Xi a m + q Q r_+) / (Xi (r_+^2 + a^2))`` = ``m Omega_H + q Phi_H``:
        the frequency at which the event-horizon exponent vanishes, and the
        edge of the superradiant band."""
        bg, rp = self.bg, self.r_plus
        return float((bg.Xi * bg.a * self.m + self.charge * bg.Q * rp)
                     / (bg.Xi * (rp * rp + bg.a ** 2)))

    def fundamental(self, **kw):
        """The least-damped mode, or -- with ``near=`` -- the tracked branch."""
        ms = self.modes(**kw)
        return ms[0] if ms else complex("nan")
