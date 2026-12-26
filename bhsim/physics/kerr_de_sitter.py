"""Kerr-de Sitter: the metric functions, its four horizons, and its limits.

The geometry behind the rotating spectra in this repository.

NOT by Newman-Janis, and the difference is not small
----------------------------------------------------
:mod:`bhsim.metrics.rotating` spins up a static metric by Newman-Janis on its
mass function, and Schwarzschild-de Sitter *is* a mass function::

    f = 1 - 2M/r - Lambda r^2/3 = 1 - 2 m(r)/r,     m(r) = M + Lambda r^3/6

so the trick appears to apply.  It does not.  Carrying that m(r) through the
Kerr-Schild form gives ``Delta = r^2 + a^2 - 2Mr - Lambda r^4/3``, while the
true Kerr-de Sitter solution (Carter 1968) has

    Delta_r = (r^2 + a^2)(1 - Lambda r^2 / 3) - 2 M r

which differs by ``-Lambda a^2 r^2 / 3``.  Newman-Janis also produces neither
of the two other pieces the real solution needs -- the polar function
``Delta_theta`` and the normalisation ``Xi`` -- both of which are ``1`` when
``Lambda a^2 = 0`` and so are invisible in either limit taken alone.  A
Newman-Janis "Kerr-de Sitter" would therefore pass an ``a -> 0`` check and a
``Lambda -> 0`` check and still be the wrong spacetime at ``O(Lambda a^2)``.

    Delta_r     = (r^2 + a^2)(1 - Lambda r^2/3) - 2 M r + Q^2
    Delta_theta = 1 + (Lambda a^2 / 3) cos^2(theta)
    Xi          = 1 + Lambda a^2 / 3
    rho^2       = r^2 + a^2 cos^2(theta)

Four horizons, and picking them by position is a trap
-----------------------------------------------------
``Delta_r`` is a QUARTIC, so it has up to four real roots: one negative, the
inner (Cauchy) horizon, the event horizon, and the cosmological horizon.  Kerr
has three singular points in its radial equation; this has four, which is why
Leaver's three-term recurrence does not carry over and the spectrum here is
solved by collocation instead.

The roots are returned sorted and named, never indexed by position -- a
near-extremal or a Nariai-limit case can merge two of them, and
``horizons[-2]`` has already selected the wrong pair once in this package (the
quasinormal domain bug).

Charge, and the Xi that the surface gravity was missing
-------------------------------------------------------
With charge this is Kerr-Newman-de Sitter: ``Delta_r`` gains ``+Q^2`` and
nothing else in the metric changes. The Maxwell potential that goes with it is

    A = -(Q r / (Xi rho^2)) (dt - a sin^2(theta) dphi)

and the ``1/Xi`` is not optional: with it the Einstein-Maxwell-Lambda equations
hold to 1e-39 at generic (a, Lambda, Q); without it they fail at 1%. Checked by
``scripts/verify_knds_metric.py``, which works from the field equations and
never takes a limit, because every factor of Xi is invisible in both.

The same script found :meth:`surface_gravity` WRONG until 2026-09-10. In the
time this chart uses -- the one the separated wave equations here are written
in, with ``Xi K`` in the horizon exponent -- the surface gravity of the Killing
horizon is ``|Delta_r'| / (2 Xi (r_h^2 + a^2))``. The ``Xi`` was missing, so
kappa came out too large by exactly ``Xi`` and every rotating censorship ratio
``beta = alpha/kappa_-`` computed before then was too SMALL by that factor --
0.7% at ``Lambda = 0.02``. The Killing-vector value agrees with the corrected
formula to 12 digits at all three horizons.
"""
from __future__ import annotations

import numpy as np

__all__ = ["KerrDeSitter", "MassFunctionDeSitter"]


class KerrDeSitter:
    """Carter's Kerr-de Sitter, as the functions a separated wave needs.

    This is deliberately NOT a :class:`bhsim.metrics.base.Metric`: nothing here
    ray-traces on it.  What a quasinormal calculation needs is
    ``Delta_r``, ``Delta_theta``, ``Xi`` and the horizon radii, and building a
    full Kerr-Schild chart to get them would be work in service of nothing.
    """

    def __init__(self, M: float = 1.0, a: float = 0.0, lam: float = 0.0,
                 Q: float = 0.0):
        if abs(a) > 1e-14 and lam < 0.0:
            raise ValueError("this module is de Sitter (lam >= 0); "
                             "anti-de Sitter changes the boundary conditions, "
                             "not just a sign")
        self.M, self.a, self.lam = float(M), float(a), float(lam)
        self.Q = float(Q)
        self.Xi = 1.0 + self.lam * self.a ** 2 / 3.0

    # ---------------------------------------------------------------- pieces
    def delta_r(self, r):
        r = np.asarray(r, dtype=float)
        return ((r * r + self.a ** 2) * (1.0 - self.lam * r * r / 3.0)
                - 2.0 * self.M * r + self.Q ** 2)

    def d_delta_r(self, r):
        """``d Delta_r / dr``, analytic -- the surface gravities need it."""
        r = np.asarray(r, dtype=float)
        return (2.0 * r * (1.0 - self.lam * r * r / 3.0)
                - (r * r + self.a ** 2) * (2.0 * self.lam * r / 3.0)
                - 2.0 * self.M)

    def delta_theta(self, theta):
        c = np.cos(np.asarray(theta, dtype=float))
        return 1.0 + self.lam * self.a ** 2 * c * c / 3.0

    # -------------------------------------------------------------- horizons
    def horizons(self):
        """``dict`` of the real roots of ``Delta_r``, named not indexed.

        Keys present only when the root exists: ``neg``, ``inner``, ``event``,
        ``cosmo``.  Naming rather than positional indexing is deliberate: this
        package has already shipped a bug that took ``horizons[-2]`` to be the
        event horizon and got the Cauchy horizon on a two-horizon spacetime.
        """
        # Delta_r = -(lam/3) r^4 + (1 - lam a^2/3) r^2 - 2 M r + a^2 + Q^2
        c0 = self.a ** 2 + self.Q ** 2
        if self.lam == 0.0:
            co = [1.0, -2.0 * self.M, c0]          # r^2 - 2Mr + a^2 + Q^2
        else:
            co = [-self.lam / 3.0, 0.0,
                  1.0 - self.lam * self.a ** 2 / 3.0,
                  -2.0 * self.M, c0]
        rts = np.roots(co)
        real = np.sort(rts[np.abs(rts.imag) < 1e-9 * max(1.0, np.abs(rts.real).max())].real)

        out = {}
        # Delta_r(0) = a^2 + Q^2, so r = 0 is a root ONLY at a = Q = 0 -- and there it
        # is the singularity, not a horizon. Naming it "inner" would hand a
        # downstream solver a domain starting at the curvature singularity.
        tiny = 1e-12 * max(1.0, self.M)
        neg = real[real < -tiny]
        pos = real[real > tiny]
        if neg.size:
            out["neg"] = float(neg[-1])
        if self.lam == 0.0:
            if pos.size >= 2:
                out["inner"], out["event"] = float(pos[0]), float(pos[-1])
            elif pos.size == 1:
                out["event"] = float(pos[0])
        else:
            # with Lambda > 0 the positive roots are inner < event < cosmo
            if pos.size >= 3:
                out["inner"], out["event"], out["cosmo"] = (float(pos[0]),
                                                            float(pos[1]),
                                                            float(pos[2]))
            elif pos.size == 2:
                # the inner and event horizons have merged, or M is small
                out["event"], out["cosmo"] = float(pos[0]), float(pos[1])
        return out

    def surface_gravity(self, which: str) -> float:
        """``|Delta_r'(r_h)| / (2 Xi (r_h^2 + a^2))`` at a named horizon.

        The ``Xi`` was missing before 2026-09-10 (see the module docstring);
        ``checks.py`` now pins this against the Killing-vector value."""
        r_h = self.horizons()[which]
        return float(abs(self.d_delta_r(r_h))
                     / (2.0 * self.Xi * (r_h ** 2 + self.a ** 2)))

    # ------------------------------------------------------------- the limits
    def f_static(self, r):
        """``f(r)`` of the ``a = 0`` limit, for comparison with the spherical
        solver.  ``Delta_r / r^2`` at ``a = 0`` is exactly
        ``1 - 2M/r + Q^2/r^2 - Lambda r^2/3``."""
        r = np.asarray(r, dtype=float)
        return (1.0 - 2.0 * self.M / r + self.Q ** 2 / (r * r)
                - self.lam * r * r / 3.0)

    def __repr__(self):
        return (f"KerrDeSitter(M={self.M}, a={self.a}, lam={self.lam}, "
                f"Q={self.Q}, Xi={self.Xi:.6f})")

    # --------------------------------------------------- circular equatorial orbits
    # Where a thin accretion disk can live. Carter's equatorial metric is
    #   g_tt = -(Dr - a^2)/(Xi^2 r^2),   g_tphi = a (Dr - (r^2+a^2))/(Xi^2 r^2),
    #   g_phiphi = ((r^2+a^2)^2 - Dr a^2)/(Xi^2 r^2)
    # with Dr = (r^2+a^2)(1 - y r^2) - 2Mr + Q^2, y = Lambda/3, and the circular
    # geodesic condition g_tt' + 2 Omega g_tphi' + Omega^2 g_phiphi' = 0 is solved by
    #   Omega = s W / (1 + s a W),      W = sqrt((M r - Q^2)/r^4 - y)
    # (s = +1 prograde): Kerr's sqrt(M)/(r^{3/2} + a sqrt(M)) at y = Q = 0. The
    # Xi^2 cancels. W is real only inside the STATIC radius, where the hole's pull
    # still beats the expansion; beyond it no circular orbit exists at all.
    def _eq_metric(self, r):
        r = np.asarray(r, dtype=float)
        a, X2 = self.a, self.Xi ** 2
        D = self.delta_r(r)
        return (-(D - a * a) / (X2 * r * r),
                a * (D - (r * r + a * a)) / (X2 * r * r),
                ((r * r + a * a) ** 2 - D * a * a) / (X2 * r * r))

    def circular_orbit(self, r, prograde: bool = True):
        """``(Omega, E, L)`` of the circular equatorial geodesic at ``r``.

        ``E = -u_t`` and ``L = u_phi`` per unit rest mass, in Carter's t -- the
        same normalisation as the engine's ingoing chart, whose ``p_v = p_t``.
        NaN where no timelike circular orbit exists (beyond the static radius, or
        inside the photon orbit)."""
        r = np.asarray(r, dtype=float)
        s = 1.0 if prograde else -1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            W = np.sqrt((self.M * r - self.Q ** 2) / r ** 4 - self.lam / 3.0)
            Om = s * W / (1.0 + s * self.a * W)
            gtt, gtp, gpp = self._eq_metric(r)
            n = -(gtt + 2.0 * Om * gtp + Om * Om * gpp)
            ut = np.where(n > 0, 1.0 / np.sqrt(np.where(n > 0, n, 1.0)), np.nan)
            E = -(gtt + Om * gtp) * ut
            L = (gtp + Om * gpp) * ut
        return Om, E, L

    def static_radius(self) -> float:
        """Where ``W = 0``: ``M r - Q^2 = (Lambda/3) r^4``, the outer root."""
        if self.lam <= 0.0:
            return float("inf")
        rts = np.roots([self.lam / 3.0, 0.0, 0.0, -self.M, self.Q ** 2])
        real = rts[np.abs(rts.imag) < 1e-9].real
        return float(real.max())

    def marginally_stable_orbits(self, prograde: bool = True, n: int = 20000):
        """``dict`` with ``isco`` and ``omso``, the inner and outer marginally stable
        circular orbits, or ``{}`` when no stable circular orbit exists at all.

        Circular orbits are stable where L(r) rises with r (``E' = Omega L'`` along
        the sequence), so the two are the minimum and the maximum of L. With
        Lambda > 0 the outer one is real: past it the expansion destabilises every
        orbit, and a thin disk must end there. Above a critical Lambda the two
        merge and vanish -- Stuchlik & Hledik (1999) give Lambda/3 = 12/15^4 for
        a = 0 -- and no thin disk exists anywhere."""
        hz = self.horizons()
        lo = hz.get("event", 0.0) * 1.0001 + 1e-6
        hi = min(self.static_radius(), hz.get("cosmo", np.inf)) * 0.99999
        rr = np.geomspace(lo, hi, n)
        _, _, L = self.circular_orbit(rr, prograde)
        L = np.abs(L)
        h = 1e-6 * rr
        dL = (np.abs(self.circular_orbit(rr + h, prograde)[2])
              - np.abs(self.circular_orbit(rr - h, prograde)[2])) / (2 * h)
        ok = np.isfinite(dL)
        idx = np.flatnonzero(ok[1:] & ok[:-1] & (np.sign(dL[1:]) != np.sign(dL[:-1])))

        def dLf(x):
            hx = 1e-6 * x
            return (abs(self.circular_orbit(x + hx, prograde)[2])
                    - abs(self.circular_orbit(x - hx, prograde)[2])) / (2 * hx)

        roots = []
        for i in idx:
            a_, b_ = rr[i], rr[i + 1]
            fa = dLf(a_)
            for _ in range(60):
                m = 0.5 * (a_ + b_)
                fm = dLf(m)
                if np.sign(fm) == np.sign(fa):
                    a_, fa = m, fm
                else:
                    b_ = m
            roots.append((0.5 * (a_ + b_), dL[i] < 0))
        out = {}
        for x, falling_before in roots:
            if falling_before and "isco" not in out:
                out["isco"] = float(x)            # L stops falling: stability begins
            elif not falling_before and "isco" in out and "omso" not in out:
                out["omso"] = float(x)            # L stops rising: stability ends
        return out if ("isco" in out and "omso" in out) else {}


class MassFunctionDeSitter(KerrDeSitter):
    """Carter's form with the mass replaced by a function of r:

        Delta_r = (r^2 + a^2)(1 - Lambda r^2/3) - 2 m(r) r

    At Lambda = 0 this is exactly the Newman-Janis spinning core of
    :mod:`bhsim.metrics.rotating` in Boyer-Lindquist form (Kerr with M -> m(r)).
    With Lambda > 0 it is NOT a known solution of anything; it exists to give
    the scalar solver a cosmological horizon, and results are read only in the
    Lambda -> 0 limit, reached by extrapolation -- the route that took
    Kerr-de Sitter onto Leaver's Kerr value.

    The scalar still separates: the Carter structure of the inverse metric and
    sqrt(-g) = rho^2 sin(theta)/Xi^2 hold for ANY Delta_r(r), so the separated
    equations are the Kerr-de Sitter ones with this Delta_r.

    ``m`` and ``dm`` are callables of r (numpy arrays in, arrays out).
    Horizons are found numerically -- no closed form survives a mass function.
    """

    def __init__(self, m, dm, a: float = 0.0, lam: float = 0.02, M: float = 1.0):
        super().__init__(M, a, lam)
        self._m, self._dm = m, dm

    def delta_r(self, r):
        r = np.asarray(r, dtype=float)
        return ((r * r + self.a ** 2) * (1.0 - self.lam * r * r / 3.0)
                - 2.0 * self._m(r) * r)

    def d_delta_r(self, r):
        r = np.asarray(r, dtype=float)
        return (2.0 * r * (1.0 - self.lam * r * r / 3.0)
                - (r * r + self.a ** 2) * (2.0 * self.lam * r / 3.0)
                - 2.0 * self._dm(r) * r - 2.0 * self._m(r))

    def horizons(self):
        rmax = 3.0 * np.sqrt(3.0 / self.lam) if self.lam > 0 else 50.0
        rs = np.linspace(1e-4, rmax, 60001)
        d = self.delta_r(rs)
        out = []
        for i in np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1])):
            lo, hi = rs[i], rs[i + 1]
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if np.sign(self.delta_r(mid)) == np.sign(self.delta_r(lo)):
                    lo = mid
                else:
                    hi = mid
            out.append(0.5 * (lo + hi))
        names = {3: ("inner", "event", "cosmo"), 2: ("event", "cosmo")}
        return dict(zip(names.get(len(out), ()), out))
