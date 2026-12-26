"""Simpson-Visser: one parameter from black hole to traversable wormhole.

    ds^2 = -f dv^2 + 2 dv dr + R(r)^2 dOmega^2
    R(r) = sqrt(r^2 + a^2),      f(R) = 1 - 2M/R,      r in (-inf, +inf)

The radial coordinate runs over the whole real line.  ``r = 0`` is not a centre
but a *throat*: the areal radius R reaches its minimum value ``a`` there and
grows again on the far side.  There is no singularity anywhere, and no centre
to have one at.

Why this needs its own chart
----------------------------
Every other metric in this package is written in Kerr-Schild form,
``g = eta + F l l``, which is regular across horizons and made the whole
spherical family a dozen lines each.  Simpson-Visser cannot use it, and the
reason is geometric rather than technical: that form inherits flat space's
angular part, so the areal radius is forced to equal the Cartesian radius.  A
wormhole throat is *defined* by the areal radius having a positive minimum.
The two are incompatible.

So this uses ingoing Eddington-Finkelstein coordinates instead, where the
metric is regular both at the horizon (f = 0) and at the throat (r = 0), which
are the two places worth integrating through.  The inverse metric is
particularly clean -- the (v, r) block of the metric has determinant -1, so

    g^vv = 0,   g^vr = 1,   g^rr = f,   g^{theta theta} = 1/R^2

with no division by f anywhere.

The three regimes
-----------------
Varying ``a`` at fixed M walks continuously through three different objects:

*  ``a < 2M``   a regular black hole -- horizons at R = 2M, i.e.
                r = +- sqrt(4M^2 - a^2), with a bounce through the throat
                instead of a singularity.
*  ``a = 2M``   a one-way wormhole: the horizon has shrunk onto the throat
                itself, which becomes a null surface.
*  ``a > 2M``   a two-way traversable wormhole, horizonless, that you could
                in principle fly through and come back.

Photon spheres follow an equally clean rule.  Since the effective potential
for null geodesics is ``L^2 f(R)/R^2``, its extrema in r satisfy either
``dR/dr = 0`` -- the throat, always present -- or the Schwarzschild condition
``R = 3M``.  So there is a photon sphere at ``r = +- sqrt(9M^2 - a^2)`` while
``a < 3M``, and one at the throat always.

Equatorial reduction
--------------------
Everything here works in the equatorial plane.  That is not a simplification
of convenience: spherical symmetry makes ``theta = pi/2, p_theta = 0`` an
exactly preserved subspace, so an equatorial geodesic stays equatorial for
ever, and the throat crossing, the photon spheres and the horizon structure
all live there.

Where this chart stops being trustworthy
----------------------------------------
Ingoing Eddington-Finkelstein coordinates are regular on the *future* horizon
and on the throat.  They are **not** regular on a past (white-hole) horizon.

For ``a > 2M`` there is no horizon at all, so nothing is at stake: a photon
crossing the throat and emerging at r < 0 is doing exactly what it appears to
be doing, and that result stands on its own.

For ``a < 2M`` there is a horizon, and integration will happily continue past
``r = -r_h`` without anything failing numerically -- the metric components stay
finite there and the Hamiltonian is conserved to 1e-13.  That is precisely the
trap.  A geodesic being valid *for the metric as written* does not establish
that the chart still covers the physical spacetime, and deciding what lies
beyond that surface requires the maximal analytic extension, which is not done
here.  So :meth:`chart_is_trustworthy` marks the boundary, and results past it
are reported as chart-limited rather than quoted as physics.

This is the same class of mistake as using Boyer-Lindquist coordinates at the
horizon, with the failure mode inverted: there the coordinates blow up and the
error announces itself, here they stay finite and it does not.
"""

from __future__ import annotations

import numpy as np


class SimpsonVisser:
    """Simpson-Visser black-bounce spacetime, equatorial sector.

    Parameters
    ----------
    M : float
        Mass.
    a : float
        Throat scale, the minimum areal radius.  ``a = 0`` recovers
        Schwarzschild exactly.
    """

    def __init__(self, M: float = 1.0, a: float = 1.0):
        self.M = float(M)
        self.a = float(a)
        self.name = f"Simpson-Visser(M={self.M:g}, a={self.a:g})"

    # ------------------------------------------------------------- geometry

    def R(self, r):
        """Areal radius sqrt(r^2 + a^2). Smooth through the throat at r = 0."""
        r = np.asarray(r, dtype=np.float64)
        return np.sqrt(r * r + self.a * self.a)

    def dR_dr(self, r):
        r = np.asarray(r, dtype=np.float64)
        return r / self.R(r)

    def f(self, r):
        """Metric function, as a function of the *radial coordinate* r.

        The floor on R only matters in the degenerate case a = 0, where the
        throat closes up and the geometry is plain Schwarzschild with a genuine
        centre at r = 0.
        """
        return 1.0 - 2.0 * self.M / np.maximum(self.R(r), 1e-300)

    def df_dr(self, r):
        """df/dr = f'(R) dR/dr = (2M/R^2)(r/R)."""
        R = self.R(r)
        return 2.0 * self.M * np.asarray(r, dtype=np.float64) / (R ** 3)

    @property
    def regime(self) -> str:
        """Which of the three objects this parameter choice describes."""
        if self.a < 2.0 * self.M:
            return "regular black hole"
        if np.isclose(self.a, 2.0 * self.M):
            return "one-way wormhole (horizon on the throat)"
        return "traversable wormhole"

    def horizons(self):
        """Horizon radial coordinates, where f = 0 i.e. R = 2M.

        Two symmetric roots while a < 2M, degenerating onto the throat at
        a = 2M and vanishing above it.
        """
        d = 4.0 * self.M ** 2 - self.a ** 2
        if d < 0.0:
            return []
        if np.isclose(d, 0.0):
            return [0.0]
        s = np.sqrt(d)
        return [-s, s]

    def photon_spheres(self):
        """Radial coordinates of circular null orbits.

        Extrema of the effective potential f(R)/R^2 require either dR/dr = 0
        (the throat, r = 0, always) or R = 3M (the Schwarzschild condition,
        present only while a < 3M).
        """
        out = [0.0]
        d = 9.0 * self.M ** 2 - self.a ** 2
        if d > 0.0:
            s = np.sqrt(d)
            out += [-s, s]
        return sorted(out)

    def chart_is_trustworthy(self, r) -> np.ndarray:
        """Whether the ingoing chart still covers the spacetime at `r`.

        True everywhere when there is no horizon.  When there is one, true down
        to ``r = -r_h``: beyond that the ingoing chart is crossing what would be
        a past horizon in the maximal extension, and although the integration
        proceeds without complaint, the region it reports is not established.
        """
        r = np.asarray(r, dtype=np.float64)
        h = self.horizons()
        if not h:
            return np.ones(r.shape, dtype=bool)
        return r > min(h)

    def critical_impact_parameter(self, span=8.0, n=200001) -> float:
        """b = L/E at the peak of the effective potential.

        Photons below it cross the barrier -- through the throat and into the
        other region for a traversable wormhole, through the horizon for a
        black hole.  Above it they turn around.  For a < 3M the peak sits at
        the R = 3M photon sphere and this is 3*sqrt(3) M exactly, independent
        of the throat scale; above a = 3M the peak moves onto the throat itself
        and the value departs from the Schwarzschild one.
        """
        rs = np.linspace(-span, span, n)
        return float(1.0 / np.sqrt(np.max(self.effective_potential(rs, L=1.0))))

    def effective_potential(self, r, L=1.0):
        """V(r) = L^2 f(R)/R^2, from (dr/dl)^2 = E^2 - V(r).

        Derived by eliminating p_r between the null condition and
        dr/dl = p_v + f p_r; no approximation.
        """
        R = self.R(r)
        return (L * L) * self.f(r) / (R * R)

    # ------------------------------------------------------- geodesic system

    def rhs(self, y):
        """Right-hand side for equatorial geodesics.

        State ``y = (v, r, phi, p_v, p_r, p_phi)``.  With

            H = 1/2 ( 2 p_v p_r + f p_r^2 + p_phi^2 / R^2 )

        the equations are

            dv/dl   = p_r
            dr/dl   = p_v + f p_r
            dphi/dl = p_phi / R^2
            dp_v/dl = 0                        (v is cyclic: energy)
            dp_phi/dl = 0                      (phi is cyclic: ang. momentum)
            dp_r/dl = -1/2 ( f'(r) p_r^2 - 2 p_phi^2 R'(r) / R^3 )

        p_v and p_phi being exactly conserved is again not enforced -- their
        drift is the integration's own error estimate.
        """
        v, r, phi, p_v, p_r, p_phi = y
        R = self.R(r)
        f = self.f(r)
        out = np.zeros_like(y)
        out[0] = p_r
        out[1] = p_v + f * p_r
        out[2] = p_phi / (R * R)
        out[3] = 0.0
        out[4] = -0.5 * (self.df_dr(r) * p_r * p_r
                         - 2.0 * p_phi * p_phi * self.dR_dr(r) / (R ** 3))
        out[5] = 0.0
        return out

    def hamiltonian(self, y):
        """H, which is 0 for photons and -1/2 for unit-mass particles."""
        _, r, _, p_v, p_r, p_phi = y
        R = self.R(r)
        return 0.5 * (2.0 * p_v * p_r + self.f(r) * p_r ** 2 + p_phi ** 2 / (R * R))

    def null_initial(self, r0, E=1.0, L=1.0, ingoing=True):
        """A photon state at radial coordinate `r0` with the given E and L.

        Solves the null condition ``f p_r^2 - 2 E p_r + L^2/R^2 = 0`` for the
        radial momentum, picking the ingoing or outgoing root.  Where f -> 0
        the quadratic degenerates to linear; that branch is handled explicitly
        rather than dividing by zero, exactly as at the Kerr horizon.
        """
        R = self.R(r0)
        f = self.f(r0)
        A, B, C = f, -2.0 * E, (L * L) / (R * R)
        if abs(A) < 1e-13:
            roots = [-C / B]
        else:
            disc = B * B - 4.0 * A * C
            if disc < 0.0:
                raise ValueError(
                    f"no null geodesic at r={r0} with E={E}, L={L}: the "
                    f"angular momentum exceeds what the potential allows there"
                )
            s = np.sqrt(disc)
            roots = [(-B + s) / (2.0 * A), (-B - s) / (2.0 * A)]

        best = None
        for p_r in roots:
            drdl = -E + f * p_r          # p_v = -E
            if (drdl < 0.0) == ingoing:
                best = p_r
                break
        if best is None:
            best = roots[0]
        return np.array([0.0, float(r0), 0.0, -E, float(best), L])

    def integrate(self, y0, h=1e-3, n_steps=200000, r_stop=60.0,
                  record_every=20):
        """RK4 integration, stopping when |r| leaves the region of interest.

        Returns ``(trail, y, steps, drift)`` where ``trail`` samples the path
        and ``drift`` is the largest |H - H_0| along it.
        """
        y = np.array(y0, dtype=np.float64)
        H0 = self.hamiltonian(y)
        trail = [y.copy()]
        drift = 0.0
        for i in range(n_steps):
            k1 = self.rhs(y)
            k2 = self.rhs(y + 0.5 * h * k1)
            k3 = self.rhs(y + 0.5 * h * k2)
            k4 = self.rhs(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            if i % record_every == 0:
                trail.append(y.copy())
                drift = max(drift, abs(self.hamiltonian(y) - H0))
            if abs(y[1]) > r_stop:
                break
        trail.append(y.copy())
        return np.array(trail), y, i + 1, drift
