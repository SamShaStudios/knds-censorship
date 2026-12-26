"""Kerr spacetime in horizon-penetrating Kerr-Schild Cartesian coordinates.

The Kerr-Schild form writes the metric as a flat background plus a rank-one
null correction,

    g_{mu nu} = eta_{mu nu} + f l_mu l_nu
    g^{mu nu} = eta^{mu nu} - f l^mu l^nu          (exact, because l is null)

with

    f    = 2 M r^3 / (r^4 + a^2 z^2)
    l_mu = ( 1, (r x + a y)/(r^2+a^2), (r y - a x)/(r^2+a^2), z/r )

and the oblate-spheroidal radius r defined implicitly by

    r^4 - (rho^2 - a^2) r^2 - a^2 z^2 = 0,     rho^2 = x^2 + y^2 + z^2

Why this form and not Boyer-Lindquist
-------------------------------------
Every metric component above is a smooth, finite function of position at the
event horizon.  Nothing diverges at r_+.  A ray or an infalling observer
crosses the horizon without the integrator noticing, and integration continues
into the interior on exactly the same code path -- which is the entire point of
this project.  Boyer-Lindquist coordinates, by contrast, have g_{rr} ~ 1/Delta
which blows up at r_+; that divergence is a coordinate artifact with no
physical content, but it is fatal to a numerical integrator, and it is why most
black hole renderers simply stop at the horizon.

The price is that r is no longer a coordinate but a function of (x, y, z), so
the derivatives below are messier.  That is a good trade: a one-time algebra
cost paid here, in exchange for the interior being reachable at all.

Geometry landmarks (M = 1)
--------------------------
* Outer / inner horizon:  r_pm = M +- sqrt(M^2 - a^2)
* Ergosphere:             r_E  = M + sqrt(M^2 - a^2 cos^2 theta),  cos theta = z/r
* Ring singularity:       r = 0 and z = 0, i.e. the circle x^2 + y^2 = a^2
* Extremal limit:         |a| -> M, where r_+ and r_- merge

Note that r = 0 is a *disk* (x^2 + y^2 <= a^2, z = 0) in these coordinates, not
a point, and only its rim is singular.  The interior of that disk is the throat
through to the r < 0 region.
"""

from __future__ import annotations

import numpy as np

from .base import Metric

#: Minkowski metric.  Numerically its own inverse, so one constant serves both
#: index positions.
ETA = np.diag([-1.0, 1.0, 1.0, 1.0])

#: Floor applied to r and to denominators near the coordinate origin.  r = 0 is
#: physically reachable here (it is the disk bounded by the ring), so these
#: guards must not mask a real trajectory; callers terminate on Sigma -> 0.
_EPS_R = 1e-12
_EPS_D = 1e-300


class KerrSchild(Metric):
    """Kerr black hole of mass M and spin a, in Kerr-Schild coordinates.

    Parameters
    ----------
    M : float
        Black hole mass.  Sets the length unit; leaving it at 1.0 means every
        distance in the simulation is quoted in gravitational radii.
    a : float
        Spin parameter ``a = J / M``.  A black hole requires ``|a| <= M``;
        beyond that the horizons vanish and the ring singularity is naked.
        That case is permitted but flagged -- being able to look at what cosmic
        censorship forbids is useful.
    """

    analytic_derivatives = True

    def __init__(self, M: float = 1.0, a: float = 0.0, Q: float = 0.0,
                 outgoing: bool = False):
        """``outgoing=True`` selects the RETARDED Kerr-Schild chart.

        Kerr-Schild form works with either principal null congruence. The
        default uses the INGOING one, which is regular on the ingoing branch of
        each horizon -- that is why a camera can fall through r_+ at all. It is
        NOT regular on the outgoing branch of r_-, which it reaches only as
        v -> infinity, and an outgoing observer's 4-velocity diverges there:
        |u| ~ 1/(r_- - r), measured up to 3.6e+06, which costs 2 log10(1/d)
        digits in g(u,u) and stops the rotating blue sheet dead at three
        decades.

        The retarded chart uses the other congruence, obtained by
        (t, phi) -> (-t, -phi), which in these Cartesian coordinates flips the
        radial part of l and the sense of its ``a`` cross-terms:

            l+ = (1,  (r x + a y)/S,  (r y - a x)/S,  z/r)
            l- = (1, (-r x + a y)/S, (-r y - a x)/S, -z/r)

        Both are null against eta by the same identity -- the cross terms
        cancel either way, leaving (r^2+a^2)(x^2+y^2), so
        l.l = (x^2+y^2)/S + z^2/r^2 - 1 = 0 -- so the closed-form inverse and
        every rank-one shortcut in this class hold unchanged.
        """
        if M <= 0.0:
            raise ValueError(f"mass must be positive, got M={M}")
        self.M = float(M)
        self.a = float(a)
        self.Q = float(Q)
        self.outgoing = bool(outgoing)
        #: Discriminant of the horizon quadratic. Negative means no horizon.
        self._disc = self.M ** 2 - self.a ** 2 - self.Q ** 2
        #: True when a^2 + Q^2 > M^2: no horizon, naked ring singularity.
        self.is_naked = self._disc < 0.0
        if self.Q == 0.0:
            self.name = (f"Kerr(M={self.M:g}, a={self.a:g}, "
                         f"a/M={self.a / self.M:.3f})")
        else:
            self.name = (f"Kerr-Newman(M={self.M:g}, a={self.a:g}, "
                         f"Q={self.Q:g})")

    # -------------------------------------------------------- the radius r

    # ------------------------------------------------------ mass function
    # Kerr-Schild writes g = eta + f l l with f = 2 m(r) r^3 / D, and for
    # Kerr-Newman m(r) = M - Q^2/(2r), which is why the numerator below reads
    # (2Mr - Q^2) r^2.  Isolating m(r) behind these two methods is what lets a
    # Newman-Janis rotation of any static f = 1 - 2m(r)/r reuse the whole
    # engine: the oblate radius, the rank-one collapse and the geodesic
    # right-hand side never see the difference.

    def _N(self, x, r):
        """Numerator of f, i.e. ``2 m(r) r^3``.

        Takes ``x`` as well as ``r`` so a dynamical mass function can read the
        time from it.  Every stationary subclass simply ignores ``x``.
        """
        return (2.0 * self.M * r - self.Q ** 2) * r * r

    def _dN_dr(self, x, r2, r):
        """``dN/dr``; r2 is r**2, already to hand at every call site."""
        return 6.0 * self.M * r2 - 2.0 * self.Q ** 2 * r

    #: True when ``_dN_dt`` can be nonzero.  Every stationary metric leaves this
    #: False and pays nothing; it exists so the fast path can skip the extra
    #: term entirely rather than adding a column of zeros a million times.
    time_dependent: bool = False

    def _dN_dt(self, x, r2, r):
        """``dN/dt`` -- zero for every stationary spacetime, which is all of
        them until a mass function is given a time argument.

        This is the ONE hook that makes the fast Kerr-Schild path capable of a
        dynamical spacetime.  ``f = N/D`` and ``D = r^4 + a^2 z^2`` carries no
        time, so the whole time dependence of the geometry is

            d_t f = (dN/dt) / D

        which is a single extra column in ``df``.  Overriding this (and setting
        ``time_dependent``) is all a dynamical metric has to do: the oblate
        radius, the rank-one collapse, the horizon-penetrating chart and the
        integrator are inherited unchanged.
        """
        return np.zeros_like(r)

    def radius(self, x: np.ndarray) -> np.ndarray:
        """Oblate-spheroidal Kerr-Schild radius r, positive root of

            r^4 - (rho^2 - a^2) r^2 - a^2 z^2 = 0

        The root is r^2 = 1/2 [ w + sqrt(w^2 + q) ] with w = rho^2 - a^2 and
        q = 4 a^2 z^2, but that expression must not be evaluated directly for
        both signs of w.

        Numerics, which here are physics
        --------------------------------
        For w > 0 the bracket adds two positives and is perfectly stable.  For
        **w < 0** it adds a negative to a nearly-equal positive, and the
        cancellation is catastrophic: at rho ~ 1e-3 it costs five significant
        digits, and by rho ~ 1e-6 the result collapses to exactly 0.0.

        The region w < 0 is precisely ``rho < a`` -- the Kerr interior, the
        throat, and the neighbourhood of the ring singularity.  So the naive
        form is accurate everywhere *except* the region this whole project
        exists to explore, and it fails there silently, returning r = 0 and a
        metric that promptly overflows.

        The fix is the conjugate form, algebraically identical:

            r^2 = q / ( 2 [ sqrt(w^2 + q) - w ] )

        whose denominator, for w < 0, is a sum of positives.  Each branch is
        evaluated where it is well conditioned.
        """
        xx, yy, zz = x[..., 1], x[..., 2], x[..., 3]
        a2 = self.a * self.a
        w = xx * xx + yy * yy + zz * zz - a2
        q = 4.0 * a2 * zz * zz
        root = np.sqrt(w * w + q)

        # Branch on the sign of w, evaluating each form only where it is stable.
        # Both are computed unconditionally (cheap, and keeps this vectorized),
        # with denominators floored so the unused branch cannot raise.
        r2_pos = 0.5 * (w + root)
        r2_neg = q / np.maximum(2.0 * (root - w), _EPS_D)
        r2 = np.where(w >= 0.0, r2_pos, r2_neg)

        # Analytically r2 >= 0; the clip only absorbs a -0.0 from rounding at
        # the exact centre, which would otherwise make sqrt() return nan.
        return np.sqrt(np.maximum(r2, 0.0))

    def equatorial_position(self, r: float) -> np.ndarray:
        """Cartesian point in the equatorial plane whose oblate radius is `r`.

        Kerr-Schild coordinates are *oblate spheroidal*, so in the equatorial
        plane (z = 0) the defining quartic reduces to

            x^2 + y^2 = r^2 + a^2

        Putting a point at radius r therefore means Cartesian
        ``x = sqrt(r^2 + a^2)``, not ``x = r``.  The gap is only a^2/2r, which
        looks negligible -- and is exactly large enough to matter.  For a = 0.5
        the horizon r_+ = 1.8660 sits at Cartesian x = 1.9319, so anything that
        places a "radius r_+" point at x = 1.8660 is really placing it well
        *inside* the horizon, where no circular orbit or static observer can
        exist.  The failure then looks like a physics impossibility rather than
        the coordinate slip it is.
        """
        return np.array([[0.0, float(np.sqrt(r * r + self.a * self.a)), 0.0, 0.0]])

    def grad_radius(self, x: np.ndarray) -> np.ndarray:
        """Analytic d r / d x^alpha, from implicit differentiation of the quartic.

            d_x r = x r^3 / D,   d_y r = y r^3 / D,   d_z r = z r (r^2+a^2) / D

        with D = r^4 + a^2 z^2.  For a = 0 these collapse to the expected x/r.
        """
        xx, yy, zz = x[..., 1], x[..., 2], x[..., 3]
        a2 = self.a * self.a
        r = self.radius(x)
        r_safe = np.maximum(r, _EPS_R)
        D = np.maximum(r ** 4 + a2 * zz * zz, _EPS_D)
        out = np.zeros(x.shape, dtype=np.float64)
        out[..., 1] = xx * r ** 3 / D
        out[..., 2] = yy * r ** 3 / D
        out[..., 3] = zz * r * (r_safe * r_safe + a2) / D
        return out

    def sigma(self, x: np.ndarray) -> np.ndarray:
        """Sigma = r^2 + a^2 cos^2(theta) = (r^4 + a^2 z^2) / r^2.

        The Kretschmann curvature invariant scales as Sigma^-3, so Sigma is the
        physically meaningful "distance to the singularity": it vanishes on the
        ring and nowhere else -- in particular, not on either horizon.
        """
        r = self.radius(x)
        z = x[..., 3]
        r_safe = np.maximum(r, _EPS_R)
        return (r ** 4 + self.a ** 2 * z * z) / (r_safe * r_safe)

    # ------------------------------------------- Kerr-Schild scalar/vector

    def _f_and_l(self, x: np.ndarray):
        """Return ``(f, l_lower, r)``, the Kerr-Schild scalar and null vector.

        ``l_lower`` is l_mu, whose time component is +1.  The contravariant
        l^mu differs only in the sign of that component, since eta raises it.
        """
        xx, yy, zz = x[..., 1], x[..., 2], x[..., 3]
        a, M = self.a, self.M
        r = self.radius(x)
        r_safe = np.maximum(r, _EPS_R)
        D = r ** 4 + a * a * zz * zz              # denominator of f
        D_safe = np.maximum(D, _EPS_D)
        S = r_safe * r_safe + a * a               # r^2 + a^2

        # Kerr-Newman: f = (2Mr - Q^2) r^2 / D. Charge enters only here, and
        # setting Q = 0 recovers Kerr exactly.
        f = self._N(x, r) / D_safe

        l = np.empty(x.shape, dtype=np.float64)
        l[..., 0] = 1.0
        if self.outgoing:                          # retarded congruence
            l[..., 1] = (-r * xx + a * yy) / S
            l[..., 2] = (-r * yy - a * xx) / S
            l[..., 3] = -zz / r_safe
        else:                                      # advanced (default)
            l[..., 1] = (r * xx + a * yy) / S
            l[..., 2] = (r * yy - a * xx) / S
            l[..., 3] = zz / r_safe
        return f, l, r

    def g(self, x: np.ndarray) -> np.ndarray:
        """Covariant metric in closed form: eta_{mu nu} + f l_mu l_nu."""
        f, l, _ = self._f_and_l(x)
        return ETA + f[..., None, None] * l[..., :, None] * l[..., None, :]

    def g_inv(self, x: np.ndarray) -> np.ndarray:
        """Inverse metric in closed form: eta^{mu nu} - f l^mu l^nu.

        Exact, not approximate.  Because l is null with respect to both eta and
        g, the rank-one correction inverts with nothing but a sign flip -- the
        would-be higher-order terms all carry a factor of l.l = 0.  No 4x4
        matrix inversion is ever performed, which matters when this is called
        on the order of 10^8 times in a single render.
        """
        f, l, _ = self._f_and_l(x)
        lu = l.copy()
        lu[..., 0] = -1.0                         # l^mu = eta^{mu nu} l_nu
        return ETA - f[..., None, None] * lu[..., :, None] * lu[..., None, :]

    # ----------------------------------------------- analytic derivatives

    def d_g_inv(self, x: np.ndarray) -> np.ndarray:
        """Analytic d_alpha g^{mu nu}, indexed ``[..., alpha, mu, nu]``.

        Differentiating g^{mu nu} = eta^{mu nu} - f l^mu l^nu,

            d_a g^{mu nu} = -(d_a f) l^mu l^nu
                            - f (d_a l^mu) l^nu - f l^mu (d_a l^nu)

        so all the work is in d_i f and d_i l^mu.  Both reduce to d_i r, which
        implicit differentiation of the defining quartic gives in closed form:

            d_x r = x r^3 / D,  d_y r = y r^3 / D,  d_z r = z r (r^2+a^2) / D

        with D = r^4 + a^2 z^2.  The metric is stationary, so d_t of everything
        vanishes and the alpha = 0 row is identically zero.

        Using these rather than finite differences drops the geodesic error
        floor by several orders of magnitude, and removes the step-size
        sensitivity that otherwise shows up just outside the horizon, where the
        metric varies fastest and a differencing stencil is least trustworthy.
        """
        xx, yy, zz = x[..., 1], x[..., 2], x[..., 3]
        a, M = self.a, self.M
        a2 = a * a

        r = self.radius(x)
        r_safe = np.maximum(r, _EPS_R)
        r2 = r_safe * r_safe
        D = r ** 4 + a2 * zz * zz
        D_safe = np.maximum(D, _EPS_D)
        S = r2 + a2                                   # r^2 + a^2

        Q2 = self.Q ** 2
        N = self._N(x, r)            # numerator of f
        f = N / D_safe

        # --- d_alpha r, by implicit differentiation of the quartic ---------
        dr = np.zeros(x.shape, dtype=np.float64)      # [..., alpha]
        dr[..., 1] = xx * r ** 3 / D_safe
        dr[..., 2] = yy * r ** 3 / D_safe
        dr[..., 3] = zz * r * S / D_safe

        # --- d_alpha f, quotient rule on N/D with N = 2Mr^3 - Q^2 r^2 ------
        dN_dr = self._dN_dr(x, r2, r)
        dD = 4.0 * r[..., None] ** 3 * dr
        dD[..., 3] += 2.0 * a2 * zz
        df = (dN_dr[..., None] * dr * D_safe[..., None]
              - N[..., None] * dD) / (D_safe * D_safe)[..., None]
        if self.time_dependent:
            # d_t f = (dN/dt)/D : the only place time enters.
            df[..., 0] += self._dN_dt(x, r2, r) / D_safe

        # --- d_alpha l^mu --------------------------------------------------
        # dl[..., alpha, mu].  l^0 = -1 is constant, so column 0 stays zero;
        # the spatial components are raised trivially by eta.
        dl = np.zeros(x.shape[:-1] + (4, 4), dtype=np.float64)
        dS = 2.0 * r[..., None] * dr                  # S = r^2 + a^2

        # Retarded chart: l is the advanced l with r -> -r. S and D are
        # even in r, so ONLY l and dl carry the sign. _f_and_l has always
        # branched here; these two derivative paths did not, which left
        # the integrator solving a different spacetime than g describes.
        _ls = -1.0 if self.outgoing else 1.0

        # l^1 = (s r x + a y) / S
        num_x = _ls * r * xx + a * yy
        dnum_x = _ls * dr * xx[..., None]
        dnum_x[..., 1] += _ls * r
        dnum_x[..., 2] += a
        dl[..., :, 1] = (dnum_x * S[..., None] - num_x[..., None] * dS) / (S * S)[..., None]

        # l^2 = (s r y - a x) / S
        num_y = _ls * r * yy - a * xx
        dnum_y = _ls * dr * yy[..., None]
        dnum_y[..., 1] -= a
        dnum_y[..., 2] += _ls * r
        dl[..., :, 2] = (dnum_y * S[..., None] - num_y[..., None] * dS) / (S * S)[..., None]

        # l^3 = s z / r
        dnum_z = -_ls * zz[..., None] * dr
        dnum_z[..., 3] += _ls * r
        dl[..., :, 3] = dnum_z / r2[..., None]

        # --- assemble ------------------------------------------------------
        _, l, _ = self._f_and_l(x)
        lu = l.copy()
        lu[..., 0] = -1.0

        ll = lu[..., None, :, None] * lu[..., None, None, :]       # [...,1,mu,nu]
        out = -df[..., :, None, None] * ll
        fb = f[..., None, None, None]
        out -= fb * (dl[..., :, :, None] * lu[..., None, None, :])
        out -= fb * (lu[..., None, :, None] * dl[..., :, None, :])
        return out

    def g_inv_and_d(self, x: np.ndarray):
        """Return ``(g^{mu nu}, d_alpha g^{mu nu})`` in a single pass.

        Calling :meth:`g_inv` and :meth:`d_g_inv` separately recomputes r, f,
        l and their denominators twice over.  The geodesic right-hand side
        needs both on every Runge-Kutta stage -- seven per step, tens of
        millions per rendered frame -- so sharing the work is the single
        cheapest speedup available, worth roughly a third of total render time
        for no change in results.
        """
        xx, yy, zz = x[..., 1], x[..., 2], x[..., 3]
        a, M = self.a, self.M
        a2 = a * a

        r = self.radius(x)
        r_safe = np.maximum(r, _EPS_R)
        r2 = r_safe * r_safe
        r3 = r * r2
        D = np.maximum(r2 * r2 + a2 * zz * zz, _EPS_D)
        S = r2 + a2

        Q2 = self.Q ** 2
        N = self._N(x, r)
        f = N / D

        # Null vector, contravariant (l^0 = -1 after eta raises l_0 = +1).
        # Retarded chart: l is the advanced l with r -> -r. S and D are
        # even in r, so ONLY l and dl carry the sign. _f_and_l has always
        # branched here; these two derivative paths did not, which left
        # the integrator solving a different spacetime than g describes.
        _ls = -1.0 if self.outgoing else 1.0
        lu = np.empty(x.shape, dtype=np.float64)
        lu[..., 0] = -1.0
        lu[..., 1] = (_ls * r * xx + a * yy) / S
        lu[..., 2] = (_ls * r * yy - a * xx) / S
        lu[..., 3] = _ls * zz / r_safe

        g_inv = ETA - f[..., None, None] * lu[..., :, None] * lu[..., None, :]

        # --- derivatives ---------------------------------------------------
        dr = np.zeros(x.shape, dtype=np.float64)
        dr[..., 1] = xx * r3 / D
        dr[..., 2] = yy * r3 / D
        dr[..., 3] = zz * r * S / D

        dN_dr = self._dN_dr(x, r2, r)
        dD = 4.0 * r3[..., None] * dr
        dD[..., 3] += 2.0 * a2 * zz
        df = (dN_dr[..., None] * dr * D[..., None]
              - N[..., None] * dD) / (D * D)[..., None]
        if self.time_dependent:
            # d_t f = (dN/dt)/D : the only place time enters.
            df[..., 0] += self._dN_dt(x, r2, r) / D

        dl = np.zeros(x.shape[:-1] + (4, 4), dtype=np.float64)
        dS = 2.0 * r[..., None] * dr
        S2 = (S * S)[..., None]

        num_x = _ls * r * xx + a * yy
        dnum_x = _ls * dr * xx[..., None]
        dnum_x[..., 1] += _ls * r
        dnum_x[..., 2] += a
        dl[..., :, 1] = (dnum_x * S[..., None] - num_x[..., None] * dS) / S2

        num_y = _ls * r * yy - a * xx
        dnum_y = _ls * dr * yy[..., None]
        dnum_y[..., 1] -= a
        dnum_y[..., 2] += _ls * r
        dl[..., :, 2] = (dnum_y * S[..., None] - num_y[..., None] * dS) / S2

        dnum_z = -_ls * zz[..., None] * dr
        dnum_z[..., 3] += _ls * r
        dl[..., :, 3] = dnum_z / r2[..., None]

        ll = lu[..., None, :, None] * lu[..., None, None, :]
        d_g_inv = -df[..., :, None, None] * ll
        fb = f[..., None, None, None]
        d_g_inv -= fb * (dl[..., :, :, None] * lu[..., None, None, :])
        d_g_inv -= fb * (lu[..., None, :, None] * dl[..., :, None, :])

        return g_inv, d_g_inv

    def geodesic_rhs(self, x: np.ndarray, p: np.ndarray):
        """Geodesic right-hand side, exploiting the rank-one Kerr-Schild form.

        The generic route builds g^{mu nu} and the full derivative tensor
        d_alpha g^{mu nu} -- arrays of shape (N,4,4) and (N,4,4,4) -- and then
        contracts them with p.  For a million rays that is 64 million doubles
        of temporary per Runge-Kutta stage, and the cost is memory bandwidth,
        not arithmetic.

        None of it is necessary.  Because the correction to flat space is
        rank one, ``g^{mu nu} = eta^{mu nu} - f l^mu l^nu``, every contraction
        collapses through the single scalar ``lp = l^mu p_mu``:

            dx^mu   = eta^{mu nu} p_nu - f l^mu lp

            d_a g^{ij} p_i p_j = -(d_a f) lp^2 - 2 f lp (d_a l^i) p_i
            dp_a    = -1/2 (d_a g^{ij}) p_i p_j
                    = 1/2 (d_a f) lp^2 + f lp (d_a l^i p_i)

        So the whole right-hand side needs only (N,4) arrays.  This is
        algebraically identical to the generic path -- it is checked against it
        in the tests -- and roughly an order of magnitude faster.

        Note ``d_a l^0 = 0`` because l^0 = -1 is constant, so the time column
        contributes nothing to ``d_a l^i p_i``.
        """
        xx, yy, zz = x[..., 1], x[..., 2], x[..., 3]
        a, M = self.a, self.M
        a2 = a * a

        r = self.radius(x)
        r_safe = np.maximum(r, _EPS_R)
        r2 = r_safe * r_safe
        r3 = r * r2
        D = np.maximum(r2 * r2 + a2 * zz * zz, _EPS_D)
        S = r2 + a2

        Q2 = self.Q ** 2
        N = self._N(x, r)
        f = N / D

        # Contravariant null vector l^mu (l^0 = -1).
        # Retarded chart: l is the advanced l with r -> -r (S and D are
        # even in r). Constructed inline here for speed, which is exactly
        # how it came to disagree with _f_and_l.
        _ls = -1.0 if self.outgoing else 1.0
        l0 = -1.0
        l1 = (_ls * r * xx + a * yy) / S
        l2 = (_ls * r * yy - a * xx) / S
        l3 = _ls * zz / r_safe

        lp = l0 * p[..., 0] + l1 * p[..., 1] + l2 * p[..., 2] + l3 * p[..., 3]

        # dx^mu = eta^{mu nu} p_nu - f l^mu lp
        dx = np.empty(x.shape, dtype=np.float64)
        f_lp = f * lp
        dx[..., 0] = -p[..., 0] - f_lp * l0
        dx[..., 1] = p[..., 1] - f_lp * l1
        dx[..., 2] = p[..., 2] - f_lp * l2
        dx[..., 3] = p[..., 3] - f_lp * l3

        # --- derivatives of r, f, and l ------------------------------------
        dr = np.empty(x.shape, dtype=np.float64)
        dr[..., 0] = 0.0
        dr[..., 1] = xx * r3 / D
        dr[..., 2] = yy * r3 / D
        dr[..., 3] = zz * r * S / D

        dN_dr = self._dN_dr(x, r2, r)
        dD = 4.0 * r3[..., None] * dr
        dD[..., 3] += 2.0 * a2 * zz
        df = (dN_dr[..., None] * dr * D[..., None]
              - N[..., None] * dD) / (D * D)[..., None]
        if self.time_dependent:
            # d_t f = (dN/dt)/D : the only place time enters.
            df[..., 0] += self._dN_dt(x, r2, r) / D

        # d_a l^i p_i, accumulated one spatial component at a time so the
        # (N,4,4) Jacobian is never allocated.
        dS = 2.0 * r[..., None] * dr
        S2 = (S * S)[..., None]
        Sc = S[..., None]

        num1 = _ls * r * xx + a * yy
        d1 = _ls * dr * xx[..., None]
        d1[..., 1] += _ls * r
        d1[..., 2] += a
        dl1 = (d1 * Sc - num1[..., None] * dS) / S2

        num2 = _ls * r * yy - a * xx
        d2 = _ls * dr * yy[..., None]
        d2[..., 1] -= a
        d2[..., 2] += _ls * r
        dl2 = (d2 * Sc - num2[..., None] * dS) / S2

        d3 = -_ls * zz[..., None] * dr
        d3[..., 3] += _ls * r
        dl3 = d3 / r2[..., None]

        dlp = (dl1 * p[..., 1, None] + dl2 * p[..., 2, None]
               + dl3 * p[..., 3, None])

        dp = 0.5 * df * (lp * lp)[..., None] + f_lp[..., None] * dlp
        return dx, dp

    def norm2(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        """g^{mu nu} p_mu p_nu, again via the rank-one collapse.

        Equals ``eta^{mu nu} p_mu p_nu - f lp^2``, needing no matrix.
        """
        xx, yy, zz = x[..., 1], x[..., 2], x[..., 3]
        a, M = self.a, self.M
        r = self.radius(x)
        r_safe = np.maximum(r, _EPS_R)
        r2 = r_safe * r_safe
        D = np.maximum(r2 * r2 + a * a * zz * zz, _EPS_D)
        S = r2 + a * a
        f = self._N(x, r) / D

        # Retarded chart: l is the advanced l with r -> -r.
        _ls = -1.0 if self.outgoing else 1.0
        lp = (-p[..., 0]
              + (_ls * r * xx + a * yy) / S * p[..., 1]
              + (_ls * r * yy - a * xx) / S * p[..., 2]
              + _ls * zz / r_safe * p[..., 3])
        flat = (-p[..., 0] ** 2 + p[..., 1] ** 2 + p[..., 2] ** 2 + p[..., 3] ** 2)
        return flat - f * lp * lp

    # ------------------------------------------------------------ geometry

    def horizon_radius(self) -> float:
        """Outer horizon r_+ = M + sqrt(M^2 - a^2 - Q^2); 0.0 if naked.

        Spin and charge enter the same way and compete for the same budget:
        a black hole requires a^2 + Q^2 <= M^2, so charging a hole up limits
        how fast it can spin and vice versa.
        """
        if self.is_naked:
            return 0.0
        return self.M + np.sqrt(self._disc)

    def inner_horizon_radius(self) -> float:
        """Inner (Cauchy) horizon r_- = M - sqrt(M^2 - a^2); 0.0 if naked.

        This is where classical predictability ends.  The equations offer a
        smooth continuation through it, but the surface is unstable to mass
        inflation, so that continuation is not believed to describe a real
        black hole.  The engine will happily integrate through anyway -- seeing
        what it looks like is worth doing -- while labelling the region as
        extrapolation past the theory's domain of validity rather than
        prediction.
        """
        if self.is_naked:
            return 0.0
        return self.M - np.sqrt(self._disc)

    def ergosphere_radius(self, cos_theta):
        """Static limit r_E = M + sqrt(M^2 - a^2 cos^2 theta).

        Between r_+ and r_E lies the ergosphere, where remaining static is
        impossible: frame dragging makes co-rotation compulsory for every
        timelike worldline, however powerful the engine fighting it.
        """
        c2 = np.asarray(cos_theta, dtype=np.float64) ** 2
        return self.M + np.sqrt(
            np.maximum(self.M ** 2 - self.Q ** 2 - self.a ** 2 * c2, 0.0))

    def is_singular(self, x: np.ndarray, tol: float = 1e-3) -> np.ndarray:
        """Proximity to the *ring* singularity, tested through Sigma -> 0.

        Uses the curvature invariant's argument rather than r alone, because
        r = 0 is a disk in these coordinates and only its rim diverges.  For
        a = 0 this reduces correctly to r < tol.
        """
        return self.sigma(x) < tol * tol

    # ------------------------------------------------- analytic references
    # Closed-form results the validation suite checks the integrator against.
    # Keeping them next to the metric makes it obvious the moment a code change
    # breaks an answer that has been known since 1972.

    def surface_gravity(self, outer: bool = True) -> float:
        """kappa_pm = (r_pm - r_mp) / (2 (r_pm^2 + a^2)).

        Reduces to (r_pm - r_mp)/(2 r_pm^2) for Reissner-Nordstrom (a = 0) and
        to 1/(4M) for Schwarzschild.
        """
        if self.is_naked:
            return 0.0
        rp, rm = self.horizon_radius(), self.inner_horizon_radius()
        r = rp if outer else rm
        return float((rp - rm) / (2.0 * (r * r + self.a ** 2))) * (1.0 if outer else -1.0)

    def isco_radius(self, prograde: bool = True) -> float:
        """Innermost stable circular orbit (Bardeen, Press & Teukolsky 1972).

        This closed form is for **uncharged** Kerr and is not valid when
        Q != 0; it raises rather than returning a plausible wrong number, since
        the engine can locate the ISCO from the dynamics instead.

        6M at a = 0; shrinks toward M for prograde orbits around an extremal
        hole and grows toward 9M for retrograde ones.  Quoted in Boyer-Lindquist
        r, which is the convention every reference uses for this number.
        """
        if self.Q != 0.0:
            raise ValueError(
                "the Bardeen-Press-Teukolsky ISCO formula assumes Q = 0; for "
                "Kerr-Newman use bhsim.geodesics.orbits.isco_radius, which "
                "finds it from the dynamics"
            )
        M, chi = self.M, abs(self.a) / self.M
        z1 = 1.0 + (1.0 - chi ** 2) ** (1.0 / 3.0) * (
            (1.0 + chi) ** (1.0 / 3.0) + (1.0 - chi) ** (1.0 / 3.0)
        )
        z2 = np.sqrt(3.0 * chi ** 2 + z1 * z1)
        sign = -1.0 if prograde else 1.0
        return float(M * (3.0 + z2 + sign * np.sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2))))

    def photon_orbit_radius(self, prograde: bool = True) -> float:
        """Equatorial circular photon orbit (Bardeen 1972).

            r_ph = 2M { 1 + cos[ (2/3) arccos( -+ a/M ) ] }

        Reduces to the familiar 3M photon sphere at a = 0.  Uncharged only,
        for the same reason as :meth:`isco_radius`.
        """
        if self.Q != 0.0:
            raise ValueError(
                "the Bardeen photon-orbit formula assumes Q = 0; for "
                "Kerr-Newman use bhsim.geodesics.orbits.photon_circular_orbit"
            )
        s = -1.0 if prograde else 1.0
        return float(2.0 * self.M * (1.0 + np.cos((2.0 / 3.0) * np.arccos(s * self.a / self.M))))


class Schwarzschild(KerrSchild):
    """Non-rotating black hole: Kerr at a = 0, in ingoing Kerr-Schild form.

    A distinct class purely for legibility in scripts and reports -- it is the
    same code path.  Here the metric reads g_{mu nu} = eta_{mu nu} + (2M/r)
    l_mu l_nu with l_mu = (1, x/r, y/r, z/r), which is perfectly regular at
    r = 2M, unlike the textbook Schwarzschild chart.
    """

    def __init__(self, M: float = 1.0):
        super().__init__(M=M, a=0.0)
        self.name = f"Schwarzschild(M={self.M:g})"
