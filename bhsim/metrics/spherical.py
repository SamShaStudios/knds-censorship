"""Static spherically symmetric spacetimes, in horizon-penetrating form.

Every metric here is a black hole (or a regular substitute for one) whose
static-chart line element takes the form

    ds^2 = -f(r) dt^2 + dr^2/f(r) + r^2 dOmega^2

Written that way, all of them share Schwarzschild's fatal defect: g_rr = 1/f
diverges wherever f(r) = 0, which is exactly the horizon.  A metric in that
chart cannot be integrated through its own horizon, so the interior -- the
whole point of these models -- is unreachable.

The uniform fix
---------------
For any such f, the Kerr-Schild form is

    g_{mu nu} = eta_{mu nu} + F(r) l_mu l_nu,    F(r) = 1 - f(r)
    l_mu = (1, x/r, y/r, z/r)

which is immediate to verify: g_tt = -1 + (1 - f) = -f, as required.  And it is
regular where f vanishes, because F = 1 there -- finite, not infinite.  The
divergence in the static chart was never in the geometry; it was in the
coordinates.

That single observation is what makes this module short.  One base class holds
the geometry, the geodesic right-hand side, the analytic derivatives and the
horizon finder; a new spacetime supplies only f(r) and f'(r) and inherits
everything else.  Adding Reissner-Nordstrom or a regular black hole is then a
dozen lines rather than a project, and each arrives already able to integrate
through its own horizon.

What these are for
------------------
Kerr geodesics are completely integrable -- Carter (1968) -- so a numerical
integrator cannot discover anything about Kerr that is not already available in
closed form.  These metrics are different.  They are phenomenological models of
what might replace a singularity, and their observational signatures are not
all known analytically.  That is where a correct integrator stops being a
demonstration and starts being an instrument.
"""

from __future__ import annotations

import numpy as np

from .base import Metric

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])

_EPS_R = 1e-12


class SphericalKerrSchild(Metric):
    """Base class for a static spherically symmetric metric, in Kerr-Schild form.

    Subclasses implement :meth:`f` and :meth:`df_dr`.  Everything else --
    metric, inverse, analytic derivatives, the fast rank-one geodesic
    right-hand side, horizon location -- follows from those two functions.

    The rank-one structure is the same one Kerr-Schild Kerr has, so the same
    collapse applies: with ``lp = l^a p_a`` every contraction reduces to (N,4)
    arithmetic and no (4,4,4) tensor is ever built.
    """

    #: Subclasses set this so reports can say which spacetime produced a number.
    name = "spherical"

    analytic_derivatives = True

    def f(self, r: np.ndarray) -> np.ndarray:
        """Metric function f(r); the horizon is where this vanishes."""
        raise NotImplementedError

    def df_dr(self, r: np.ndarray) -> np.ndarray:
        """df/dr, analytically."""
        raise NotImplementedError

    # ------------------------------------------------------------- geometry

    def radius(self, x: np.ndarray) -> np.ndarray:
        """Areal radius.  For these charts it is plain Euclidean distance."""
        return np.sqrt(np.sum(x[..., 1:] ** 2, axis=-1))

    def grad_radius(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros(x.shape, dtype=np.float64)
        r = np.maximum(self.radius(x), _EPS_R)
        out[..., 1:] = x[..., 1:] / r[..., None]
        return out

    def _F_and_l(self, x: np.ndarray):
        """Return ``(F, l_contravariant, r)`` with l^0 = -1."""
        r = self.radius(x)
        rs = np.maximum(r, _EPS_R)
        F = 1.0 - self.f(rs)
        lu = np.empty(x.shape, dtype=np.float64)
        lu[..., 0] = -1.0
        lu[..., 1:] = x[..., 1:] / rs[..., None]
        return F, lu, r

    def g(self, x: np.ndarray) -> np.ndarray:
        F, lu, _ = self._F_and_l(x)
        lcov = lu.copy()
        lcov[..., 0] = 1.0
        return ETA + F[..., None, None] * lcov[..., :, None] * lcov[..., None, :]

    def g_inv(self, x: np.ndarray) -> np.ndarray:
        F, lu, _ = self._F_and_l(x)
        return ETA - F[..., None, None] * lu[..., :, None] * lu[..., None, :]

    # ---------------------------------------------------------- derivatives

    def _dF_and_dl(self, x: np.ndarray):
        """Return ``(dF, dl, F, lu, r)``; dF is (...,4), dl is (...,4,4)."""
        r = self.radius(x)
        rs = np.maximum(r, _EPS_R)
        F = 1.0 - self.f(rs)

        # d_a r = x_a / r  (time component zero: these metrics are static)
        dr = np.zeros(x.shape, dtype=np.float64)
        dr[..., 1:] = x[..., 1:] / rs[..., None]

        dF = -self.df_dr(rs)[..., None] * dr

        # l^i = x^i / r  =>  d_a l^i = delta_a^i / r - x^i x_a / r^3
        dl = np.zeros(x.shape[:-1] + (4, 4), dtype=np.float64)
        inv_r = (1.0 / rs)[..., None, None]
        eye3 = np.eye(3)
        dl[..., 1:, 1:] = eye3 * inv_r - (
            x[..., None, 1:] * x[..., 1:, None] / (rs ** 3)[..., None, None]
        )
        lu = np.empty(x.shape, dtype=np.float64)
        lu[..., 0] = -1.0
        lu[..., 1:] = x[..., 1:] / rs[..., None]
        return dF, dl, F, lu, r

    def d_g_inv(self, x: np.ndarray) -> np.ndarray:
        dF, dl, F, lu, _ = self._dF_and_dl(x)
        ll = lu[..., None, :, None] * lu[..., None, None, :]
        out = -dF[..., :, None, None] * ll
        Fb = F[..., None, None, None]
        out -= Fb * (dl[..., :, :, None] * lu[..., None, None, :])
        out -= Fb * (lu[..., None, :, None] * dl[..., :, None, :])
        return out

    def geodesic_rhs(self, x: np.ndarray, p: np.ndarray):
        """Rank-one collapsed right-hand side, as for Kerr.

        dx^a = eta^{ab} p_b - F l^a lp
        dp_a = 1/2 (d_a F) lp^2 + F lp (d_a l^i p_i)
        """
        dF, dl, F, lu, _ = self._dF_and_dl(x)
        lp = (lu[..., 0] * p[..., 0] + lu[..., 1] * p[..., 1]
              + lu[..., 2] * p[..., 2] + lu[..., 3] * p[..., 3])

        dx = np.empty(x.shape, dtype=np.float64)
        F_lp = F * lp
        dx[..., 0] = -p[..., 0] - F_lp * lu[..., 0]
        dx[..., 1:] = p[..., 1:] - F_lp[..., None] * lu[..., 1:]

        dlp = np.einsum("...ai,...i->...a", dl, p)
        dp = 0.5 * dF * (lp * lp)[..., None] + F_lp[..., None] * dlp
        return dx, dp

    def norm2(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        F, lu, _ = self._F_and_l(x)
        lp = np.einsum("...i,...i->...", lu, p)
        flat = -p[..., 0] ** 2 + np.sum(p[..., 1:] ** 2, axis=-1)
        return flat - F * lp * lp

    # ------------------------------------------------------------- horizons

    def horizons(self, r_max: float = 50.0, n: int = 20000) -> list[float]:
        """All radii where f(r) = 0.

        Deliberately numerical rather than closed-form: a regular black hole
        may have two horizons, one (extremal), or none at all depending on its
        parameters, and which case holds is exactly what is interesting about
        it.  This finds whichever is true without the caller knowing in advance.

        Near extremality a plain sign-change scan is not enough.  The two roots
        pinch together as the parameter approaches its critical value, and once
        the negative-f region is narrower than the grid spacing the scan steps
        straight over it and reports a horizonless spacetime that in fact has
        two horizons.  Since the near-extremal regime is precisely where the
        interesting physics sits -- it is where the surface gravities converge
        and Cauchy-horizon stability is contested -- the scan is backed up by an
        explicit search for the minimum of f, which cannot miss a narrow dip.
        """
        rs = np.linspace(1e-6, r_max, n)
        fv = np.asarray(self.f(rs), dtype=np.float64)
        fv = np.where(np.isfinite(fv), fv, np.inf)

        def bisect(lo, hi):
            """Root in [lo, hi], or None if the interval does not bracket one."""
            f_lo = float(self.f(np.array([lo]))[0])
            f_hi = float(self.f(np.array([hi]))[0])
            if f_lo * f_hi > 0.0:
                return None
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                f_mid = float(self.f(np.array([mid]))[0])
                if f_lo * f_mid <= 0.0:
                    hi = mid
                else:
                    lo, f_lo = mid, f_mid
            return 0.5 * (lo + hi)

        def refine_extremum(i0, want_min):
            """Golden-section refine the extremum near grid index i0."""
            a = rs[max(i0 - 2, 0)]
            b = rs[min(i0 + 2, n - 1)]
            invphi = (np.sqrt(5.0) - 1.0) / 2.0
            c, d = b - invphi * (b - a), a + invphi * (b - a)
            fc = float(self.f(np.array([c]))[0])
            fd = float(self.f(np.array([d]))[0])
            for _ in range(200):
                better = (fc < fd) if want_min else (fc > fd)
                if better:
                    b, d, fd = d, c, fc
                    c = b - invphi * (b - a)
                    fc = float(self.f(np.array([c]))[0])
                else:
                    a, c, fc = c, d, fd
                    d = a + invphi * (b - a)
                    fd = float(self.f(np.array([d]))[0])
                if abs(b - a) < 1e-14:
                    break
            r_e = 0.5 * (a + b)
            return r_e, float(self.f(np.array([r_e]))[0])

        brackets = [(rs[i], rs[i + 1])
                    for i in np.flatnonzero(np.sign(fv[:-1]) * np.sign(fv[1:]) < 0)]

        if not brackets:
            # No sign change on the grid.  Two ways that can still hide a pair
            # of roots, and which one applies depends on the spacetime:
            #
            #   * asymptotically flat (RN, Hayward): f -> 1 at both ends and
            #     dips *down* through zero in the middle, so refine the minimum;
            #   * de Sitter: f -> -inf at both small and large r and arches *up*
            #     through zero in the middle, so refine the maximum.
            #
            # Checking only the minimum, as an earlier version did, invents two
            # spurious roots for every de Sitter spacetime with no horizons --
            # it bisects intervals that never bracketed anything.
            extremum = None
            i_min, i_max = int(np.argmin(fv)), int(np.argmax(fv))
            r_lo, f_lo_end = rs[0], float(fv[0])
            if f_lo_end > 0.0:
                extremum = refine_extremum(i_min, want_min=True)
                straddles = extremum[1] < 0.0
            else:
                extremum = refine_extremum(i_max, want_min=False)
                straddles = extremum[1] > 0.0

            r_e, f_e = extremum
            if straddles:
                brackets = [(rs[0], r_e), (r_e, rs[-1])]
            elif abs(f_e) < 1e-12:
                return [r_e]                       # exactly extremal
            else:
                return []                          # genuinely horizonless

        roots = [bisect(lo, hi) for lo, hi in brackets]
        return sorted(r for r in roots if r is not None)

    def horizon_radius(self) -> float:
        """Outer horizon, or 0.0 if the spacetime has none (horizonless)."""
        h = self.horizons()
        return float(max(h)) if h else 0.0

    def inner_horizon_radius(self) -> float:
        """Inner (Cauchy) horizon, or 0.0 if there is only one horizon."""
        h = self.horizons()
        return float(min(h)) if len(h) >= 2 else 0.0

    def surface_gravity(self, r_h: float) -> float:
        """kappa = f'(r_h) / 2 at a horizon.

        Its value at the *inner* horizon sets the exponential rate of the
        blueshift that drives mass inflation, so the ratio between the two
        horizons' surface gravities is the quantity that governs whether the
        Cauchy horizon survives.
        """
        return float(0.5 * self.df_dr(np.array([r_h]))[0])

    def is_singular(self, x: np.ndarray, tol: float = 1e-3) -> np.ndarray:
        """Curvature singularity test.

        Regular black holes override this to report no singularity at all,
        which is their entire reason for existing.
        """
        return self.radius(x) < tol


# ==========================================================================
# Concrete spacetimes
# ==========================================================================

class ReissnerNordstrom(SphericalKerrSchild):
    """Charged, non-rotating black hole.

        f(r) = 1 - 2M/r + Q^2/r^2

    Included because it is the simplest spacetime with an *inner* horizon, and
    therefore the simplest place to study the Cauchy-horizon physics that makes
    Kerr's interior interesting -- without Kerr's rotation complicating every
    expression.  Horizons at r_pm = M +- sqrt(M^2 - Q^2), exactly mirroring
    Kerr's r_pm = M +- sqrt(M^2 - a^2).

    Still singular at r = 0: charge moves the horizons but does not cure the
    centre.
    """

    def __init__(self, M: float = 1.0, Q: float = 0.5):
        self.M, self.Q = float(M), float(Q)
        self.name = f"Reissner-Nordstrom(M={self.M:g}, Q={self.Q:g})"

    def f(self, r):
        return 1.0 - 2.0 * self.M / r + self.Q ** 2 / (r * r)

    def df_dr(self, r):
        return 2.0 * self.M / (r * r) - 2.0 * self.Q ** 2 / (r ** 3)

    def horizons_analytic(self):
        d = self.M ** 2 - self.Q ** 2
        if d < 0:
            return []
        s = np.sqrt(d)
        return sorted({self.M - s, self.M + s})


class Hayward(SphericalKerrSchild):
    """Regular black hole with a de Sitter core (Hayward 2006).

        f(r) = 1 - 2 M r^2 / (r^3 + 2 M l^2)

    There is no singularity.  As r -> 0 the metric function behaves as
    1 - r^2/l^2, which is de Sitter: the curvature approaches a finite maximum
    set by the length scale l rather than diverging.  The idea is that whatever
    quantum gravity does to a collapsing core, it plausibly caps the curvature,
    and l is where that happens.

    For small enough l there are two horizons, as in Reissner-Nordstrom.  Above
    a critical l they merge and then vanish, leaving a horizonless compact
    object -- a transition this engine can simply be pointed at.

    Large r recovers Schwarzschild: f -> 1 - 2M/r, at order (l/r)^2.
    

    Sourced by a magnetic monopole in NONLINEAR electrodynamics, which
    matters for anything about light: photons of that field do not follow
    null geodesics of this metric, they follow an effective metric whose
    angular sector is rescaled (see :mod:`bhsim.metrics.ned`).  Every
    shadow, photon sphere and lensing number computed for this class
    elsewhere in the package is the *minimally coupled test photon*
    answer, which is a legitimate reading and the common one, but it is
    a choice.  The two differ by 0.3-11% in shadow angle depending on the
    core scale, and the difference is measured in the validation suite.
    """

    def __init__(self, M: float = 1.0, ell: float = 0.5):
        self.M, self.ell = float(M), float(ell)
        self.name = f"Hayward(M={self.M:g}, l={self.ell:g})"

    def f(self, r):
        r3 = r ** 3
        return 1.0 - 2.0 * self.M * r * r / (r3 + 2.0 * self.M * self.ell ** 2)

    def df_dr(self, r):
        M, l2 = self.M, self.ell ** 2
        D = r ** 3 + 2.0 * M * l2
        # d/dr [ 2 M r^2 / D ] = 2M (2r D - r^2 * 3r^2) / D^2
        return -(2.0 * M * (2.0 * r * D - 3.0 * r ** 4)) / (D * D)

    def is_singular(self, x, tol=1e-3):
        """Never.  The core is regular -- that is the whole point."""
        return np.zeros(x.shape[:-1], dtype=bool)


class Bardeen(SphericalKerrSchild):
    """The original regular black hole (Bardeen 1968).

        f(r) = 1 - 2 M r^2 / (r^2 + q^2)^{3/2}

    Later understood as the field of a nonlinear-electrodynamic magnetic
    monopole rather than an ad hoc construction.  Like Hayward it has a de
    Sitter core and no singularity, but it approaches Schwarzschild more slowly
    at large r, which gives the two models measurably different shadows at the
    same core scale -- a difference an instrument like this can quantify.
    

    Sourced by a magnetic monopole in NONLINEAR electrodynamics, which
    matters for anything about light: photons of that field do not follow
    null geodesics of this metric, they follow an effective metric whose
    angular sector is rescaled (see :mod:`bhsim.metrics.ned`).  Every
    shadow, photon sphere and lensing number computed for this class
    elsewhere in the package is the *minimally coupled test photon*
    answer, which is a legitimate reading and the common one, but it is
    a choice.  The two differ by 0.3-11% in shadow angle depending on the
    core scale, and the difference is measured in the validation suite.
    """

    def __init__(self, M: float = 1.0, q: float = 0.5):
        self.M, self.q = float(M), float(q)
        self.name = f"Bardeen(M={self.M:g}, q={self.q:g})"

    def f(self, r):
        return 1.0 - 2.0 * self.M * r * r / np.power(r * r + self.q ** 2, 1.5)

    def df_dr(self, r):
        M, q2 = self.M, self.q ** 2
        s = r * r + q2
        # d/dr [ 2M r^2 s^{-3/2} ] = 2M ( 2r s^{-3/2} - 3 r^3 s^{-5/2} )
        return -2.0 * M * (2.0 * r * np.power(s, -1.5) - 3.0 * r ** 3 * np.power(s, -2.5))

    def is_singular(self, x, tol=1e-3):
        """Never: regular core."""
        return np.zeros(x.shape[:-1], dtype=bool)


class ReissnerNordstromDeSitter(SphericalKerrSchild):
    """Charged black hole in a de Sitter universe.

        f(r) = 1 - 2M/r + Q^2/r^2 - Lambda r^2 / 3

    Three horizons, not two: a Cauchy horizon r_-, an event horizon r_+, and a
    *cosmological* horizon r_c beyond which the expansion carries everything
    away.  Setting Q = 0 gives Schwarzschild-de Sitter, which has only r_+ and
    r_c.

    Why this case is the interesting one
    ------------------------------------
    In asymptotically flat spacetime, perturbations outside a black hole decay
    as a power law -- Price's tail -- and the exponential blueshift at the
    Cauchy horizon always wins, so strong cosmic censorship is safe.  Add a
    positive cosmological constant and that argument collapses: the
    cosmological horizon makes perturbations decay *exponentially*, at a rate
    alpha set by the slowest-decaying quasinormal mode.

    The competition is then exponential against exponential, and which one wins
    is a quantitative question rather than a structural one.  The criterion
    (Hintz & Vasy) is

        beta = alpha / kappa_-      >  1/2   =>   censorship VIOLATED

    because the metric is then extendible past the Cauchy horizon with locally
    square-integrable derivatives -- a weak solution exists, and determinism
    fails without any curvature blow-up to excuse it.  Cardoso, Costa,
    Destounis, Hintz and Jansen (2018) found precisely this for near-extremal
    Reissner-Nordstrom-de Sitter.

    That is the regime this class exists to reach.
    """

    def __init__(self, M: float = 1.0, Q: float = 0.5, Lambda: float = 0.02):
        self.M, self.Q, self.Lam = float(M), float(Q), float(Lambda)
        self.name = (f"RN-de Sitter(M={self.M:g}, Q={self.Q:g}, "
                     f"Lambda={self.Lam:g})")

    def f(self, r):
        return (1.0 - 2.0 * self.M / r + self.Q ** 2 / (r * r)
                - self.Lam * r * r / 3.0)

    def df_dr(self, r):
        return (2.0 * self.M / (r * r) - 2.0 * self.Q ** 2 / (r ** 3)
                - 2.0 * self.Lam * r / 3.0)

    def horizons(self, r_max=None, n=200000):
        """Up to three roots of f.  Scans out past the cosmological horizon.

        The default scan range is tied to the de Sitter length sqrt(3/Lambda),
        because a range fixed in units of M would miss r_c entirely for small
        Lambda -- and r_c is one of the three horizons that matter here.
        """
        if r_max is None:
            r_max = 3.0 * np.sqrt(3.0 / self.Lam) if self.Lam > 0 else 50.0
        return super().horizons(r_max=r_max, n=n)

    def cosmological_horizon(self) -> float:
        """Outermost root of f: the horizon due to the expansion itself."""
        h = self.horizons()
        return float(max(h)) if h else 0.0

    def event_horizon(self) -> float:
        """The black hole's own horizon: the second root from the top.

        With three horizons that is the middle one; with two -- an uncharged
        hole in de Sitter -- it is the *smaller*, because the outer root is
        always the cosmological horizon.  Returning the outermost here would
        hand back the cosmological horizon and, for instance, cause the photon
        sphere at 3M to be rejected as lying inside the hole.
        """
        h = sorted(self.horizons())
        if len(h) >= 2:
            return float(h[-2])
        return float(h[0]) if h else 0.0

    def cauchy_horizon(self) -> float:
        """Innermost root, present only when the hole is charged."""
        h = self.horizons()
        return float(min(h)) if len(h) >= 3 else 0.0

    def horizon_radius(self) -> float:
        """The *event* horizon, not the cosmological one.

        Overridden deliberately: the base class returns the outermost root,
        which here is the cosmological horizon, and code that asks for "the
        horizon" while placing a camera or bracketing an orbit means the black
        hole's.
        """
        return self.event_horizon()


class SchwarzschildDeSitter(ReissnerNordstromDeSitter):
    """Uncharged black hole in de Sitter space: two horizons, r_+ and r_c.

    With no charge there is no Cauchy horizon and nothing for censorship to be
    violated at -- included as the control case, and because the merging of
    r_+ with r_c at the Nariai limit is a clean thing to locate.
    """

    def __init__(self, M: float = 1.0, Lambda: float = 0.02):
        super().__init__(M=M, Q=0.0, Lambda=Lambda)
        self.name = f"Schwarzschild-de Sitter(M={self.M:g}, Lambda={self.Lam:g})"


class SchwarzschildSpherical(SphericalKerrSchild):
    """Schwarzschild via this base class, purely as a cross-check.

    Its results must agree with the Kerr implementation at a = 0.  Two
    independent code paths reaching the same numbers is a much stronger
    statement than either path agreeing with itself.
    """

    def __init__(self, M: float = 1.0):
        self.M = float(M)
        self.name = f"Schwarzschild-spherical(M={self.M:g})"

    def f(self, r):
        return 1.0 - 2.0 * self.M / r

    def df_dr(self, r):
        return 2.0 * self.M / (r * r)
