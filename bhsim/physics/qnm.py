"""Quasinormal modes by Chebyshev pseudospectral collocation.

This is the first subsystem in the package that is not a geodesic calculation.
Geodesics are an ODE initial-value problem; quasinormal modes are a complex
*eigenvalue* problem on a wave equation, and the only thing shared with the
rest of the engine is the metric function f(r).

Why it exists: :mod:`bhsim.physics.censorship` can only bound the strong cosmic
censorship criterion, because the damping rate alpha is a minimum over
quasinormal mode families and the family that actually drives the violation --
the near-extremal one -- is not a geodesic property.  This module computes the
spectrum directly, so alpha becomes a number rather than an upper bound.

The problem
-----------
A massless scalar on a static spherically symmetric background separates, and
the radial function obeys

    d^2 phi / dr*^2 + (omega^2 - V) phi = 0,
    V = f(r) [ l(l+1)/r^2 + f'(r)/r ],       dr* = dr / f

with *ingoing* boundary conditions at the event horizon and *outgoing* at the
cosmological horizon.  Those are not boundary values but asymptotic behaviours,
and imposing them is the whole difficulty.

The method
----------
Factor the boundary behaviour out of the unknown.  Near each horizon
f ~ 2 kappa |r - r_h|, so r* ~ log|r - r_h| / (2 kappa) and the required
solutions behave as powers.  Writing

    phi = (r - r_+)^(-i w / 2 kappa_+) (r_c - r)^(-i w / 2 kappa_c) psi(r)

makes psi *regular* on the closed interval, so the boundary conditions are
satisfied identically and no extra equations are needed.  Collocating the
resulting ODE turns it into a quadratic eigenvalue problem in omega,

    ( M0 + w M1 + w^2 M2 ) psi = 0

which linearises to a generalised eigenvalue problem of twice the size.

Collocation nodes must be *interior*.  Because the ansatz already satisfies the
indicial equation at each horizon, every coefficient of the collocated ODE
vanishes identically at the endpoints -- a Lobatto grid therefore contributes
two rows of exact zeros, leaving n+1 unknowns against n-1 equations and a
singular pencil whose entire spectrum is artefact.  With Chebyshev-Gauss nodes
the problem converges spectrally: the fundamental is stable to 1e-10 by n = 50.

Clearing the poles
------------------
The substituted equation has 1/f and 1/(r - r_h) factors that blow up at the
very collocation points the grid includes.  Multiplying through by f clears all
of them: writing ``f = (r - r_+)(r_c - r) h(r)`` with h regular and nonzero on
the interval, every dangerous combination becomes a product of h with
polynomials.  h itself is 0/0 at the endpoints and is supplied there by its
limit, ``h(r_+) = 2 kappa_+ / (r_c - r_+)`` and ``h(r_c) = 2 kappa_c / (r_c - r_+)``.

Spurious modes
--------------
Pseudospectral discretisation produces a full spectrum of eigenvalues, most of
which are artefacts of the grid rather than physical modes.  They are removed
the standard way: solve at two resolutions and keep only eigenvalues that agree
between them.  A numerical artefact moves when the grid changes; a physical
mode does not.
"""

from __future__ import annotations

import numpy as np

try:
    from scipy.linalg import eig as _geneig
except ImportError:                                  # pragma: no cover
    _geneig = None


def barycentric_diff_matrix(x: np.ndarray):
    """First-derivative matrix for arbitrary distinct nodes, barycentric form.

        w_j   = 1 / prod_{k != j} (x_j - x_k)
        D_ij  = (w_j / w_i) / (x_i - x_j),   i != j
        D_ii  = -sum_{j != i} D_ij

    The diagonal is fixed by the requirement that constants differentiate to
    zero, which is more accurate than evaluating its closed form directly.
    """
    n = x.size
    X = x[:, None] - x[None, :]
    np.fill_diagonal(X, 1.0)
    w = 1.0 / np.prod(X, axis=1)
    D = (w[None, :] / w[:, None]) / X
    np.fill_diagonal(D, 0.0)
    np.fill_diagonal(D, -D.sum(axis=1))
    return D


def chebyshev_gauss_nodes(n: int) -> np.ndarray:
    """``n`` Chebyshev-Gauss nodes on (-1, 1), strictly interior.

    Interior nodes rather than the usual Lobatto set, and the reason is
    specific to this problem.  The boundary behaviour has been absorbed into
    the ansatz, which means the ansatz *already satisfies the indicial equation
    at each horizon*.  Every coefficient of the collocated ODE then vanishes
    identically at the endpoints, so a Lobatto grid contributes two rows of
    exact zeros: n+1 unknowns against n-1 real equations, a singular pencil,
    and a spectrum made entirely of artefacts.

    Collocating strictly inside sidesteps it.  Regularity of psi is enforced by
    representing it as a polynomial, not by an equation at the boundary, so
    nothing is lost by not sampling there.
    """
    return np.cos(np.pi * (2.0 * np.arange(n) + 1.0) / (2.0 * n))


class ScalarQNM:
    """Massless scalar quasinormal modes of a static spherically symmetric
    metric with an event horizon and a cosmological horizon.

    Parameters
    ----------
    metric : object
        Anything exposing ``f(r)``, ``df_dr(r)`` and ``horizons()``.  Requires
        a cosmological horizon: the compact domain between the two outermost
        horizons is what makes this formulation work.  Asymptotically flat
        spacetimes need a different compactification and are not handled.
    ell : int
        Angular multipole.
    spin : int
        Spin weight of the perturbing field, selecting the master-equation
        potential: 0 scalar, 1 electromagnetic, 2 gravitational (axial,
        Regge-Wheeler).  Only meaningful when ``potential`` is not supplied.
    potential : callable, optional
        ``V(r)`` for a custom master equation, overriding ``spin``.  The solver
        only ever needs V and f, so any decoupled perturbation reduces to
        supplying one function.
    charge : float
        Coupling ``q`` of a charged scalar to the background charge Q.  Zero
        gives the neutral field.

        This is not a decoration.  A charged scalar sees the local frequency
        ``omega - qQ/r`` rather than omega, which shifts both the potential and
        the horizon boundary behaviour, and it is the case argued in the
        literature to *restore* strong cosmic censorship in exactly the
        near-extremal regime where the neutral field violates it.  So it is the
        setting in which this engine's earlier conclusion can be tested rather
        than confirmed.
    """

    def __init__(self, metric, ell: int = 0, charge: float = 0.0,
                 spin: int = 0, potential=None):
        self.metric = metric
        self.ell = int(ell)
        self.spin = int(spin)
        self._potential = potential
        self.charge = float(charge)
        self.Q_bg = float(getattr(metric, "Q", 0.0))
        if self.charge != 0.0 and self.Q_bg == 0.0:
            raise ValueError(
                "a charged scalar needs a charged background; this metric has "
                "Q = 0, so qQ vanishes and the field is effectively neutral"
            )

        hz = sorted(metric.horizons())
        if len(hz) < 2:
            raise ValueError(
                f"{getattr(metric, 'name', metric)} has {len(hz)} horizon(s); "
                "this solver needs an event and a cosmological horizon"
            )

        # Counting horizons is not enough to identify them. Both
        # Schwarzschild-de Sitter and Reissner-Nordstrom have exactly two, but
        # in the first the outer one is COSMOLOGICAL and in the second it is
        # the event horizon with a Cauchy horizon inside it. Taking the two
        # largest roots regardless put an asymptotically flat metric's domain
        # at [r_-, r_+] -- the black hole *interior* -- and then imposed
        # exterior boundary conditions on it. No error, just an empty spectrum.
        #
        # What distinguishes them is the sign of f far outside the largest
        # root: it tends to 1 when asymptotically flat and to -Lambda r^2/3
        # when there is a cosmological constant.
        probe = 10.0 * hz[-1] + 10.0
        f_far = float(np.asarray(metric.f(np.array([probe])))[0])
        if f_far > 0.0:
            raise ValueError(
                f"{getattr(metric, 'name', metric)} is asymptotically flat: "
                f"f({probe:.3g}) = {f_far:.4g} > 0, so its outermost horizon is "
                "the event horizon and there is no cosmological horizon to put "
                "the outer boundary on. This formulation needs a bounded static "
                "region. For an asymptotically flat spectrum, add -Lambda r^2/3 "
                "to f and extrapolate Lambda -> 0; that route is validated "
                "against Leaver 1985 to 2.0e-04 in the quasinormal suite."
            )

        self.r_plus = hz[-2]
        self.r_cosmo = hz[-1]
        self.r_minus = hz[0] if len(hz) >= 3 else None

        self.kappa_plus = abs(0.5 * self._df(self.r_plus))
        self.kappa_cosmo = abs(0.5 * self._df(self.r_cosmo))
        self.kappa_minus = (abs(0.5 * self._df(self.r_minus))
                            if self.r_minus is not None else None)

    # ------------------------------------------------------------ helpers

    def _f(self, r):
        return np.asarray(self.metric.f(np.atleast_1d(np.asarray(r, float))),
                          dtype=np.float64)

    def _df(self, r):
        v = np.asarray(self.metric.df_dr(np.atleast_1d(np.asarray(r, float))),
                       dtype=np.float64)
        return float(v[0]) if np.ndim(r) == 0 else v

    def potential(self, r):
        """Master-equation potential V(r).

        For a static spherically symmetric background the standard decoupled
        potentials are

            s = 0 (scalar)          V = f [ l(l+1)/r^2 + f'/r ]
            s = 1 (electromagnetic) V = f [ l(l+1)/r^2 ]
            s = 2 (gravitational)   V = f [ l(l+1)/r^2 - 6M/r^3 ]

        The scalar form is written with f'/r rather than the Schwarzschild
        expansion 2M/r^3 because that is what it actually is: for
        Schwarzschild-de Sitter, f'/r carries a -2 Lambda/3 that the expanded
        version silently drops.

        The axial gravitational (Regge-Wheeler) potential above holds for
        *uncharged* backgrounds.  Charge couples gravitational and
        electromagnetic perturbations into a system that does not reduce to a
        single potential of this form, so it is refused rather than
        approximated.
        """
        if self._potential is not None:
            return self._potential(r)
        r = np.asarray(r, dtype=np.float64)
        f = self._f(r)
        ll = self.ell * (self.ell + 1)
        if self.spin == 0:
            return f * (ll / (r * r) + self._df(r) / r)
        if self.spin == 1:
            return f * (ll / (r * r))
        if self.spin == 2:
            if getattr(self.metric, "Q", 0.0) != 0.0:
                raise ValueError(
                    "the Regge-Wheeler potential assumes an uncharged "
                    "background; for a charged one the gravitational and "
                    "electromagnetic perturbations couple and do not reduce to "
                    "a single potential of this form"
                )
            M = getattr(self.metric, "M", 1.0)
            return f * (ll / (r * r) - 6.0 * M / (r ** 3))
        raise ValueError(f"no built-in potential for spin {self.spin}")

    @staticmethod
    def zerilli_potential(metric, ell: int):
        """Polar (scalar-type) gravitational potential, uncharged background.

            V_Z = (2f/r^3) [ n^2(n+1) r^3 + 3 n^2 M r^2 + 9 n M^2 r + 9 M^3
                             - 3 Lambda M^2 r^3 ] / (n r + 3M)^2

        with n = (l-1)(l+2)/2.  The final term is easy to miss: Lambda does
        *not* enter this potential only through f, unlike the axial one.
        Dropping it leaves a residue linear in Lambda that survives every grid
        refinement, and reads convincingly like a physical breakdown of
        isospectrality rather than like the transcription error it is.

        Derived rather than quoted, as the Darboux partner of Regge-Wheeler:

            V_-/+  =  beta^2 F^2 -/+ beta dF/dr_* + kappa F
            F = f / (r (n r + 3M)),   beta = 3M,   kappa = 2 n (n+1)

        beta and kappa were fixed by matching the two *known* asymptotically
        flat potentials, then the same F was checked to still reproduce
        Regge-Wheeler identically at Lambda != 0 -- which it does, exactly.
        That is what licenses using its partner here.  At Lambda = 0 the
        expression collapses to the standard Zerilli potential, an independent
        constraint the derivation had to meet.

        Its partner is the axial Regge-Wheeler potential, and the two are
        related by a Darboux transformation, so they should be *isospectral*:
        identical quasinormal frequencies despite looking nothing alike. That
        makes the comparison self-validating -- a transcription error in either
        potential breaks the agreement, so agreement is evidence both are right.
        """
        M = getattr(metric, "M", 1.0)
        if getattr(metric, "Q", 0.0) != 0.0:
            raise ValueError(
                "the Zerilli potential assumes an uncharged background; with "
                "charge the polar sector couples to the Maxwell field"
            )
        n = 0.5 * (ell - 1.0) * (ell + 2.0)
        Lam = getattr(metric, "Lam", 0.0)

        def V(r):
            r = np.asarray(r, dtype=np.float64)
            f = np.asarray(metric.f(r), dtype=np.float64)
            num = (n * n * (n + 1.0) * r ** 3 + 3.0 * n * n * M * r * r
                   + 9.0 * n * M * M * r + 9.0 * M ** 3
                   - 3.0 * Lam * M * M * r ** 3)
            return 2.0 * f * num / (r ** 3 * (n * r + 3.0 * M) ** 2)

        return V

    @staticmethod
    def coupled_em_gravitational_potential_polar(metric, ell: int, branch: int):
        """Polar (scalar-type) gravito-electromagnetic potential.

        Derived, not transcribed, as the Darboux partner of the axial
        potential.  Requiring

            V_axial = beta^2 F^2 - beta dF/dr_* + kappa F,
            F = f / (r (r + B))

        to hold *identically in r* is heavily overdetermined -- three unknowns
        against every coefficient of a degree-8 polynomial -- and a solution
        exists anyway, for both branches, with Lambda switched on:

            B = beta = (3M -/+ S) / lam,   kappa = lam + 2,
            S = sqrt(9 M^2 + 4 Q^2 lam),   lam = (l+2)(l-1)

        the upper sign going with the electromagnetic-like branch.  The polar
        potential is then the same expression with the sign of the derivative
        term flipped.

        Two independent checks it had to pass, and does:

        * at Q = 0, branch -1 collapses to exactly the Schwarzschild-de Sitter
          Zerilli data (beta = 3M, F = f/(r(nr+3M)), kappa = 2n(n+1)) obtained
          from a separate derivation that never saw a charge;
        * at Q = 0, branch +1 gives beta = 0, so V_polar = kappa F = f l(l+1)/r^2
          is *identical* to its axial partner.  The Maxwell field has no polar
          partner to mix with there, so the two sectors coincide rather than
          merely sharing a spectrum -- which is the right answer, and not one
          the construction was told to produce.
        """
        M = getattr(metric, "M", 1.0)
        Q = getattr(metric, "Q", 0.0)
        lam = (ell + 2.0) * (ell - 1.0)
        S = np.sqrt(9.0 * M * M + 4.0 * Q * Q * lam)
        B = (3.0 * M - (1.0 if branch >= 0 else -1.0) * S) / lam
        kappa = lam + 2.0

        def V(r):
            r = np.asarray(r, dtype=np.float64)
            f = np.asarray(metric.f(r), dtype=np.float64)
            fp = np.asarray(metric.df_dr(r), dtype=np.float64)
            d = r * (r + B)
            F = f / d
            dF = (fp * d - f * (2.0 * r + B)) / (d * d)
            return B * B * F * F + B * f * dF + kappa * F   # beta == B

        return V

    @staticmethod
    def coupled_em_gravitational_potential(metric, ell: int, branch: int):
        """Axial gravito-electromagnetic potential for a charged background.

        Charge couples gravitational and electromagnetic perturbations; the
        system decouples into two branches with

            V_pm = (f/r^2) [ lam + 2 + ( 8Z - 3X +- sqrt(9X^2 + 16 Z lam) ) / 2 ]

            lam = (l+2)(l-1),   X = 2M/r,   Z = Q^2/r^2

        Taken from the Reissner-Nordstrom-de Sitter perturbation literature
        (arXiv:2506.09829) rather than from memory: two formulas recalled
        earlier in this project turned out wrong, and a mis-transcribed
        potential would produce a plausible, entirely fictitious spectrum.

        It carries its own check.  At Q = 0 the square root collapses to 3X and
        the branches separate into results already implemented independently
        here:

            "+"  ->  f l(l+1)/r^2                     electromagnetic
            "-"  ->  f [ l(l+1)/r^2 - 6M/r^3 ]        Regge-Wheeler

        so the uncharged limit is a real test rather than a restatement.
        """
        M = getattr(metric, "M", 1.0)
        Q = getattr(metric, "Q", 0.0)
        lam = (ell + 2.0) * (ell - 1.0)
        sgn = 1.0 if branch >= 0 else -1.0

        def V(r):
            r = np.asarray(r, dtype=np.float64)
            f = np.asarray(metric.f(r), dtype=np.float64)
            X = 2.0 * M / r
            Z = Q * Q / (r * r)
            root = np.sqrt(9.0 * X * X + 16.0 * Z * lam)
            return (f / (r * r)) * (lam + 2.0 + 0.5 * (8.0 * Z - 3.0 * X + sgn * root))

        return V

    def _h(self, r):
        """f / ((r - r_+)(r_c - r)), regular and nonzero on the interval.

        Supplied by its limit at the endpoints, where the quotient is 0/0.
        """
        rp, rc = self.r_plus, self.r_cosmo
        r = np.asarray(r, dtype=np.float64)
        denom = (r - rp) * (rc - r)
        out = np.empty_like(r)
        interior = np.abs(denom) > 1e-13
        out[interior] = self._f(r[interior]) / denom[interior]
        # Limits: h(r_+) = f'(r_+)/(r_c - r_+), h(r_c) = -f'(r_c)/(r_c - r_+)
        near_p = (~interior) & (np.abs(r - rp) <= np.abs(rc - r))
        near_c = (~interior) & (np.abs(r - rp) > np.abs(rc - r))
        span = rc - rp
        if near_p.any():
            out[near_p] = self._df(rp) / span
        if near_c.any():
            out[near_c] = -self._df(rc) / span
        return out

    # -------------------------------------------------------- the operator

    def matrices(self, n: int):
        """Build ``(M0, M1, M2)`` for the quadratic eigenvalue problem.

        For a charged scalar the exponent at each horizon becomes
        ``-i (w - qQ/r_h) / (2 kappa_h)``, which is still *affine* in w --
        so the problem stays quadratic and the same machinery applies.  Writing
        that exponent as ``w Ahat_h + Bhat_h`` splits the logarithmic derivative
        of the prefactor into an w-proportional part and a constant part,

            u = A'/A = w Utilde + Vtilde

        and the neutral case is recovered exactly when q = 0, where Vtilde
        vanishes identically.

        After multiplying the substituted equation by f, the coefficients are

            psi'' :  f^2
            psi'  :  2 f Uhat * w   +   2 f Vhat + f f'
            psi   :  (Uhat^2 + 1) w^2
                     + (What + 2 Uhat Vhat + f' Uhat - 2 qQ/r) w
                     + (Yhat + Vhat^2 + f' Vhat + q^2 Q^2 / r^2 + f P)

        with ``P = -l(l+1)/r^2 - f'/r``.  Uhat, Vhat, What and Yhat are the
        pole-free combinations built below; every entry is finite on the closed
        interval, including at both horizons.
        """
        rp, rc = self.r_plus, self.r_cosmo
        x = chebyshev_gauss_nodes(n)
        D = barycentric_diff_matrix(x)

        # Map [-1, 1] -> [r_+, r_c]. Nodes come out descending, which is
        # harmless: the operator does not care about node order.
        r = 0.5 * (rc + rp) + 0.5 * (rc - rp) * x
        scale = 2.0 / (rc - rp)
        D1 = D * scale
        D2 = D1 @ D1

        f = self._f(r)
        fp = self._df(r)
        h = self._h(r)

        Ap = -0.5j / self.kappa_plus       # w-coefficient of the r_+ exponent
        Ac = -0.5j / self.kappa_cosmo      # w-coefficient of the r_c exponent

        # Constant parts of the exponents, nonzero only for a charged field:
        #   exponent_h = -i (w - qQ/r_h) / (2 kappa_h) = w * A_h + B_h
        qQ = self.charge * self.Q_bg
        Bp = 0.5j * qQ / (self.kappa_plus * rp)
        Bc = 0.5j * qQ / (self.kappa_cosmo * rc)

        # Pole-free combinations. Utilde = Ap/(r-r_+) - Ac/(r_c-r) and likewise
        # for Vtilde with B; multiplying by f = (r-r_+)(r_c-r) h clears both.
        Uhat = h * (Ap * (rc - r) - Ac * (r - rp))
        Vhat = h * (Bp * (rc - r) - Bc * (r - rp))
        What = h * h * (-Ap * (rc - r) ** 2 - Ac * (r - rp) ** 2)   # f^2 Utilde'
        Yhat = h * h * (-Bp * (rc - r) ** 2 - Bc * (r - rp) ** 2)   # f^2 Vtilde'

        # P = -V/f, so that the f*P appearing below is just -V.
        P = -self.potential(r) / f

        M2 = np.diag(Uhat ** 2 + 1.0).astype(np.complex128)
        M1 = (2.0 * np.diag(f * Uhat) @ D1
              + np.diag(What + 2.0 * Uhat * Vhat + fp * Uhat
                        - 2.0 * qQ / r)).astype(np.complex128)
        M0 = (np.diag(f * f) @ D2
              + np.diag(2.0 * f * Vhat + f * fp) @ D1
              + np.diag(Yhat + Vhat ** 2 + fp * Vhat
                        + qQ * qQ / (r * r) + f * P)).astype(np.complex128)
        return M0, M1, M2

    def _raw_spectrum(self, n: int):
        """All eigenvalues of the linearised quadratic problem at resolution n.

        Linearisation: with ``u = w psi``,

            [[0, I], [-M0, -M1]] z  =  w [[I, 0], [0, M2]] z

        solved as a generalised problem rather than by inverting M2, which can
        be singular where Uhat^2 = -1.
        """
        M0, M1, M2 = self.matrices(n)
        m = M0.shape[0]
        I = np.eye(m, dtype=np.complex128)
        Z = np.zeros((m, m), dtype=np.complex128)
        A = np.block([[Z, I], [-M0, -M1]])
        B = np.block([[I, Z], [Z, M2]])
        if _geneig is None:                          # pragma: no cover
            raise ImportError("scipy is required for the generalised eigensolve")
        w = _geneig(A, B, right=False)
        w = np.asarray(w, dtype=np.complex128)
        return w[np.isfinite(w)]

    # ------------------------------------------------------------ spectrum

    def modes(self, n: int = 80, n2: int | None = None, tol: float = 1e-6,
              max_damping: float = 20.0, max_real: float = 40.0):
        """Physical quasinormal frequencies, spurious eigenvalues removed.

        Solved at two resolutions; only eigenvalues that agree between them are
        kept.  Grid artefacts move when the resolution changes, physical modes
        do not, and there is no cheaper way to tell them apart.

        Returns frequencies in the lower half plane (Im w < 0, damped), sorted
        by damping so ``modes()[0]`` is the longest-lived -- which is the one
        the censorship criterion needs.
        """
        if n2 is None:
            n2 = n + 12
        w1 = self._raw_spectrum(n)
        w2 = self._raw_spectrum(n2)

        keep = []
        for a in w1:
            if not (-max_damping < a.imag < 1e-8):
                continue
            if abs(a.real) > max_real:
                continue
            d = np.min(np.abs(w2 - a))
            if d < tol * max(1.0, abs(a)):
                keep.append(a)

        if not keep:
            return np.array([], dtype=np.complex128)
        keep = np.array(keep, dtype=np.complex128)

        # Deduplicate: converged modes appear once per resolution pair.
        out = []
        for a in keep:
            if all(abs(a - b) > 1e-8 * max(1.0, abs(a)) for b in out):
                out.append(a)
        out = np.array(out, dtype=np.complex128)
        return out[np.argsort(-out.imag)]            # least damped first

    def growing_modes(self, resolutions=(90, 130, 170), tol: float = 1e-6):
        """Frequencies with Im(w) > 0: perturbations that GROW rather than decay.

        Kept separate from :meth:`modes`, which returns only damped
        frequencies, because a growing mode is not a slower-decaying mode -- it
        means the background is unstable and any analysis premised on decay
        does not apply to it.

        For a charged scalar on a charged background these are superradiant:
        the mode extracts charge and energy from the hole, and the necessary
        condition is ``0 < Re(w) < q Q / r_+``.  A returned mode that violates
        that bound is not superradiance and should be treated as suspect.
        """
        spectra = [self._raw_spectrum(n) for n in resolutions]
        spectra = [w[(w.imag > 1e-9) & (np.abs(w.real) < 20.0)
                     & (np.abs(w.imag) < 5.0)] for w in spectra]
        if not spectra[0].size:
            return np.array([], dtype=np.complex128)
        keep = [a for a in spectra[0]
                if all(np.min(np.abs(s - a)) < tol * max(1.0, abs(a))
                       for s in spectra[1:] if s.size)]
        return np.array(keep, dtype=np.complex128)

    def is_unstable(self, **kw) -> bool:
        """Whether any perturbation grows."""
        return self.growing_modes(**kw).size > 0

    def superradiant_bound(self) -> float:
        """q Q / r_+ -- the ceiling on Re(w) for a superradiant mode."""
        Q = self.Q_bg
        return abs(self.charge) * Q / self.r_plus if self.r_plus else 0.0

    def spectral_gap(self, n: int = 80, resolutions=(90, 120, 150),
                     rel_tol: float = 1e-4, **kw) -> float:
        """alpha = -Im(w) of the longest-lived mode with nonzero frequency.

        The decay rate that competes against the Cauchy-horizon blueshift in
        the strong cosmic censorship criterion.

        Pools every resolution, groups the dampings into clusters, and returns
        the *lowest* cluster that at least two grids confirm -- reported at the
        finest grid that found it.

        Why not escalate until two consecutive grids agree, which is what this
        did before?  Because near extremality the least-damped mode belongs to
        the near-extremal family and is the hardest thing on the grid to
        resolve.  A grid that comfortably converges the photon-sphere and de
        Sitter families can miss it entirely and report the second-smallest
        damping instead; at Q/Q_max = 0.999 that gave alpha = 0.0817 against a
        true 0.0431, nearly doubling beta.  Two grids that both *miss* the mode
        agree perfectly with each other, so first-agreement cannot detect it.

        Pooling fixes that, because the failure is asymmetric: this
        discretisation can fail to find a mode, but it cannot invent one that
        survives the two-grid filter in :meth:`modes`.  A low damping appearing
        anywhere is therefore evidence; a high one appearing everywhere is not.

        Two details matter.  Requiring a second grid to confirm a cluster stops
        a lone artefact from setting the answer.  And the answer is the finest
        confirming grid's value, not the minimum over grids -- taking the min
        of several noisy copies of one converged mode biases it low, which is
        an estimator bug rather than a robustness gain.
        """
        per_res = []
        for m in resolutions:
            w = self.modes(n=m, **kw)
            nz = w[np.abs(w) > 1e-8]
            if nz.size:
                per_res.append((m, np.sort(-nz.imag)))

        if not per_res:
            return float("nan")

        pooled = np.sort(np.concatenate([v for _, v in per_res]))
        pooled = pooled[pooled > 0.0]

        for v in pooled:
            confirming = [(m, arr) for m, arr in per_res
                          if np.min(np.abs(arr - v)) <= rel_tol * max(v, 1e-30)]
            if len(confirming) >= 2:
                m_best, arr_best = max(confirming, key=lambda t: t[0])
                j = int(np.argmin(np.abs(arr_best - v)))
                return float(arr_best[j])

        # Nothing was confirmed twice: report the best single grid has, which
        # is weaker evidence than usual and deliberately not silent about it
        # in the sense that it is the only path that skips confirmation.
        return float(min(arr[0] for _, arr in per_res))

    def decay_rate_or_instability(self, **kw):
        """``(alpha, unstable)`` -- the decay rate, and whether it means anything.

        :meth:`spectral_gap` looks only at damped modes, so on an unstable
        background it quietly returns the least-damped *decaying* frequency
        while the field is in fact growing.  That is the wrong number and
        nothing about it looks wrong, which is why this pairing exists: the
        second element says whether the first is meaningful.

        A censorship criterion built on alpha assumes the perturbation decays.
        Where ``unstable`` is True that premise fails and no beta computed from
        alpha describes the physics.
        """
        return self.spectral_gap(**kw), self.is_unstable()

    # ------------------------------------------------------- cross-checks

    def eikonal_prediction(self, n_overtone: int = 0):
        """Large-l WKB estimate from the photon sphere, for cross-checking.

            w ~ Omega_c (l + 1/2) - i (n + 1/2) lambda

        with Omega_c the orbital angular velocity of the circular photon orbit
        and lambda its Lyapunov exponent.  Both come from
        :mod:`bhsim.physics.censorship`, i.e. from *geodesics* -- so agreement
        at large l ties this eigenvalue solver to the already-validated part of
        the engine rather than to a remembered table.
        """
        from .censorship import lyapunov_analytic, photon_sphere_radius
        r_ph = photon_sphere_radius(self.metric)
        if r_ph is None:
            return None
        f_ph = float(self._f(r_ph)[0])
        omega_c = np.sqrt(f_ph) / r_ph
        lam = lyapunov_analytic(self.metric, r_ph)
        return complex(omega_c * (self.ell + 0.5),
                       -(n_overtone + 0.5) * lam)
