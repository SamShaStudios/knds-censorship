"""Spacetime metric interface.

The whole engine talks to spacetime through this one class.  A metric must
supply the *inverse* metric g^{mu nu}(x) in a horizon-penetrating coordinate
chart; everything else -- geodesics, observers, rendering -- is metric-agnostic
and follows for free.

Conventions used everywhere in this package
-------------------------------------------
* Signature (-, +, +, +).
* Geometrized units G = c = 1.  Lengths and times are in units of the black
  hole mass M, so with M = 1 the Schwarzschild horizon sits at r = 2.
* Coordinates are Cartesian-like: x^mu = (t, x, y, z), specifically *Kerr-Schild*
  Cartesian coordinates, which are regular across the event horizon.  That
  regularity is the entire reason for the choice -- Boyer-Lindquist and
  Schwarzschild coordinates diverge at r_+ and cannot be integrated through it.
* Index placement matters: `x` is a contravariant position x^mu, `p` is a
  *covariant* momentum p_mu.  The Hamiltonian formulation wants p_mu, and its
  cyclic components (p_t and the axial p_phi) are then exactly conserved, which
  hands us a free integrator-accuracy monitor.

Why the inverse metric rather than the metric?
----------------------------------------------
Geodesics are integrated in Hamiltonian form,

    H(x, p) = 1/2 g^{mu nu}(x) p_mu p_nu

    dx^mu / dlambda = + dH/dp_mu = g^{mu nu} p_nu
    dp_mu / dlambda = - dH/dx^mu = -1/2 (d_mu g^{ab}) p_a p_b

which never needs Christoffel symbols -- only g^{mu nu} and its coordinate
derivatives.  That is a large reduction in both code and error surface, and it
is what makes adding a new spacetime a short exercise rather than a project.
"""

from __future__ import annotations

import numpy as np


class Metric:
    """Base class for a spacetime.

    Subclasses must implement :meth:`g_inv`.  They should override
    :meth:`d_g_inv` with analytic derivatives where available; the fallback
    here is a 4th-order finite difference, which is correct but costs eight
    extra metric evaluations per step.

    All methods are vectorized over a leading batch axis, so a full image worth
    of rays integrates in lockstep under NumPy.
    """

    #: Human-readable name, used in reports and validation output.
    name: str = "metric"

    # ---------------------------------------------------------------- core

    def g_inv(self, x: np.ndarray) -> np.ndarray:
        """Inverse metric g^{mu nu} at positions `x`.

        Parameters
        ----------
        x : (..., 4) array
            Contravariant positions (t, x, y, z).

        Returns
        -------
        (..., 4, 4) array
            Symmetric inverse metric.
        """
        raise NotImplementedError

    def g(self, x: np.ndarray) -> np.ndarray:
        """Covariant metric g_{mu nu}, by inverting :meth:`g_inv`.

        Only needed for lowering indices and for norm checks -- the integrator
        itself never calls this.  Subclasses with a closed form (Kerr-Schild
        has one) should override it.
        """
        return np.linalg.inv(self.g_inv(x))

    # --------------------------------------------------------- derivatives

    #: Finite-difference step for the fallback derivative, in units of M.
    fd_step: float = 1e-5

    #: True when the subclass supplies analytic derivatives.  Reported by the
    #: validation suite, since it changes the expected error floor by orders.
    analytic_derivatives: bool = False

    def d_g_inv(self, x: np.ndarray) -> np.ndarray:
        """Coordinate derivatives d_alpha g^{mu nu}.

        Returns
        -------
        (..., 4, 4, 4) array
            Indexed ``[..., alpha, mu, nu]`` = d g^{mu nu} / d x^alpha.

        Notes
        -----
        The default is a 4th-order central difference: metric-agnostic and
        correct, but near the horizon its truncation error dominates the whole
        integration, so analytic derivatives are strongly preferred.
        """
        h = self.fd_step
        out = np.empty(x.shape[:-1] + (4, 4, 4), dtype=np.float64)
        for a in range(4):
            e = np.zeros(4)
            e[a] = h
            # 4th-order stencil: (f(-2h) - 8f(-h) + 8f(h) - f(2h)) / 12h
            fm2 = self.g_inv(x - 2.0 * e)
            fm1 = self.g_inv(x - e)
            fp1 = self.g_inv(x + e)
            fp2 = self.g_inv(x + 2.0 * e)
            out[..., a, :, :] = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
        return out

    # ------------------------------------------------------------ geometry

    def horizon_radius(self) -> float:
        """Outer event horizon radius, or 0.0 if the spacetime has none."""
        return 0.0

    def radius(self, x: np.ndarray) -> np.ndarray:
        """The spacetime's natural radial coordinate at `x`.

        Defaults to Euclidean distance.  Kerr overrides it with the
        oblate-spheroidal r in terms of which its horizons are defined.
        """
        return np.sqrt(np.sum(x[..., 1:] ** 2, axis=-1))

    def equatorial_position(self, r: float) -> np.ndarray:
        """A (1, 4) position in the equatorial plane whose :meth:`radius` is `r`.

        Necessary because the Cartesian coordinates are not, in general, related
        to the radial coordinate by ``x = r``.  Callers that want "a point at
        radius r" must go through this rather than writing ``[0, r, 0, 0]``,
        which is only correct when the chart happens to be isotropic.

        See :meth:`bhsim.metrics.kerr.KerrSchild.equatorial_position` for the
        case where this distinction has teeth.
        """
        return np.array([[0.0, float(r), 0.0, 0.0]])

    def g_inv_and_d(self, x: np.ndarray):
        """Return ``(g^{mu nu}, d_alpha g^{mu nu})``, sharing intermediate work.

        The generic fallback just calls both methods; subclasses that can share
        the computation should override it, since the geodesic right-hand side
        calls this on every Runge-Kutta stage.
        """
        return self.g_inv(x), self.d_g_inv(x)

    def grad_radius(self, x: np.ndarray) -> np.ndarray:
        """Gradient d r / d x^alpha as a (..., 4) array, time slot zero.

        Contracting this with the coordinate velocity gives dr/dlambda along a
        worldline, which is how circular orbits are located without integrating
        anything.  Subclasses with a closed form should override it; the
        fallback is a 4th-order central difference on :meth:`radius`.
        """
        h = self.fd_step
        out = np.zeros(x.shape, dtype=np.float64)
        for a in range(1, 4):
            e = np.zeros(4)
            e[a] = h
            out[..., a] = (
                self.radius(x - 2.0 * e)
                - 8.0 * self.radius(x - e)
                + 8.0 * self.radius(x + e)
                - self.radius(x + 2.0 * e)
            ) / (12.0 * h)
        return out

    def rdot(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        """dr/dlambda along the geodesic through state ``(x, p)``.

        Purely algebraic: (d_a r) g^{a b} p_b.  No integration, which is what
        makes the orbit searches in :mod:`bhsim.geodesics.orbits` affordable.
        """
        return np.einsum("...a,...a->...", self.grad_radius(x), self.raise_index(x, p))

    def inside_horizon(self, x: np.ndarray) -> np.ndarray:
        """Boolean mask: which positions lie inside the outer horizon."""
        return self.radius(x) < self.horizon_radius()

    def is_singular(self, x: np.ndarray, tol: float = 1e-3) -> np.ndarray:
        """Boolean mask: which positions have reached a curvature singularity.

        Integration terminates on these -- not because the integrator fails,
        but because the physics genuinely ends there.
        """
        return self.radius(x) < tol

    # --------------------------------------------------------------- norms

    def norm2(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Squared norm g^{mu nu} p_mu p_nu of a covariant vector.

        Equals ``-m^2`` for a particle of mass m, hence 0 for photons.  Drift
        of this quantity away from its initial value is the cheapest and most
        honest measure of integration error available.
        """
        return np.einsum("...ij,...i,...j->...", self.g_inv(x), p, p)

    def raise_index(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        """p_mu -> p^mu."""
        return np.einsum("...ij,...j->...i", self.g_inv(x), p)

    def lower_index(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """v^mu -> v_mu."""
        return np.einsum("...ij,...j->...i", self.g(x), v)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"
