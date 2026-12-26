"""Quasinormal modes on a two-dimensional (r, theta) grid -- no separation.

Step one toward the problems that do not separate: gravitational and
electromagnetic perturbations of Kerr-Newman-de Sitter, and the gravitational
ringdown of the spinning regular cores. Those need a solver that discretises
the wave operator in r AND theta at once. This module builds that machinery on
the one rotating, charged problem that DOES separate -- a charged scalar on
Kerr-Newman-de Sitter -- so every eigenvalue it returns can be checked against
the one-dimensional solver in :mod:`bhsim.physics.kds_qnm`.

It deliberately does not use the separation. With Phi = e^{-i w t + i m phi}
psi(r, theta), the operator is

    rho^2 box_q psi = [radial part](psi) + [angular part](psi),

and the separation constant lambda never appears: the two parts are
discretised on a tensor grid and ADDED. Both are quadratic in w, so the
eigenproblem is quadratic of size N_r * N_u.

Radial: the 1D solver's matrices with lambda = 0 -- horizon exponents factored
out (ingoing at r_+, outgoing at r_c), multiplied through by Delta_r. The
angular part is therefore multiplied by Delta_r as well.

Angular, in u = cos(theta), collocated on interior nodes: writing
S = (1 - u^2)^k T with k = |m|/2 and w = 1 - u^2,

    [angular](S) / w^k =  Dth w T'' + (Dth' w - 2u(1+2k) Dth) T'
                        + (-2k u Dth' - 2k Dth + g/w) T
                        + omega (2 Xi^2 a m / Dth) T
                        - omega^2 (Xi^2 a^2 w / Dth) T

with g = 4 k^2 u^2 Dth - Xi^2 m^2 / Dth, Dth = 1 + (Lambda a^2/3) u^2 and
Xi = 1 + Lambda a^2/3. The 1/w singularity cancels exactly, because
Dth(+-1) = Xi and 4k^2 = m^2. At a = 0 the operator is the associated Legendre
one, (1-u^2) T'' - 2(|m|+1) u T' - |m|(|m|+1) T.

Spin weight 2 (:class:`Teukolsky2DQNM`) is the same construction on the
Teukolsky equation of :mod:`bhsim.physics.kds_teukolsky`: its radial matrices
at lambda_sep = 0, plus Delta_r times the spin-weighted angular operator. The
separated solver converts the angular equation's eigenvalue to the radial one
by lambda_sep = lambda_ang - s(1 - alpha) - 4 a w m; unseparated, the same
relation is applied as an OPERATOR, so the radial term -Delta_r lambda_sep
becomes Delta_r (A_ang(w) + s(1 - alpha) + 4 a m w), with A_ang quadratic in
xi = a w exactly as the separated code writes it.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eig as _dense_eig

from .kds_qnm import KdSScalarQNM, radial_grid
from .kds_teukolsky import KdSTeukolskyQNM
from .qnm import barycentric_diff_matrix, chebyshev_gauss_nodes

__all__ = ["Scalar2DQNM", "Teukolsky2DQNM"]


class _Pencil2D:
    """Eigen-solvers shared by every 2D field: subclasses supply
    ``matrices(n_r, n_u) -> (B0, B1, B2)`` for (B0 + w B1 + w^2 B2) phi = 0."""

    # ------------------------------------------------------------ spectra
    def spectrum(self, n_r: int, n_u: int, method: str = "auto"):
        """Every finite eigenvalue, by a dense eigen-solve.

        ``auto`` reduces the pencil to a standard problem when the w^2 block
        B2 is well conditioned -- the companion matrix of B2^{-1} B0,
        B2^{-1} B1 -- which is several times faster than the generalized QZ
        solve and gives the same modes to round-off; ``qz`` forces the
        generalized solve (and is the fallback).
        """
        B0, B1, B2 = self.matrices(n_r, n_u)
        N = B0.shape[0]
        I = np.eye(N, dtype=complex)
        Z = np.zeros((N, N), dtype=complex)
        if method == "auto":
            from scipy.linalg import eigvals, lu_factor, lu_solve
            if 1.0 / np.linalg.cond(B2, 1) > 1e-12:
                lu = lu_factor(B2)
                C = np.block([[Z, I], [-lu_solve(lu, B0), -lu_solve(lu, B1)]])
                return eigvals(C, overwrite_a=True, check_finite=False)
        w = _dense_eig(np.block([[Z, I], [-B0, -B1]]),
                       np.block([[I, Z], [Z, B2]]), right=False)
        return w[np.isfinite(w)]

    def near(self, sigma: complex, n_r: int, n_u: int, k: int = 6):
        """The ``k`` eigenvalues nearest ``sigma``, by sparse shift-invert.

        The linearised pencil (A, B) is block-sparse -- Kronecker products of a
        dense n_r x n_r block with identities, plus block-diagonal angular
        blocks -- so (A - sigma B) factorises cheaply and ARPACK finds the
        eigenvalues nearest sigma without forming the full spectrum. This is
        the tool the non-separable problems need, where N is too large for a
        dense solve.
        """
        import scipy.sparse as sp
        import scipy.sparse.linalg as spl
        B0, B1, B2 = (sp.csr_matrix(X) for X in self.matrices(n_r, n_u))
        N = B0.shape[0]
        I = sp.identity(N, dtype=complex, format="csr")
        A = sp.bmat([[None, I], [-B0, -B1]], format="csc")
        B = sp.bmat([[I, None], [None, B2]], format="csc")
        lu = spl.splu((A - sigma * B).tocsc())
        op = spl.LinearOperator(A.shape, matvec=lambda v: lu.solve(B @ v),
                                dtype=complex)
        mu = spl.eigs(op, k=k, which="LM", return_eigenvectors=False)
        return sigma + 1.0 / mu

    def modes(self, grids=((40, 16), (52, 20)), sigma=None, k: int = 8,
              tol: float = 1e-6):
        """Eigenvalues that survive a change of BOTH resolutions.

        With ``sigma`` the sparse solver is used near it; without, the dense
        one over the whole spectrum. Agreement between two grids that differ
        in n_r AND n_u is what separates a mode from a discretisation artefact.

        The default grids suffice away from extremality. Near it they do not:
        at Q/Q_ext = 0.995 the distance to the 1D modes was 5e-2, 1e-2, 6e-4
        and 6e-10 at n_r = 40, 52, 64 and 80 -- nothing is confirmed until
        n_r ~ 80, where (80, 22) against (96, 24) is the audit's pair.
        """
        if sigma is None:
            sets = [self.spectrum(*g) for g in grids]
        else:
            sets = [self.near(sigma, *g, k=k) for g in grids]
        out = []
        for z in sets[0]:
            if z.imag >= -1e-9:
                continue
            if all(np.min(np.abs(s - z)) < tol * max(1.0, abs(z)) for s in sets[1:]):
                if all(abs(z - o) > 1e-8 for o in out):
                    out.append(z)
        return sorted(out, key=lambda z: -z.imag)


class Scalar2DQNM(_Pencil2D):
    """Charged massless scalar on Kerr-Newman-de Sitter, fixed m, on (r, u)."""

    def __init__(self, M: float = 1.0, a: float = 0.0, lam: float = 0.02,
                 m: int = 0, Q: float = 0.0, charge: float = 0.0):
        # the radial pieces (backgrounds, exponents, Delta_r) come from the 1D
        # solver; ell is irrelevant to them
        self.rad = KdSScalarQNM(M, a, lam, ell=abs(m), m=m, Q=Q, charge=charge)
        self.bg = self.rad.bg
        self.a, self.lam, self.m = float(a), float(lam), int(m)

    # ------------------------------------------------------------ operators
    def _angular(self, n_u: int):
        """(u, A0, A1, A2): [angular](S)/w^k = (A0 + omega A1 + omega^2 A2) T."""
        a, m = self.a, self.m
        al = self.lam * a * a / 3.0
        Xi = 1.0 + al
        k = abs(m) / 2.0
        u = chebyshev_gauss_nodes(n_u)
        D = barycentric_diff_matrix(u)
        D2 = D @ D
        w = 1.0 - u * u
        Dth = 1.0 + al * u * u
        dDth = 2.0 * al * u
        g = 4.0 * k * k * u * u * Dth - Xi * Xi * m * m / Dth
        A0 = (np.diag(Dth * w) @ D2
              + np.diag(dDth * w - 2.0 * u * (1.0 + 2.0 * k) * Dth) @ D
              + np.diag(-2.0 * k * u * dDth - 2.0 * k * Dth + g / w))
        # -Xi^2 (c w - m)^2 / (Dth w), c = a w: the m^2 part is in g above
        A1 = np.diag(2.0 * Xi * Xi * a * m / Dth)
        A2 = np.diag(-Xi * Xi * a * a * w / Dth)
        return u, A0.astype(complex), A1.astype(complex), A2.astype(complex)

    def matrices(self, n_r: int, n_u: int):
        """(B0, B1, B2), dense, for (B0 + w B1 + w^2 B2) phi = 0 on the grid."""
        R0, R1, R2 = self.rad.matrices(n_r, 0.0)          # lambda = 0
        rp, rc = self.rad.r_plus, self.rad.r_cosmo
        x = chebyshev_gauss_nodes(n_r)
        r = 0.5 * (rc + rp) + 0.5 * (rc - rp) * x       # the affine radial grid
        dr = self.bg.delta_r(r)
        _, A0, A1, A2 = self._angular(n_u)
        Iu = np.eye(n_u)
        Dr = np.diag(dr)
        B0 = np.kron(R0, Iu) + np.kron(Dr, A0)
        B1 = np.kron(R1, Iu) + np.kron(Dr, A1)
        B2 = np.kron(R2, Iu) + np.kron(Dr, A2)
        return B0, B1, B2


class Teukolsky2DQNM(_Pencil2D):
    """WARNING (2026-09-11): built from kds_teukolsky's operator, which the
    local-solution oracle shows is wrong (a^2 w^2 missing from the separation
    constant, and more at Lambda > 0). Use knds_qnm2d.KNdS2DQNM(grav_only=True).

    Spin-weight ``s`` Teukolsky field on Kerr-de Sitter, fixed m, on (r, x).

    ``s = 2`` is gravitational. Every separated ingredient is the validated one
    from :mod:`bhsim.physics.kds_teukolsky` -- the radial matrices, and the
    angular operator term by term -- so a disagreement with that solver can
    only come from the separation itself, which is what this tests.
    """

    def __init__(self, M: float = 1.0, a: float = 0.0, lam: float = 0.02,
                 s: int = 2, m: int = 0):
        self.rad = KdSTeukolskyQNM(M, a, lam, s=s, ell=max(abs(s), abs(m)), m=m)
        self.bg = self.rad.bg
        self.a, self.lam, self.s, self.m = float(a), float(lam), int(s), int(m)
        self.alpha = lam * a * a / 3.0

    def _angular(self, n_u: int):
        """(x, A0, A1, A2) with the angular operator (including the
        separation-constant conversion) = A0 + w A1 + w^2 A2, acting on T,
        S = (1 - x)^k1 (1 + x)^k2 T."""
        a, m, s, al = self.a, self.m, self.s, self.alpha
        k1, k2 = abs(m + s) / 2.0, abs(m - s) / 2.0
        x = chebyshev_gauss_nodes(n_u)
        D = barycentric_diff_matrix(x)
        D2 = D @ D
        om = 1.0 - x * x
        q = 1.0 + al * x * x
        p = q * om
        dp = 2.0 * al * x * om - 2.0 * x * q
        g = -k1 / (1.0 - x) + k2 / (1.0 + x)
        dg = -k1 / (1.0 - x) ** 2 - k2 / (1.0 + x) ** 2
        # kds_teukolsky._angular_spectrum's V0, split by powers of xi = a w
        V00 = (-s * (1.0 - al) - 2.0 * al * x * x
               + (2.0 * s * al * m * x + s * s) / q
               - (1.0 + al) ** 2 * m * m / (q * om)
               - (1.0 + al) * (s * s + 2.0 * s * m * x) / om)
        V01 = -2.0 * (1.0 + al) * (s * x + m) / q
        V02 = (1.0 + al) ** 2 * x * x / q
        A0 = (np.diag(p) @ D2 + np.diag(2.0 * p * g + dp) @ D
              + np.diag(p * (dg + g * g) + dp * g + V00
                        + s * (1.0 - al)))          # the conversion's shift
        A1 = np.diag(a * V01 + 4.0 * a * m)             # ... and its a w m term
        A2 = np.diag(a * a * V02)
        return x, A0.astype(complex), A1.astype(complex), A2.astype(complex)

    def matrices(self, n_r: int, n_u: int):
        """(B0, B1, B2), dense, for (B0 + w B1 + w^2 B2) phi = 0 on the grid."""
        R0, R1, R2 = self.rad.matrices(n_r, 0.0)          # lambda_sep = 0
        r, _, _ = radial_grid(n_r, self.rad.r_plus, self.rad.r_cosmo, None,
                              "affine")
        Dr = np.diag(self.bg.delta_r(r))
        _, A0, A1, A2 = self._angular(n_u)
        Iu = np.eye(n_u)
        return (np.kron(R0, Iu) + np.kron(Dr, A0),
                np.kron(R1, Iu) + np.kron(Dr, A1),
                np.kron(R2, Iu) + np.kron(Dr, A2))
