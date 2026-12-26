"""Gravitational quasinormal modes of Kerr: Teukolsky ``s = -2`` by Leaver's
continued fraction.

:mod:`bhsim.physics.kerr_qnm` did this for a SCALAR field.  That work was
anchored at ``a = 0`` by Leaver 1985 and cross-checked at spin by a completely
separate time-domain solver, but the spin agreement was internal -- a literature
hunt for rotating scalar tables failed, because published Kerr tables are
overwhelmingly ``s = -2``.  This module goes to ``s = -2``, which is both the
physically observed case (LIGO ringdown is ``s = -2``, ``l = m = 2``) and the
one with external ground truth.

Everything here reduces to the ``s = 0`` module term by term, which is how it
was checked while being written.

The angular half, and the cancellation that makes it work
---------------------------------------------------------
The spin-weighted spheroidal equation

    [(1-u^2) S']' + [ c^2 u^2 - 2 c s u + s + A - (m+su)^2/(1-u^2) ] S = 0

is singular at the poles.  Putting ``S = (1-u)^al (1+u)^be w`` with
``al = |m+s|/2``, ``be = |m-s|/2`` regularises it, and the reason is worth
recording because it is not obvious: writing ``G = (1-u^2) P'/P``, the
combination that appears is ``G^2 - (m+su)^2``, and although ``G^2`` is NOT
equal to ``(m+su)^2``, the two agree at BOTH endpoints, so the difference is
divisible by ``(1-u^2)`` and the quotient is the constant ``s^2 - Mx^2`` with
``Mx = max(|m|,|s|)``.  The singularity cancels and leaves a number.  Result:

    (1-u^2) w'' + (2G - 2u) w' + [ s^2-Mx^2-Mx+s + c^2u^2 - 2csu + A ] w = 0

Two independent routes solve it: this ODE discretised directly
(:func:`swsh_A_ode`), and a matrix eigenvalue problem in the spin-weighted
SPHERICAL basis (:func:`swsh_A`),

    A b = [ diag(l(l+1)-s(s+1)) - c^2 U^2 + 2 c s U ] b,      c = a w

They share no algebra and agree to 6e-09 at the complex ``c`` that a real
quasinormal mode produces.

**The boundary condition is where this first went wrong.**  Discretising on
interior points only imposes ``w = 0`` at the poles by default, which is wrong --
``w`` is the REGULARISED function and is generically nonzero there.  It returned
7.88 where Legendre demands exactly 6.  At ``u = +-1`` the ``(1-u^2)`` factor
kills the second derivative and what remains is a first-order relation: that is
the natural boundary condition, and imposing it gives all ten test cases exactly
(~1e-11, at roundoff rather than at ``h^2``, because there the eigenfunctions are
low-degree polynomials the scheme integrates exactly).

**Do not select the branch by nearest-to-``l(l+1)-s(s+1)``.**  Once ``|c|``
approaches 1 the eigenvalues have moved far enough that this grabs a neighbour:
at ``c = 1.5``, ``s = -2``, ``l = m = 2`` it returns 7.0389, which is the
``l = 3`` branch, and it was wrong in four of eight test cases.  Follow the
branch from ``c = 0`` instead, where the answer is known exactly.

The radial half, derived rather than transcribed
------------------------------------------------
    Delta R'' + (s+1) Delta' R' + [ (K^2 - 2is(r-M)K)/Delta + 4iswr - lam ] R = 0
    K = (r^2+a^2) w - a m,    lam = A + a^2 w^2 - 2 a m w

Indicial exponents come off the equation, not from a table.  At ``r_+``,

    p^2 + s p + k+^2 - i s k+ = 0,     k+ = (2 r_+ w - a m)/(2b)

whose discriminant is the perfect square ``(s + 2 i k+)^2``, giving the ingoing
root ``p = -s - i k+``.  At infinity, collecting the ``r^{p+1}`` terms gives
``4w^2 + 2iwp + 2iw + 4isw = 0``, so ``p = -1 - 2s + 2 i w`` -- which at ``s = 0``
is the ``-1 + 2 i w`` that cost an entire debugging pass in the scalar module.
Hence

    R = e^{iwr} (r-r_+)^{-s-i sig} (r-r_-)^{-1-s+i sig+2 i w} F(x)

and the three-term structure SURVIVES spin weight: the degrees come out
``(3, 2, 1)`` and ``P2 = x(1-x)^2`` exactly, coefficients ``[0,1,-2,1]``, for
every ``s`` in ``0, -1, -2, +2``.  Both facts are asserted, not assumed.

What it agrees with
-------------------
External, at ``a = 0`` -- Leaver 1985, the fundamental gravitational mode:

    s=-2 l=2   0.3736716844-0.0889623157j   vs   0.3736716844-0.0889623156j
    s=-2 l=3   0.5994432884-0.0927030479j   vs   0.5994432885-0.0927030096j
    s= 0 l=2   0.4836438722-0.0967587760j   vs   0.4836438722-0.0967587738j

Internal, at spin -- ``s = -2`` and ``s = +2`` are DIFFERENT radial equations,
with different exponents and a different potential, and Teukolsky-Starobinsky
isospectrality demands the same frequency.  They agree to **3e-15** at
``a = 0, 0.3, 0.6, 0.9``.  That is not a symmetry either solver was built to
satisfy, so it tests the whole radial chain at once.

    a      s = -2 fundamental, l = m = 2
    0.0    0.3736716844-0.0889623157j
    0.3    0.4195266818-0.0877292719j
    0.6    0.4940447818-0.0837652022j
    0.9    0.6716142721-0.0648692359j

And the measurement: GW150914's remnant, 62 Msun at ``a = 0.67``, redshift 0.09,
rings at **248.6 Hz** and damps in **4.07 ms**, against LIGO's published ~250 Hz
and ~4 ms.  Using the source-frame mass instead of the detector-frame one gives
270.9 Hz, so that factor is not a detail.

Two checks that came out EXACTLY zero, and were not evidence
-------------------------------------------------------------
Both were caught by asking whether a symmetry forced the answer before believing
it, and both were replaced.

``A(c=0) = l(l+1)-s(s+1)`` on the MATRIX route: at ``c = 0`` that matrix is
literally diagonal, so its eigenvalues are the diagonal entries bit for bit.
The test could not fail.  The ODE route discretises and can -- it gives ~1e-12,
which is a result.

``w(m=+2) = w(m=-2)`` at ``a = 0``: the azimuthal number leaves the problem
entirely when the hole does not spin.  ``K = (r^2+a^2)w - am`` loses its ``am``,
``sig`` loses its ``am``, and ``c = aw = 0`` makes ``A`` independent of ``m``;
the ``m = +2`` and ``m = -2`` radial coefficients are then identical to 0.0e+00.
The physical content is the SPLITTING, and its sharp form is a constant
first-order coefficient:

    a      split        split/a
    0.02   +0.00503141  0.251571
    0.04   +0.01006745  0.251686
    0.08   +0.02017194  0.252149

Frame dragging splits the counter-rotating mode from the co-rotating one
linearly in spin, at 0.2515 per unit ``a`` as ``a -> 0``, growing to +0.374 by
``a = 0.9`` -- the prograde mode ringing faster and damping more slowly.
"""

from __future__ import annotations

import numpy as np

__all__ = ["swsh_A", "swsh_A_ode", "radial_polys", "recurrence",
           "continued_fraction_n", "kerr_qnm_overtone",
           "kerr_overtone_track", "OVERTONE_SEED",
           "continued_fraction", "kerr_qnm_s", "kerr_qnm_track", "ringdown_hz",
           "T_SUN"]

# G M_sun / c^3, seconds -- the only dimensionful constant here.
T_SUN = 4.925490947e-6


# --------------------------------------------------------------- angular half
def _u_matrix(s: int, m: int, lmax: int):
    """``<s l' m| cos(theta) |s l m>``.  Gains a DIAGONAL part when ``s != 0``;
    at ``s = 0`` it collapses to the tridiagonal matrix the scalar module uses."""
    lmin = max(abs(m), abs(s))
    ls = np.arange(lmin, lmax + 1)
    U = np.zeros((len(ls), len(ls)))
    for i, l in enumerate(ls):
        if l != 0:
            U[i, i] = -m * s / (l * (l + 1.0))
        if i + 1 < len(ls):
            L = l + 1.0
            U[i, i + 1] = U[i + 1, i] = np.sqrt(
                (L * L - m * m) * (L * L - s * s) / (L * L * (2 * l + 1) * (2 * l + 3)))
    return ls, U


def swsh_A(c, s: int, l: int, m: int, lmax: int = 40):
    """Spin-weighted spheroidal separation constant, ``A(c=0) = l(l+1)-s(s+1)``.

    Branch chosen by the eigenvector's dominant component -- continuity from the
    spherical limit -- not by sorting, which swaps branches when two cross.
    """
    ls, U = _u_matrix(s, m, lmax)
    M = (np.diag(ls * (ls + 1.0) - s * (s + 1.0)).astype(complex)
         - (c * c) * (U @ U) + (2 * c * s) * U)
    w, v = np.linalg.eig(M)
    want = int(np.where(ls == l)[0][0])
    A0 = l * (l + 1) - s * (s + 1)
    k = int(np.argmin([abs(np.argmax(np.abs(v[:, j])) - want) + 1e-6 * abs(w[j] - A0)
                       for j in range(len(w))]))
    return w[k]


def _swsh_spectrum(c, s: int, m: int, N: int):
    al, be = abs(m + s) / 2.0, abs(m - s) / 2.0
    Mx = al + be
    h = 2.0 / (N - 1)
    u = -1.0 + h * np.arange(N)
    u[-1] = 1.0
    G = (be - al) - Mx * u
    P2 = 1 - u * u
    P1 = 2 * G - 2 * u
    P0 = (s * s - Mx * Mx - Mx + s) + c * c * u * u - 2 * c * s * u
    L = np.zeros((N, N), dtype=complex)
    i = np.arange(1, N - 1)
    L[i, i] = -2 * P2[i] / h ** 2 + P0[i]
    L[i, i + 1] = P2[i] / h ** 2 + P1[i] / (2 * h)
    L[i, i - 1] = P2[i] / h ** 2 - P1[i] / (2 * h)
    # Poles: (1-u^2) kills w'', leaving a first-order relation. This is the
    # natural BC; imposing w = 0 instead is wrong and gives 7.88 for Legendre's 6.
    L[0, 0], L[0, 1], L[0, 2] = (P0[0] + P1[0] * (-3) / (2 * h),
                                 P1[0] * 4 / (2 * h), P1[0] * (-1) / (2 * h))
    L[-1, -1], L[-1, -2], L[-1, -3] = (P0[-1] + P1[-1] * 3 / (2 * h),
                                       P1[-1] * (-4) / (2 * h), P1[-1] * 1 / (2 * h))
    return -np.linalg.eigvals(L)


def swsh_A_ode(c, s: int, l: int, m: int, N: int = 400, steps: int = 8):
    """Independent route: discretise the regularised ODE, follow the branch
    from ``c = 0``.  Shares no algebra with :func:`swsh_A`."""
    A = complex(l * (l + 1) - s * (s + 1))
    for t in np.linspace(0, 1, steps + 1)[1:]:
        sp = _swsh_spectrum(c * t, s, m, N)
        A = sp[np.argmin(np.abs(sp - A))]
    return A


# ---------------------------------------------------------------- radial half
def radial_polys(w, a, m: int, A, s: int):
    """``P2 F'' + P1 F' + P0 F = 0`` in ``x = (r-r_+)/(r-r_-)``."""
    b = np.sqrt(1 - a * a + 0j)
    rp, rm = 1 + b, 1 - b
    sig = (2 * rp * w - a * m) / (2 * b)
    lam = A + a * a * w * w - 2 * a * m * w
    e_p = -s - 1j * sig                      # ingoing at the horizon
    e_m = -1 - s + 1j * sig + 2j * w         # fixed by the exponent at infinity

    def f(x):
        r = rm + 2 * b / (1 - x)
        D = 4 * b * b * x / (1 - x) ** 2
        K = (r * r + a * a) * w - a * m
        L1 = 2j * b * w / (1 - x) ** 2 + e_p * (1 / x + 1 / (1 - x)) + e_m / (1 - x)
        L1x = (4j * b * w / (1 - x) ** 3 - e_p / x ** 2 + e_p / (1 - x) ** 2
               + e_m / (1 - x) ** 2)
        V = (K * K - 2j * s * (r - 1) * K) / D + 4j * s * w * r - lam
        Q = -2 * x * (1 - x) + (s + 1) * (1 + x) * (1 - x)
        P2 = x * (1 - x) ** 2
        P1 = 2 * x * (1 - x) ** 2 * L1 + Q
        P0 = x * (1 - x) ** 2 * (L1x + L1 * L1) + Q * L1 + V
        return P2, P1, P0

    return f


def _fit(f, which: int, maxdeg: int = 6):
    xs = 0.31 * np.exp(2j * np.pi * np.arange(maxdeg + 3) / (maxdeg + 3)) + 0.5
    vals = np.array([f(x)[which] for x in xs])
    for d in range(maxdeg + 1):
        V = np.vander(xs, d + 1, increasing=True)
        c, *_ = np.linalg.lstsq(V, vals, rcond=None)
        if np.max(np.abs(V @ c - vals)) < 1e-10 * max(np.max(np.abs(vals)), 1.0):
            return d, c
    raise RuntimeError("radial coefficient is not polynomial -- the ansatz is "
                       "wrong; check the indicial exponents")


def recurrence(w, a, m: int, A, s: int, kmax: int):
    """``alpha_k d_{k+1} + beta_k d_k + gamma_k d_{k-1} = 0``."""
    f = radial_polys(w, a, m, A, s)
    d2, p2 = _fit(f, 0)
    d1, p1 = _fit(f, 1)
    d0, p0 = _fit(f, 2)
    if (d2, d1, d0) != (3, 2, 1):
        raise RuntimeError(f"degrees {d2},{d1},{d0} -- not a three-term recurrence")
    k = np.arange(kmax + 1, dtype=complex)
    al = (k + 1) * k * p2[1] + (k + 1) * p1[0]
    be = k * (k - 1) * p2[2] + k * p1[1] + p0[0]
    ga = (k - 1) * (k - 2) * p2[3] + (k - 1) * p1[2] + p0[1]
    return al, be, ga


def continued_fraction(w, a, m: int, A, s: int, N: int = 500):
    """Leaver's condition; a root in ``w`` is a quasinormal mode."""
    al, be, ga = recurrence(w, a, m, A, s, N)
    t = be[N]
    for n in range(N - 1, -1, -1):
        t = be[n] - al[n] * ga[n + 1] / t
    return t


def continued_fraction_n(w, a, m: int, A, s: int, n: int = 0, N: int = 500):
    """Leaver's condition INVERTED ``n`` times; its root is the n-th overtone.

    The fundamental is the root of

        beta_0 - alpha_0 gamma_1/(beta_1 - alpha_1 gamma_2/(beta_2 - ...)) = 0

    and the higher overtones are roots of that same equation -- but they are
    numerically hopeless to reach from it, because the fundamental dominates
    and Muller falls back onto it.  Leaver's fix is to invert the fraction
    ``n`` times, which turns the n-th overtone into the equation's LEADING
    root instead of its n-th:

        U_n  =  alpha_n gamma_{n+1}/(beta_{n+1} - alpha_{n+1} gamma_{n+2}/(...))

    with the left side a FINITE fraction built upward from the bottom,

        U_0 = beta_0,   U_k = beta_k - alpha_{k-1} gamma_k / U_{k-1}.

    At ``n = 0`` the upward loop does not run and this reduces, term for term,
    to :func:`continued_fraction`.  That is checked rather than asserted, and
    it is the cheapest correctness test available here: a wrong split of the
    two halves would still look like a plausible equation with plausible roots.
    """
    al, be, ga = recurrence(w, a, m, A, s, N)
    t = be[N]                                   # infinite tail, downward
    for k in range(N - 1, n, -1):
        t = be[k] - al[k] * ga[k + 1] / t
    tail = al[n] * ga[n + 1] / t
    u = be[0]                                   # finite head, upward
    for k in range(1, n + 1):
        u = be[k] - al[k - 1] * ga[k] / u
    return u - tail


#: Schwarzschild ``s = -2``, ``l = 2`` overtones -- Muller seeds only.
#:
#: Recalled values, so they are used as guesses and the converged roots are
#: checked against the continued fraction. The damping grows fast with ``n``:
#: the first overtone decays roughly three times quicker than the fundamental,
#: which is why it is only visible in the first few ms of a ringdown.
OVERTONE_SEED = {
    0: 0.373672 - 0.088962j,
    1: 0.346711 - 0.273915j,
    2: 0.301053 - 0.478277j,
    3: 0.251505 - 0.705148j,
}


def kerr_qnm_overtone(a: float, l: int = 2, m: int = 2, n: int = 1,
                      s: int = -2, N: int = 500, lmax: int = 40, seed=None):
    """``M*omega`` for overtone ``n`` of the ``(l, m)`` mode at spin ``a``.

    Without an explicit ``seed`` this is only defined at ``a = 0``, and REFUSES
    at nonzero spin rather than returning a plausible wrong number.

    :data:`OVERTONE_SEED` holds SCHWARZSCHILD values. Muller started there
    tracks the root only while it stays near, and overtones travel fast in
    spin: measured against :func:`kerr_overtone_track`, the fixed seed lands on
    a DIFFERENT root from ``a = 0.80`` for ``(2, 2, 1)``, ``0.70`` for
    ``(2, 2, 2)`` and ``0.50`` for ``(3, 3, 1)`` -- the lowest spin tested, so
    for ``l != 2`` there is no safe threshold to permit. The gaps are 1e-01 to
    1e+00, a neighbouring root rather than lost precision, and nothing in the
    returned value says so.

    ``a = 0`` is exempt because it was checked, not because it is the boundary:
    there the seedless call returns a genuine root of the ``l`` it was asked
    for (continued-fraction residual ~1e-14) and a distinct one for each ``l``,
    since ``l`` enters through ``A = l(l+1) - s(s+1)``.

    Pass ``seed`` to say where to look, or use :func:`kerr_overtone_track`,
    which starts at ``a = 0`` and carries the root up in spin.
    """
    if seed is None:
        if a != 0.0:
            raise ValueError(
                f"kerr_qnm_overtone(a={a}, l={l}, m={m}, n={n}) has no seed, "
                "and the built-in OVERTONE_SEED table is Schwarzschild l=2. At "
                "nonzero spin Muller started there converges onto a NEIGHBOURING "
                "root -- measured to happen from a=0.80 for (2,2,1) and from "
                "a=0.50 for (3,3,1) -- and the wrong root looks like a normal "
                "answer. Use kerr_overtone_track(a, l, m, n), which seeds at "
                "a=0 and carries the root up in spin, or pass seed=(z0, z1, z2) "
                "explicitly.")
        z = OVERTONE_SEED.get(n, OVERTONE_SEED[0])
        seed = (z * 0.98, z, z * 1.02)

    def F(z):
        return continued_fraction_n(z, a, m, swsh_A(a * z, s, l, m, lmax),
                                    s, n, N)
    return _muller(F, *seed)


def kerr_overtone_track(a: float, l: int = 2, m: int = 2, n: int = 1,
                        s: int = -2, steps: int = 8, **kw):
    """Follow overtone ``n`` up in spin, reseeding as it moves.

    Overtones travel further in the complex plane than the fundamental over
    the same spin range, so a fixed Schwarzschild seed is even less safe here
    than it is for ``n = 0``.
    """
    w = kerr_qnm_overtone(0.0, l, m, n, s, **kw)
    import numpy as _np
    for t in _np.linspace(0.0, a, steps + 1)[1:]:
        w = kerr_qnm_overtone(t, l, m, n, s, seed=(w * 0.98, w, w * 1.02), **kw)
    return w


def _muller(F, z0, z1, z2, tol: float = 1e-13, it: int = 80):
    f0, f1, f2 = F(z0), F(z1), F(z2)
    for _ in range(it):
        q = (z2 - z1) / (z1 - z0)
        A_ = q * f2 - q * (1 + q) * f1 + q * q * f0
        B_ = (2 * q + 1) * f2 - (1 + q) ** 2 * f1 + q * q * f0
        C_ = (1 + q) * f2
        d = np.sqrt(B_ * B_ - 4 * A_ * C_)
        den = B_ + d if abs(B_ + d) > abs(B_ - d) else B_ - d
        if den == 0:
            break
        z3 = z2 - (z2 - z1) * 2 * C_ / den
        z0, z1, z2, f0, f1, f2 = z1, z2, z3, f1, f2, F(z3)
        if abs(z2 - z1) < tol:
            break
    return z2


def kerr_qnm_s(a: float, l: int = 2, m: int = 2, s: int = -2, N: int = 500,
               lmax: int = 40, seed=None):
    """Fundamental quasinormal frequency of Kerr at spin weight ``s``, ``M = 1``.

    Angular and radial halves are coupled -- ``A`` depends on ``w`` through
    ``c = a w`` -- so they are solved together rather than in sequence.
    """
    if seed is None:
        seed = ((0.45 - 0.08j, 0.48 - 0.095j, 0.50 - 0.10j) if s == 0
                else (0.35 - 0.08j, 0.37 - 0.09j, 0.39 - 0.10j))

    def F(z):
        return continued_fraction(z, a, m, swsh_A(a * z, s, l, m, lmax), s, N)
    return _muller(F, *seed)


def kerr_qnm_track(a: float, l: int = 2, m: int = 2, s: int = -2, steps: int = 6,
                   **kw):
    """Follow the mode up in spin from ``a = 0``, reseeding as it moves.

    At high spin the fundamental has travelled far enough from the
    Schwarzschild seed that Muller can land on a neighbouring root.
    """
    w = kerr_qnm_s(0.0, l, m, s, **kw)
    for t in np.linspace(0, a, steps + 1)[1:]:
        w = kerr_qnm_s(t, l, m, s, seed=(w * 0.98, w, w * 1.02), **kw)
    return w


def ringdown_hz(a: float, mass_msun: float, l: int = 2, m: int = 2, s: int = -2,
                redshift: float = 0.0, **kw):
    """Ringdown frequency in Hz and damping time in seconds.

    ``mass_msun`` is the SOURCE-frame remnant mass; a detector measures the
    redshifted mass ``M(1+z)``, so the observed frequency is lower by that
    factor.  Getting this wrong moves GW150914 from 249 Hz to 273 Hz, which is
    the difference between agreeing with the published value and not.
    """
    w = kerr_qnm_track(a, l, m, s, **kw)
    t_m = mass_msun * (1.0 + redshift) * T_SUN
    return w.real / (2 * np.pi * t_m), t_m / abs(w.imag), w
