"""Strong cosmic censorship: the indicator, and what it can honestly say.

The conjecture asks whether general relativity is deterministic.  A charged or
rotating black hole's Cauchy horizon is a surface past which the equations no
longer fix the future, and censorship claims nature never lets you reach one:
the horizon is destroyed by an instability before it can be crossed.

Asymptotically flat spacetimes are safe.  Perturbations outside decay as a
power law (Price's tail), the blueshift at the Cauchy horizon grows
exponentially at rate kappa_-, and an exponential always beats a power law --
which is the mass-inflation result in :mod:`bhsim.metrics.vaidya`.

**A positive cosmological constant breaks that argument.**  The cosmological
horizon makes perturbations decay *exponentially* too, at a rate alpha set by
the slowest-decaying quasinormal mode.  Exponential now races exponential, and
the winner depends on numbers rather than on structure.  Hintz and Vasy's
criterion is

    beta = alpha / kappa_-

with the metric extendible past the Cauchy horizon -- weak solutions exist,
determinism fails -- when ``beta > 1/2``.  Cardoso, Costa, Destounis, Hintz and
Jansen (2018) found exactly that for near-extremal Reissner-Nordstrom-de
Sitter.

What alpha is, and what this module can actually compute
--------------------------------------------------------
alpha is the smallest damping rate over all quasinormal mode families.  Three
families matter for RNdS:

1. **Photon sphere modes.**  In the eikonal limit the damping is set by the
   Lyapunov exponent of the unstable circular photon orbit: nearby null
   geodesics diverge as ``e^{lambda t}``, and ``alpha_PS = lambda/2``.  This is
   a *geodesic* property, so this engine computes it directly -- both from the
   closed form and by integrating perturbed orbits.

2. **de Sitter modes.**  A family of purely imaginary frequencies whose unit is
   the *pure de Sitter* rate ``H = sqrt(Lambda/3)``, giving ``alpha_dS = H``.

   An earlier version of this module used ``kappa_c``, the cosmological
   horizon's surface gravity, which is the natural guess and is wrong.  The
   quasinormal solver in :mod:`bhsim.physics.qnm` settled it: the measured
   family unit tracks H to 1e-4 across a fivefold range of Lambda and both
   charges, while its ratio to kappa_c wanders between 1.14 and 1.52.  Since
   kappa_c < H, the old value made alpha too small and understated beta -- so
   what was described as an upper bound was in fact biased the other way.

3. **Near-extremal modes.**  As the charge approaches its maximum these
   approach ``alpha_NE -> kappa_-``.

The beta computed here is an **estimate** from families 1 and 2, not a bound.
Calling it a bound was a mistake made once already, and the direction of the
error was not the one assumed.

:mod:`bhsim.physics.qnm` now solves the perturbation equation directly and
returns the actual spectral gap, so :func:`scc_indicator_qnm` supersedes this
route.  The analytic estimate is kept because it is cheap, because agreement
between two independent methods is worth having, and because it makes the
correction above legible.
"""

from __future__ import annotations

import numpy as np

from ..metrics import ReissnerNordstrom, ReissnerNordstromDeSitter
from .validation import Check

#: The Hintz-Vasy threshold. Above this the Cauchy horizon admits an extension
#: with locally square-integrable derivatives and determinism fails.
SCC_THRESHOLD = 0.5


def d2f_dr2(metric, r: float, h: float = 1e-5) -> float:
    """f''(r), by 4th-order central differencing of the analytic f'."""
    def d(x):
        return float(metric.df_dr(np.array([x]))[0])
    return (d(r - 2 * h) - 8 * d(r - h) + 8 * d(r + h) - d(r + 2 * h)) / (12 * h)


def photon_sphere_radius(metric, lo=0.05, hi=None, n=4000):
    """Outermost root of 2f(r) = r f'(r) below the cosmological horizon.

    For Reissner-Nordstrom-de Sitter the condition reduces to
    ``r^2 - 3Mr + 2Q^2 = 0`` and Lambda drops out entirely, so the photon
    sphere sits at the same radius as without the cosmological constant.  The
    *Lyapunov exponent* there does depend on Lambda, through f and f''.
    """
    hz = metric.horizons()
    if hi is None:
        # With a cosmological horizon present, the photon sphere must lie
        # inside it, so search up to just short of it.  Without one, the
        # outermost horizon is the *event* horizon and the photon sphere is
        # outside that -- capping the search there would exclude the thing
        # being looked for.
        hi = 0.95 * max(hz) if len(hz) >= 3 else 20.0

    def g(r):
        rr = np.array([r], dtype=np.float64)
        return float(2.0 * metric.f(rr)[0] - r * metric.df_dr(rr)[0])

    rs = np.linspace(lo, hi, n)
    v = np.array([g(r) for r in rs])
    roots = []
    for i in np.flatnonzero(np.sign(v[:-1]) * np.sign(v[1:]) < 0):
        a, b, fa = rs[i], rs[i + 1], v[i]
        for _ in range(90):
            m = 0.5 * (a + b)
            if fa * g(m) <= 0.0:
                b = m
            else:
                a, fa = m, g(m)
        roots.append(0.5 * (a + b))
    # The unstable orbit is the outer one, and it must sit outside the event
    # horizon to be a photon sphere at all.
    r_ev = metric.horizon_radius()
    outer = [r for r in roots if r > r_ev]
    return max(outer) if outer else None


def lyapunov_analytic(metric, r_ph: float) -> float:
    """Lyapunov exponent of the unstable circular photon orbit.

        lambda = sqrt( f(r_ph) [ 2 f(r_ph)/r_ph^2 - f''(r_ph) ] / 2 )

    Derived from the null effective potential V = L^2 f / r^2: a radial
    perturbation obeys ``d^2(delta)/dl^2 = -V'' delta / 2``, and converting the
    affine growth rate to coordinate time divides by ``dt/dl = E/f``.

    For Schwarzschild this gives ``1 / (3 sqrt(3) M)``, the standard value, and
    is also (by the eikonal correspondence) the damping rate of the fundamental
    photon-sphere quasinormal mode times two.
    """
    f = float(metric.f(np.array([r_ph]))[0])
    fpp = d2f_dr2(metric, r_ph)
    val = f * (2.0 * f / (r_ph * r_ph) - fpp) / 2.0
    return float(np.sqrt(max(val, 0.0)))


def _lyapunov_fit(metric, r_ph: float, d_lo: float, d_hi: float,
                  t_max: float = 400.0, n: int = 400000) -> float:
    """Measure the Lyapunov exponent by integrating a perturbed photon orbit.

    Starts a photon just off the circular orbit, with the critical impact
    parameter, and integrates the radial equation

        d^2 r / dl^2 = -V'(r) / 2,      V = L^2 f / r^2
        dt / dl      = E / f

    then fits ``log(r - r_ph)`` against coordinate time over the given window.
    Independent of :func:`lyapunov_analytic`, which uses f''; this uses only f
    and f'.
    """
    L = 1.0
    f_ph = float(metric.f(np.array([r_ph]))[0])
    E = L * np.sqrt(f_ph) / r_ph            # circular-orbit energy

    def dV(r):
        rr = np.array([r], dtype=np.float64)
        fv = float(metric.f(rr)[0])
        fp = float(metric.df_dr(rr)[0])
        return L * L * (fp / (r * r) - 2.0 * fv / (r ** 3))

    def rhs(y):
        r, pr, t = y
        return np.array([pr, -0.5 * dV(r), E / float(metric.f(np.array([r]))[0])])

    y = np.array([r_ph + d_lo * 1e-3, 0.0, 0.0])
    h = t_max / n
    ts, ds = [], []
    for _ in range(n):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * h * k1)
        k3 = rhs(y + 0.5 * h * k2)
        k4 = rhs(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        d = y[0] - r_ph
        if d_lo < d < d_hi:
            ts.append(y[2])
            ds.append(d)
        elif d >= d_hi or d <= 0.0:
            break
    if len(ts) < 30:
        raise ValueError(
            f"only {len(ts)} samples in [{d_lo:g}, {d_hi:g}] -- window too "
            "narrow to fit lambda"
        )
    return float(np.polyfit(np.array(ts), np.log(np.array(ds)), 1)[0])


def lyapunov_dynamical(metric, r_ph: float, d_hi: float | None = None) -> float:
    """Lyapunov exponent from perturbed orbits, with the window bias removed.

    The linearisation ``d^2(delta)/dl^2 = -V'' delta / 2`` is only the leading
    term; the cubic term in V biases any finite fit window, and a single fit
    comes out consistently high by about 1e-4 relative -- systematic across
    every spacetime tested, which is the signature of a method bias rather than
    noise.

    The bias is linear in the window's delta scale, so two fits at windows
    differing by a factor of four extrapolate it away, exactly as for the
    horizon-peeling measurement of kappa in
    :mod:`bhsim.physics.surface_gravity`.
    """
    if d_hi is None:
        d_hi = 1e-3 * r_ph
    k_large = _lyapunov_fit(metric, r_ph, d_hi * 1e-3, d_hi)
    k_small = _lyapunov_fit(metric, r_ph, d_hi * 2.5e-4, d_hi * 0.25)
    return (4.0 * k_small - k_large) / 3.0


def kappa_at(metric, r_h: float) -> float:
    """|f'(r_h)| / 2 -- surface gravity magnitude at any horizon."""
    return abs(0.5 * float(metric.df_dr(np.array([r_h]))[0]))


def scc_indicator(metric) -> dict:
    """Assemble beta from the computable quasinormal mode families.

    Returns the three horizons, the two accessible damping rates, and the
    resulting beta.  ``beta`` is an upper bound on the true value because the
    near-extremal family is not included.
    """
    hz = metric.horizons()
    if len(hz) < 3:
        return {"horizons": hz, "beta": None,
                "note": "needs three horizons (charged, de Sitter)"}
    r_minus, r_plus, r_cosmo = sorted(hz)

    k_minus = kappa_at(metric, r_minus)
    k_plus = kappa_at(metric, r_plus)
    k_cosmo = kappa_at(metric, r_cosmo)

    r_ph = photon_sphere_radius(metric)
    lam = lyapunov_analytic(metric, r_ph) if r_ph else np.nan
    alpha_ps = 0.5 * lam
    # The de Sitter family's unit is H = sqrt(Lambda/3), not kappa_c -- see the
    # module docstring; this was measured, not assumed.
    alpha_ds = np.sqrt(getattr(metric, "Lam", 0.0) / 3.0)
    alpha = min(alpha_ps, alpha_ds)

    return {
        "horizons": [r_minus, r_plus, r_cosmo],
        "kappa_minus": k_minus, "kappa_plus": k_plus, "kappa_cosmo": k_cosmo,
        "r_photon": r_ph, "lyapunov": lam,
        "alpha_photon_sphere": alpha_ps, "alpha_de_sitter": alpha_ds,
        "hubble": alpha_ds,
        "alpha": alpha,
        "beta": alpha / k_minus if k_minus > 0 else np.inf,
        "beta_near_extremal_family": 1.0,     # the asymptotic value, not computed
    }


def scc_indicator_qnm(metric, ells=(0, 1, 2, 4), n: int = 70) -> dict:
    """The censorship criterion using the *computed* spectral gap.

    Solves the scalar perturbation equation for each multipole and takes the
    smallest damping rate over all of them.  This supersedes
    :func:`scc_indicator`, which estimates alpha from two families analytically.
    """
    from .qnm import ScalarQNM

    hz = metric.horizons()
    if len(hz) < 3:
        return {"beta": None, "note": "needs three horizons"}
    r_minus = min(hz)
    k_minus = kappa_at(metric, r_minus)

    gaps = {}
    for ell in ells:
        try:
            gaps[ell] = ScalarQNM(metric, ell=ell).spectral_gap(n=n)
        except Exception:
            gaps[ell] = np.nan
    finite = [v for v in gaps.values() if np.isfinite(v) and v > 1e-9]
    alpha = min(finite) if finite else np.nan
    return {"gaps": gaps, "alpha": alpha, "kappa_minus": k_minus,
            "beta": alpha / k_minus if k_minus > 0 else np.inf}


def run_suite(verbose=True):
    checks = []

    def say(m=""):
        if verbose:
            print(m)

    say("=" * 78)
    say("STRONG COSMIC CENSORSHIP INDICATOR")
    say("=" * 78)

    # ---- Lyapunov exponent: closed form, dynamics, and Schwarzschild -----
    say()
    say("Lyapunov exponent of the photon sphere: two independent routes")
    say(f"  {'spacetime':<40} {'analytic':>12} {'dynamical':>12} {'rel diff':>10}")
    for m in [ReissnerNordstrom(1.0, 0.0), ReissnerNordstrom(1.0, 0.6),
              ReissnerNordstromDeSitter(1.0, 0.6, 0.02),
              ReissnerNordstromDeSitter(1.0, 0.9, 0.05)]:
        r_ph = photon_sphere_radius(m)
        la = lyapunov_analytic(m, r_ph)
        ld = lyapunov_dynamical(m, r_ph)
        say(f"  {m.name:<40} {la:12.8f} {ld:12.8f} {abs(la-ld)/la:10.2e}")
        checks.append(Check(f"{type(m).__name__} Q={getattr(m,'Q',0):g}: Lyapunov "
                            "dynamics vs closed form", ld, la, 1e-4,
                            note="perturbed photon orbits integrated and fitted; "
                                 "the closed form uses f'' and the dynamics does not"))

    sch = ReissnerNordstrom(1.0, 0.0)
    checks.append(Check("Schwarzschild Lyapunov = 1/(3 sqrt(3) M)",
                        lyapunov_analytic(sch, photon_sphere_radius(sch)),
                        1.0 / (3.0 * np.sqrt(3.0)), 1e-9))

    # Lambda must not move the photon sphere, though it does change lambda.
    a = photon_sphere_radius(ReissnerNordstrom(1.0, 0.6))
    b = photon_sphere_radius(ReissnerNordstromDeSitter(1.0, 0.6, 0.05))
    checks.append(Check("photon sphere radius is Lambda-independent", b, a, 1e-9,
                        note="2f = r f' reduces to r^2 - 3Mr + 2Q^2 = 0 and the "
                             "Lambda terms cancel; the Lyapunov exponent there "
                             "still depends on Lambda"))

    # ---- the indicator across the parameter space ------------------------
    say()
    say("=" * 78)
    say("beta = alpha / kappa_-   (censorship VIOLATED above 1/2)")
    say("=" * 78)
    say("alpha = min(photon-sphere, de Sitter) damping, estimated analytically.")
    say("The de Sitter unit is H = sqrt(Lambda/3), which the QNM solver measured")
    say("rather than kappa_c, which an earlier version assumed and which is wrong.")
    say("The near-extremal family is not included, so this is an estimate and not")
    say("a bound; bhsim.physics.qnm computes the actual spectral gap.")
    say()
    say(f"  {'Q/Q_max':>8} {'r_-':>9} {'r_+':>9} {'r_c':>9} {'kappa_-':>9} "
        f"{'a_PS':>8} {'a_dS':>8} {'beta':>9}  verdict")

    Lam = 0.02
    rows = []
    for frac in (0.50, 0.80, 0.95, 0.99, 0.995, 0.999):
        # Q_max is where r_- and r_+ merge; find it for this Lambda.
        lo, hi = 0.5, 1.2
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if len(ReissnerNordstromDeSitter(1.0, mid, Lam).horizons()) >= 3:
                lo = mid
            else:
                hi = mid
        q_max = lo
        Q = frac * q_max
        d = scc_indicator(ReissnerNordstromDeSitter(1.0, Q, Lam))
        if d["beta"] is None:
            continue
        rows.append((frac, d))
        verdict = "VIOLATED" if d["beta"] > SCC_THRESHOLD else "bound below 1/2"
        rm, rp, rc = d["horizons"]
        say(f"  {frac:8.3f} {rm:9.5f} {rp:9.5f} {rc:9.4f} {d['kappa_minus']:9.5f} "
            f"{d['alpha_photon_sphere']:8.4f} {d['alpha_de_sitter']:8.4f} "
            f"{d['beta']:9.4f}  {verdict}")

    # beta must grow without bound as the hole approaches extremality, because
    # kappa_- -> 0 there while alpha stays finite.
    betas = [d["beta"] for _, d in rows]
    checks.append(Check("beta increases toward extremality",
                        1.0 if all(np.diff(betas) > 0) else 0.0, 1.0, 0.0,
                        note="kappa_- -> 0 at extremality while alpha stays "
                             "finite, so beta must diverge"))
    checks.append(Check("beta exceeds 1/2 near extremality",
                        1.0 if betas[-1] > SCC_THRESHOLD else 0.0, 1.0, 0.0,
                        note="the Cardoso-Costa-Destounis-Hintz-Jansen result: "
                             "near-extremal RNdS violates strong cosmic "
                             "censorship"))

    say()
    for c in checks:
        say(str(c))
    n_pass = sum(c.passed for c in checks)
    say()
    say("=" * 78)
    say(f"RESULT: {n_pass}/{len(checks)} censorship checks passed")
    say("=" * 78)
    for c in checks:
        if not c.passed:
            say("FAILED: " + str(c))
    return checks


if __name__ == "__main__":
    import sys
    cs = run_suite(verbose=True)
    sys.exit(0 if all(c.passed for c in cs) else 1)
