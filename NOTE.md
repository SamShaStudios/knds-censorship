# Strong cosmic censorship for gravito-electromagnetic perturbations of Kerr–Newman–de Sitter

*Sam Shannon. Computations 11–12 September and
24–25 December 2026; revised 26 December after two adversarial reviews and 28 – 29 December after a full rerun, a recount of
modes and a third method (§6). The scripts are named at
each step; §6 lists the stored raw data. Appendix A gives the full equations.*

**Conventions.** `G = c = M = 1`; fields go as `e^{−iωt + imφ}`, so a decaying mode has `Im ω < 0`
and damping `α = −Im ω`. `t` is the time coordinate of Carter's form of the metric, in which a
horizon at `r_h` has surface gravity `κ = |Δ_r′| / (2Ξ(r_h² + a²))`; `κ₋`, `κ₊`, `κ_c` belong to the
Cauchy, event and cosmological horizons. `Q_ext(a, Λ)` is the charge at which the first two merge.
`H = √(Λ/3)`.

---

## Summary

Coupled gravito-electromagnetic perturbations of Kerr–Newman–de Sitter (KNdS) are computed
directly, on equations derived here and checked numerically, to `5e-14`, against random exact local
solutions of the field equations. Four results, all numerical:

1. **Rotation ends the Reissner–Nordström–de Sitter (RNdS) censorship violation sooner than it
   does for a scalar field.** At `Λ = 0.02`, `Q/Q_ext = 0.995`, the ratio `β = α/κ₋` crosses `½`
   at `a ≈ 0.232`, against `0.330` for a massless scalar on the same backgrounds.
2. **The gap is set by the lowest co-rotating multipole, not by the eikonal family.** Up to spin
   `0.45` the damping *rises* with `m` from `m = 2`, so the violating region is smaller than the eikonal estimate
   (which gives the scalar's `0.330`). Sarkar et al. [10] already show the same ordering at
   `r₊/r_c = ½`; what is added here is a smaller hole (`r₊/r_c ≈ 0.1`) and the
   dependence on `m`.
3. **Rotation removes the stronger failures first.** This is for larger holes and higher charge than
   result 1: `Λ = 0.10`, `Q/Q_ext = 0.9995`. There the spherical case has `β > 2` (a `C²` extension);
   `β` falls below `2` at `a ≈ 0.098`, below `1` at `0.273` and below `½` at `0.347`.
4. **At fixed `Q/Q_ext` the violation does not survive `Λ → 0`, and at low spin the point where it
   ends is fixed by one formula.** Below `κ₋ = 4H` (`Λ_c = 3κ₋²/16`) the de Sitter electromagnetic
   dipole, damped at `2H`, restores censorship at every spin computed. Just above it, mode counts and
   disturbances evolved in time find no slower mode up to spin `0.240` at `Q/Q_ext = 0.995` and `0.349` at
   `0.999`, so there the crossing is the boundary. At higher spin the co-rotating `m = 2` mode restores censorship
   first (§4.4).

**Priority and prior art.** Sarkar, Gera, Chowdhury, Singha, Mundakkal Dasan and Chakraborty [10]
posted the first public computation of these coupled modes on 6 November 2026, by a different
(separated) formulation; this note was not public before that. The frequencies they tabulate
agree with the solvers here (§2). They find censorship violated at small rotation and restored at
large, and the near-extremal `ℓ = m = 2` mode crossing `β = ½` before the eikonal curve does, so the
broad forms of results 1 and 2 are theirs. Result 4 is **not new at `a = 0`**: Dias, Reall and
Santos [4] give the de Sitter frequencies (eq. 5.15), and map `β = ½` through the region those modes
dominate (Fig. 8). Nor is the *mechanism* new with spin. Casals and Marinho [11] map scalar and
spin-½ fields on KNdS at `ΛM² = 0.02`; in their scalar map (Fig. 2) the `β = ½` curve runs through
the de Sitter-dominated region up to `a/M ≈ 0.03` (read off the figure). The approximate frequencies
they use for that family, damping `(ℓ+1+n)L/(L²+a²)` with `L² = 3/Λ`, put at `ℓ = 1`, `n = 0`, already
give `2H` up to a factor `1 + Λa²/3`. Davey, Dias and Sola Gil [1] report "very small regions" at
`r₊/r_c < 0.1` where the scalar de Sitter modes dominate with `β < ½`, without mapping them.

What we have not found published is the *coupled gravito-electromagnetic* threshold with spin: the
measured `κ₋ = 4H` crossing, the test that nothing slower competes just above it, and the spin at
which it stops being the boundary (§4.4). The other coupled computation [10] tabulates a few modes
of smaller holes (`r₊/r_c` down to about 0.02), but its censorship analysis is at `r₊/r_c = ½`; it
states that there the de Sitter modes "do not play any role in SCC", and announces further work on
that family.

*The search (25 December 2026).* INSPIRE citation lists of ten papers ([1], [2], [4], [5], [10],
[11], Hod's near-extremal KNdS study [12], and the separations [13–15]), the arXiv listing for
"Kerr-Newman-de Sitter", and four web searches; titles screened, 26 papers downloaded and searched
in full text for censorship and de Sitter modes. It would miss work that cites none of these, or
that is too recent to be indexed. "Not found" is not "first".

Besides [10], the coupled equations have been separated by Hintz [13] for Kerr–Newman, extended to
de Sitter by Yoshida [14] and Zhao [15] (October 2026). Neither [14] nor [15] reports a KNdS spectrum.

Furugori, Kubo, Motohashi and Yoshida [16] (September 2026) derive the de Sitter frequencies on KNdS at
small `Λ` analytically, for uncoupled fields. Without field charge their leading order (eq. 4.43) is
damping `(ℓ+1+n)H` whatever the spin, so for an uncoupled electromagnetic field at `ℓ = 1`, `n = 0` it is
already `2H`. They set the coupled perturbations aside as a separate problem (§3.2) and do not discuss
censorship.

Davey, Dias and Sola Gil [1], who mapped the scalar case across the KNdS parameter space, write of
the gravito-electromagnetic sector that "only an exact computation could address" how far the
violation extends. They say it "seems natural to expect" the eikonal approximation to be good there
too, and that "if this is indeed the case" the eikonal surface should mark the boundary.

**On the direction of the claims.** `β` here is a minimum over the modes the solvers found. If the
mode that sets it is genuine, it is an **upper bound**: a missed slower mode can only lower it. So
`β < k` (no `C^k` extension) needs one genuine mode, while a reported violation needs the absence of
any slower one, and is the weaker claim. "Genuine" is not free: §3 lists spurious slow modes that
would have faked censorship. None of this is a proof.

---

## 1. Background

With `Λ > 0` perturbations outside the black hole decay exponentially, so the competition at the
Cauchy horizon is exponential against exponential and the answer is a number rather than a
structure. The criterion [2,3] is

    β = α / κ₋ ,        α = the spectral gap (slowest decay rate)

and Christodoulou's formulation of strong cosmic censorship fails when `β > ½`: the perturbation can
then be extended across the Cauchy horizon as a *weak* solution (locally square-integrable first
derivatives). A merely continuous extension exists for any `β > 0`, so `½` is not the edge of
extendibility as such. An extension of class `C^k` needs `β > k`; `C²`, where curvature and tidal
forces stay finite, is the more worrying failure [4].

RNdS violates the criterion near extremality; four-dimensional Kerr–de Sitter respects it [5].
KNdS interpolates between them, and its **scalar** sector is mapped in [1]. For gravitational
waves the problem does not separate: a gravitational perturbation drives an electromagnetic one
and back.

---

## 2. The equations, and why they can be trusted

The `Λ = 0` Kerr–Newman coupled system is Dias, Godazgar and Santos's pair of equations for
`ψ₋₂ = r̄*⁴Ψ₄` and `ψ₋₁ = r̄*³(2Φ₁Ψ₃ − 3Ψ₂Φ₂)/(2√2Φ₁)` [6]. Its de Sitter generalisation is
obtained here by carrying the Chandrasekhar-form operators onto Carter's tetrad [9]:

    D_j = ∂_r + iK_r/Δ_r + jΔ_r′/Δ_r ,    K_r = Ξ(am − (r²+a²)ω)
    L_j = √Δ_θ ∂_θ + K_θ + j(√Δ_θ sinθ)′/sinθ ,    K_θ = Ξ(m/sinθ − aω sinθ)/√Δ_θ

with `Δ → Δ_r`, `ia sinθ → ia sinθ√Δ_θ`, `−6iωr̄ → −6iΞωr̄`, `α±` unchanged, **plus `−2ΛΣ` on
the `ψ₋₂` row and `−4ΛΣ` on the `ψ₋₁` row**. Every symbol and both equations are written out in
Appendix A. Implementation: `bhsim/physics/knds_qnm2d.py`.

Rather than trust a transcription, the system is checked against the field equations themselves.
The **jet oracle** (`bhsim/physics/np_oracle.py`) builds random *exact local solutions* of the
linearised Einstein–Maxwell–Λ equations as Taylor jets at a point, forms the gauge-invariant
Newman–Penrose scalars from each, and measures how far a candidate operator is from annihilating
that space. No eigenvalue solve and no reference table is involved.

| check | result |
|---|---|
| exact local identity at a generic point (`a = 0.8, Q = 0.4, Λ = 0.1`) | `5.1e-14` |
| `a → 0` vs Chandrasekhar's RN potentials [7] in de Sitter (independent 1D solver) | `1.3e-8` |
| `Λ → 0` Richardson extrapolation onto Leaver's Kerr values [8] | `1.5e-5` |
| the two spin-sign systems at `Λ = 0`, independently transcribed | `7e-9` |
| the `ℓ = 1` dipole, spherical solver against the coupled system | `5.2e-8` |
| four frequencies tabulated in [10], this 2D solver | `2e-9 – 2e-6` |

**Discretisation.** Chebyshev collocation in `(r, cos θ)` simultaneously, no separation constant,
with the horizon, infinity and pole behaviours factored out analytically and an inverse radial map
`z = (1/r₊ − 1/r)/(1/r₊ − 1/r_c)`. The quadratic pencil is linearised and solved densely.

**A second method, sharing nothing with the first** (25 December 2026,
`bhsim/physics/knds_separated.py`). [10] separate the coupled problem into first-order radial and
angular equations. Their printed formulas were checked before use: the separation identities
(their T1–T3) hold at random points to rounding, and to `1e-10` where a finite difference enters.
The radial equation is then solved by horizon series and ODE integration, in a gauge that removes
their `√Δ₀` and its branch point just inside `r₊`. The result is a function `W(ω)`, analytic, zero
exactly at the modes. **The winding number of `W` round a region counts the modes inside it**, so
"no slow mode" becomes a computed zero instead of an unsuccessful search.

| check of the second method | result |
|---|---|
| four frequencies tabulated in [10], `Λ = 3/15²` and `3/40²` | `4e-10 – 2e-9` |
| their separation constants, two modes | all nine printed decimals, to `5e-9` |
| 2D solver, `2H` mode, `a = 0.2`, `Λ = 0.0028`, `m = 1` | `0.000187 − 0.061102i` in both |
| 2D solver, co-rotating `m = 2` mode, same hole | `2.4e-6` |
| 2D solver, the `β = 0.547` gap at `Λ = 0.01` | `0.5468` |
| all 381 frequencies of [10], Tables IV and V, that carry no dagger | 369 within `1e-6`, all within `1e-5` |

[10] print six decimals and put a dagger on 33 more, where their two grids differ by over `1e-5`; of those, 26 agree within `1e-5` and the
worst is off by `1.5e-3` (`scripts/knds_published.py`, `out/knds_published/`). Those holes have `r₊/r_c = ½`.

This is numerical evidence, not proof: the winding is evaluated in double precision, over a finite
range of frequency, `m` and angular branch.

**A third method: let the disturbance evolve** (29 December 2026, `bhsim/physics/knds_timedomain.py`). The first
two methods assume a frequency and impose what a mode does at each horizon. Here random smooth data are stepped
forward in time on slices that cross both horizons, so there is no boundary condition to choose, and the decay is
read off what is left. It starts from the unseparated first-order equations of [10], coded separately, so it shares
those equations with the second method but not the separation, the solver or the search for zeros.

| check of the third method | result |
|---|---|
| a frequency tabulated in [10], `Λ = 3/15²`, from the generator of the time steps | `4e-10` |
| 21 frequencies tabulated in [4], Table 1, spherical hole (each family on the grid that resolves it) | all within `1e-4` |
| the `2H` dipole 1% above the crossing, `a = 0.2`, `Q/Q_ext = 0.995` | `β = 0.50252`, against `0.50251` for `2H` |

---

## 3. Numerical hygiene

Nine traps; `checks.py` keeps watch on the first, second and fourth.

**The `α₋` pole.** `1/α₋ = 3(r̄²M − r̄Q²) − Q²r̄*` vanishes at `r = 4Q²/3` — a whole sphere at
`a = 0`, harmless, but an isolated point **on the equator** once the hole spins, inside the
domain. Beside it the grid invents weakly damped modes. At `a = 0.2`, `Q/Q_ext = 0.995`, two of
them converged to six figures across `n_r = 56, 72, 88` and would have put `β` at `0.139` instead
of `0.540` — erasing the violation. They are *angular* artefacts: `−0.0175i` at `n_θ = 12`,
`−0.052i` at 14, `−0.087i` at 16, and at `n_θ = 10` a **growing** `+0.0174i`, a fake instability.
Physical modes moved by `1e-7` across the same grids.

> **Modes are accepted only across grids that differ in both `n_r` and `n_θ`.** A filter that
> varies one axis cannot see an artefact tied to the other.

**More resolution that makes things worse.** On one long radial domain, at `Λ = 0.02` where
`n_r = 56` against `72` pins the gap to `1e-8`, a track across `n_r = 110, 140, 170` disagrees by
`7e-4` — spectral-differentiation roundoff, not missing resolution — and below `Λ = 0.005` nothing
confirms. The cure is to cut the radius into two or three sub-domains of modest degree, joined by
continuity of the value and its derivative (`KNdS2DQNM(..., splits=(0.2, 0.6))`). The `Λ = 0.02`
gap then returns to `1e-7`, and small `Λ` resolves independently of where the cuts sit.

**A false instability at the edge of resolution.** At `Q/Q_ext = 0.9999`, `Λ = 0.10`, the rotating
scan returns growing modes at *every* spin (rates 0.43–0.79) that pass the two-resolution filter.
They include `a = 0`, where the spherical case is known to be linearly stable. The tell is
uniformity: a physical instability does not switch on at every spin at once with the same
magnitude. That slice is excluded rather than reported.

**A branch trap.** Chandrasekhar's RN potentials come in a pair `q₁,₂ = 3M ± √(9M² + 4Q²μ²)`,
`μ² = (ℓ−1)(ℓ+2)`. At `ℓ = 1` the discriminant degenerates to `6M` and `0`; the physical
**electromagnetic dipole** is the `q = 0` branch, the one that reduces to the test-field `f·2/r²`
at zero charge. The other is the `ℓ = 1` Regge–Wheeler potential, which carries no dynamics, though
its modes look perfectly reasonable. The guard: the coupled system, which contains the dipole, must
reproduce it, and does to `5.2e-8`.

**The pole artefact again, near `ω = 0`.** Just above the thresholds of §4.4 the 2D solver returned
slow candidates at `m = 0, 1` (`β` down to `0.017`) that repeat to `1e-6 – 5e-10` between the grids
`(40, 12)` and `(48, 12)`. Those share `n_θ = 12`; no grid with `n_θ = 14, 16, 18` has them, and the
mode count there is zero.

**A winding number can alias.** The horizon phases of `W` turn at about `ln(ω/κ_c)/κ_c`, hundreds
of radians per unit frequency at small `Λ`. A step of nearly `2π` looks like no step. The tell is
the same count on every angular branch. Every step must therefore match the logarithmic derivative
of `W` measured at both of its ends; all counts quoted passed that test.

**A series summed too far out gives modes that do not exist.** The solver starts from a series at each
horizon. Summed at 1/2.4 of its safe radius, it loses digits to cancellation as `|Re ω|` grows. At
`Λ = 0.10`, `Q/Q_ext = 0.9995`, `a = 0.34`, `m = 6`, the count to `|Re ω| = 3` returned 40 modes with
`β < ½`; there are none. The step test above cannot see this, because the wrong `W` is smooth. The
equations come in two spin sectors `ς = ±1` with the same modes, and `W₊/W₋` is constant along a
branch, so its drift measures the error (`scripts/knds_sector_agreement.py`). With the old settings the
drift there is 11, and with the series summed at half that radius and a tighter tolerance it is under `1e-6`. At
`Q/Q_ext = 0.999` the old wide counts of §4.4 were in the bad range too, although their zeros turned out
right; all have been redone. At 67 settings that cover or sit beside the counts not redone, the drift is
at most `5e-3`, where a count needs well under 1. The drift is sampled, on four branches.

**A fit returns waves that are not there.** Near an edge two dozen modes decay almost alike. Fitting that many
exponentials to the late signal of the third method also gave slow ones, down to `β = 0.40` where the gap is
`0.527`. In the three cases taken apart they held under `0.1%` of the signal and changed from one time window to the next. A real slower mode
cannot stay small: it outlives the rest. So every run was repeated to twice the time, where none appeared, and
what holds under 1% of the signal at the end is not reported.

**The simulation has artefacts of its own.** Fields of spin weight 1 need one angular node more than those of
weight 2 when `|m| < 2`; on a common grid, false slow and growing modes appear. One more slow artefact sits at the
angular cutoff. Both move with the grid while the modes stay put. The first is removed by the extra node, the
second by damping the two highest angular degrees, which moves the modes by about `1e-6`.

---

## 4. Results

### 4.1 Rotation ends the violation, sooner than for a scalar

`Λ = 0.02`, charge at `Q/Q_ext = 0.995` of extremal for each spin, minimised over `m = 0…6` with
the complete spectrum at each, dipole included (`scripts/knds_gravito_em_scan.py`):

| spin a | 0 | 0.1 | 0.2 | 0.22 | 0.24 | 0.3 | 0.45 | 0.6 | 0.75 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|---|
| β, gravito-EM | **0.673** | **0.622** | **0.540** | **0.516** | 0.490 | 0.408 | 0.343 | 0.373 | 0.406 | 0.443 |
| β, scalar, `ℓ ≤ 8` | **0.690** | **0.664** | **0.616** | — | — | **0.553** | 0.438 | 0.395 | 0.412 | 0.446 |

Bold is `β > ½`. The edge is `a ≈ 0.232`, confirmed on three grids and by a separate recomputation
(`0.2325`). At `a = 0` the coupled solver reproduces the spherical value `0.6729`. At spin `0.2` and below,
the highest `m` (`5, 6` at `0` and `0.1`; `6` at `0.2`) did not converge on both grids and are not included.

In the scalar row, many modes with `|m|` well below `ℓ` (`m = 0` above all) did not converge and are not
included; its minimum is at `m = −ℓ` for every `a > 0`. The row stops at `ℓ = 8` and by itself would put the scalar edge near `0.37`. The scalar edge
is set by the opposite limit: its co-rotating family falls *towards* the short-wavelength value as `ℓ`
grows. That value follows from the unstable photon orbits (`scripts/knds_eikonal.py`), is common to
both fields, and is smallest for the equatorial prograde orbit at every point examined:

| spin a | 0 | 0.1 | 0.2 | 0.3 | 0.45 | 0.6 | 0.75 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| β, `ℓ → ∞` | 0.708 | 0.660 | 0.604 | 0.527 | 0.405 | 0.385 | 0.410 | 0.445 |

It crosses `½` at `a = 0.330`, which is the scalar edge quoted.

### 4.2 The mechanism, and why low `m` sets it

| a | 0 | 0.1 | 0.2 | 0.3 | 0.45 | 0.6 | 0.75 | 0.9 |
|---|---|---|---|---|---|---|---|---|
| α/κ₊ | 1.015 | 0.933 | 0.796 | 0.585 | 0.467 | 0.477 | 0.485 | 0.492 |
| κ₊/κ₋ | 0.663 | 0.667 | 0.679 | 0.697 | 0.736 | 0.783 | 0.837 | 0.901 |
| Re ω/(mΩ_H) | — | 2.77 | 1.55 | 1.21 | 1.06 | 1.04 | 1.02 | 1.006 |

At `a = 0` the gap is the **photon-sphere** mode with `α ≈ κ₊`, more than the `κ₋/2` censorship
needs. As the hole spins the gap becomes the **co-rotating near-horizon mode**: `α/κ₊ → ½` and
`Re ω → mΩ_H`. Since `β = (α/κ₊)(κ₊/κ₋)` and `κ₊/κ₋ < 1`, censorship follows — the same factoring
that settles the uncharged rotating case.

Up to `a = 0.45` the damping *rises* with `m` from `m = 2`: at `a = 0.3`, `α = 0.0411, 0.0473, 0.0497, 0.0509, 0.0515` for
`m = 2…6`, towards the short-wavelength limit `0.0531`. **The gap is the lowest co-rotating
multipole** there, so the violating region is smaller than the eikonal surface would place it. From
`a = 0.6`, far inside the censored region, `m = 2, 3, 4` are nearly degenerate and `m = 3` is lowest, by up
to 0.14%; the last row of the table is for the mode that sets the gap. The eikonal surface gives the edge as `0.330`, against `0.232` computed. [1] expected it to mark the boundary for this
sector if the approximation held; it does not. [10] shows the same at `r₊/r_c = ½`, `ℛ = 0.998`,
where their near-extremal `ℓ = m = 2` mode crosses `β = ½` well before the eikonal curve.

### 4.3 Where the violation lives

Edge spin `a*` at which `β` crosses `½`, `Λ = 0.02`:

| Q/Q_ext | 0.990 | 0.9925 | 0.995 | 0.9975 | 0.999 |
|---|---|---|---|---|---|
| β at a = 0 | 0.435 | 0.524 | 0.673 | 1.009 | 1.675 |
| edge spin a* | none | 0.066 | 0.232 | 0.307 | 0.346 |

A lens in the charged corner: charge above `≈ 0.9918` of extremal, spin below `a*`, which
has reached `0.346` at the highest charge sampled. Each edge is interpolated between computed spins at
most `0.02` apart that bracket it. The second method (§2) puts the four edges at `0.0660`, `0.2324`,
`0.3072` and `0.3461`, its frequencies within `5e-7` of the first. It also counts the modes with
`β < ½` at the bracketing spins (`scripts/knds_edge_check.py`): none at the lower spin for
`m = 0 – 6`, and at the higher spin exactly one, at `m = 2`. The counts run to `|Re ω| = 1.25` for
`m = 0 – 3` and to `3` for `m = 4 – 6`, where both sectors give the same number. The third method, evolved at the
two bracketing spins of each edge and of the one in §4.5 for `m = 0 – 8`, agrees: what is left at late times has
`β < ½` only at the higher spin, only at `m = 2`. **At this `Λ`, every sampled configuration that
violates the criterion is both nearly extremally charged and slowly rotating.**

### 4.4 `Λ`-dependence

Halving `Λ` to `0.01` moves the `0.995` edge from `0.232` to `0.237` — about 2%:

| a | 0.1 | 0.2 | 0.24 | 0.3 |
|---|---|---|---|---|
| β at Λ = 0.02 | 0.622 | 0.540 | 0.490 | 0.408 |
| β at Λ = 0.01 | 0.627 | 0.547 | 0.496 | 0.412 |

**At fixed `Q/Q_ext` it does not survive `Λ → 0`.** A radial grid cut into sub-domains (§3)
resolves small `Λ`, and below about `0.005` the gap is taken over by the **de Sitter electromagnetic
dipole**. Its damping is `2H = 2√(Λ/3)` to the accuracy measured (`α/2H = 1.00002–1.00008` at
`a = 0`, for the four `Λ` below) and vanishes with `Λ`. Censorship returns once `2H < κ₋/2`:

    Λ_c = 3κ₋² / 16  ≈ 0.0028   (Q/Q_ext = 0.995)

| Λ | 0.005 | 0.0032 | 0.0025 | 0.002 |
|---|---|---|---|---|
| β at a = 0 | 0.669 | 0.533 | 0.471 | 0.421 |

The straddle brackets the prediction. A scalar's de Sitter mode is the monopole at `H`, so its
threshold is `3κ₋²/4` — **four times higher** at equal `κ₋`. The gravitational violation outlasts
the scalar's, then ends the same way, with the violating charges crowding toward extremality as `Λ`
shrinks.

**With spin** (24–25 December 2026). Of 122 points at four spins and three charges, 120 converged,
and at those the dipole's damping is `2H` to within `3.4e-4` (`scripts/knds_ds_threshold.py`). The
other two, both at spin 0.45 with `m = 1`, are not used. `2H` is a
measured value here, not an identity: in this time coordinate the pure de Sitter mode is damped at
`2H/(1 + Λa²/3)`, up to `5.4e-4` lower on this grid, and the hole's mass shifts it back by a
similar amount. `κ₋` is taken in the same time coordinate, so `β` is unaffected. The measured
crossings, interpolated linearly in `√Λ`, match `κ₋(a, Q, Λ) = 4√(Λ/3)` to `0.05%` in the 23 of 24
cases (spin, charge, `m = 0` or `1`) where two converged samples bracket the crossing
(`scripts/knds_ds_threshold_compare.py`). The *predicted* values, from that formula:

| `Λ_c` predicted | a = 0.1 | 0.2 | 0.3 | 0.45 |
|---|---|---|---|---|
| Q/Q_ext = 0.990 | 0.00643 | 0.00573 | 0.00474 | 0.00315 |
| 0.995 | 0.00272 | 0.00244 | 0.00205 | 0.00139 |
| 0.999 | 0.000435 | 0.000394 | 0.000336 | 0.000236 |

*Below* `Λ_c` this one mode, seen by both methods, gives `β < ½`, so censorship holds whatever else is
in the spectrum. *Above* it, censorship fails only if no slower mode exists. That is what the counts test. Number of
modes with `β < ½`, 1% above each crossing, `|Re ω| < 1.25`, the 12 lowest angular branches
(`scripts/knds_mode_count.py`):

| Q/Q_ext | spin | m = 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|---|
| 0.995 | 0.10, 0.20, 0.22, 0.24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.995 | 0.26, 0.28 | – | 0 | **1** | 0 | 0 | – | – |
| 0.999 | 0.10, 0.20, 0.30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.999 | 0.35, 0.40 | 0 | 0 | **1** | 0 | 0 | – | – |
| 0.999 | 0.45 | 0 | 0 | **1** | **1** | 0 | – | – |

As positive controls, about 15% above the crossings (`Λ = 0.0031, 0.0028` at `0.995`; `0.0005, 0.00045,
0.00039` at `0.999`), lowering the floor past the dipole's `β` (`0.534 – 0.539`) turns the zeros at
`m = 0, 1` into exactly 1, at both charges; so does the `β = 0.547` gap at `Λ = 0.01`. The counted
strip runs up to `Im ω = +0.12`, so the zeros also exclude growing modes in that range.

**High `m`.** The frequency of the co-rotating photon-sphere modes grows as roughly `0.3 (m + ½)`,
so from `m ≈ 4` they lie above `|Re ω| = 1.25` and the table's zeros at `m = 4 – 6` do not test them.
Two further checks do:

- *Counts to `|Re ω| = 3`, 18 angular branches*, at the seven points of the table where every count is
  zero (spins `0.10, 0.20, 0.22, 0.24` at `0.995`; `0.10, 0.20, 0.30` at `0.999`): **zero in all 21 runs at
  `m = 4, 5, 6`**. At `m = 8`, to `|Re ω| = 3.5`, all seven are zero; for the two at `0.999`
  where `W` used to overflow (`a = 0.20, 0.30`), in both sectors.
  With the floor lowered to `β = 0.75` at `a = 0.2`, `0.995`, the same runs count 15 modes at `m = 4` and
  11 at `m = 6`, and at `a = 0.3`, `0.999` with floor `1.3`, 3 at `m = 4`: they do see such modes.
  The runs at `0.999` were redone with the corrected settings of §3, and both sectors give the same numbers.
  The controls rest on one sector; the other is inaccurate at such strong damping and did not finish.
- *The short-wavelength limit* `ℓ → ∞` (`scripts/knds_eikonal.py`), minimised over orbit inclination,
  that is over `m/ℓ`; so it also covers high `ℓ` at low `m`, whose frequencies leave the counted range
  too. The minimum is always the equatorial prograde orbit, and every value is above `½`:

| | a = 0.10 | 0.20 | 0.22 | 0.24 | 0.30 | 0.35 |
|---|---|---|---|---|---|---|
| β, `ℓ → ∞`, Q/Q_ext = 0.995 | 0.673 | 0.618 | 0.604 | 0.590 | – | – |
| β, `ℓ → ∞`, Q/Q_ext = 0.999 | 1.668 | 1.487 | – | – | 1.205 | 1.009 |

**Between those spins** (29 December 2026, `scripts/knds_spin_sweep.py`). The same count, 1% above the crossing, at
29 spins `0.02` apart: `a = 0.02 – 0.24` at `0.995` and `0.02 – 0.34` at `0.999`, for `m = 0 – 8`, to `|Re ω| = 3`
(`3.2, 3.6` at `m = 7, 8`), 18 angular branches. The floor is raised to `β = 0.55`. Modes move continuously with
spin, so one that dips below `½` between two of these spins must cross the band `0.50 – 0.55` and be back above it
within `0.02`, a change of `0.10` in `β`. At `0.995` the slowest mode of each `m` changes by at most `0.027` in one
step. At `0.999` the margin is weaker: from `a = 0.3` the co-rotating modes fall by up to `0.13` in one
step, though always downwards. All 261 counts gave an answer:

- `m = 0, 1`: exactly one mode at every spin, the `2H` dipole.
- `m = 2`: none, except one at `a = 0.22, 0.24` (`0.995`) and `0.34` (`0.999`): the co-rotating mode on its way down,
  at `β = 0.527, 0.500, 0.526`.
- `m = 3 – 8`: none.

At seven of the spins (`0.10, 0.20, 0.24` and `0.10, 0.20, 0.30, 0.34`) the counts go on to `m = 9 – 12`, to `|Re ω| =
0.4(m + 1)`, and are zero. The other sector repeats `a = 0.20` at `0.995` and `0.30` at `0.999` for `m = 0 – 8` with the
same numbers. Two controls at `m = 12` with the floor at `β = 0.75` and `1.6` see 15 and 11 modes.

**In time.** The third method (§2) was run at the same 29 spins, `m = 0 – 8`, from random data to `T = 1600`
(`scripts/knds_ripples.py`). No signal fades slower than the slowest eigenvalue of its own equations by more than
`1.6e-4` of `β`, and none of those eigenvalues lies below `½`: the lowest is the `2H` dipole at `m = 0, 1` and, at spin
`0.24`, `0.995`, the `m = 2` mode at `β = 0.5004`. It has its own limit: at `0.999` some slower modes, all with
`β > 0.75`, are excited so weakly that the signal has not reached them by then. There the eigenvalues show them and the
signal does not.

Followed along the crossing in spin (`scripts/knds_boundary_end.py`), the co-rotating `m = 2` mode
falls through `β = ½` at **`a = 0.240`** for `Q/Q_ext = 0.995` and **`a = 0.349`** for `0.999`. The 2D
solver gives `0.240` for the first. It does not resolve the second (`Λ ≈ 3e-4`); there the `Λ = 0`
Kerr–Newman solver, whose neglect of `Λ` shifts `β` by about `1e-3`, gives `0.349 – 0.350`. Up to
that spin the crossing is the boundary of the violation; beyond it censorship is already restored
at a larger `Λ`. At `0.990` the crossing is not claimed as a boundary: at `a = 0` the photon-sphere
modes already have `β = 0.44 – 0.47` there, and the spinning cases were not counted.

### 4.5 The differentiability classes, and the order rotation closes them

At `Λ = 0.10`, `a = 0` (`scripts/rnds_ck_scan.py`). The dipole's damping is nearly constant
(`0.0577 → 0.0553`) while `κ₋` collapses, so `β` climbs with charge:

| Q/Q_ext | 0.990 | 0.995 | 0.997 | 0.998 | 0.999 | 0.9995 | 0.9999 |
|---|---|---|---|---|---|---|---|
| β | 0.380 | 0.586 | 0.792 | 1.000 | 1.472 | 2.075 | 2.159 |
| gap family | dipole | dipole | dipole | dipole | dipole | ℓ=2 EM | ℓ=2 EM |

Interpolating, a weak-solution extension (`β > ½`) begins past `≈ 0.994`, `C¹` past `0.998` and `C²`
past `≈ 0.9994`. Rotation closes each, and closes the strongest first:

| a | 0 | 0.05 | 0.10 | 0.15 | 0.20 | 0.25 | 0.28 | 0.30 | 0.32 | 0.34 |
|---|---|---|---|---|---|---|---|---|---|---|
| β at Q/Q_ext = 0.9995 | 2.075 | 2.056 | 1.998 | 1.835 | 1.588 | 1.229 | 0.929 | 0.731 | 0.598 | 0.517 |
| β at Q/Q_ext = 0.999 | 1.472 | 1.433 | 1.382 | 1.264 | 1.101 | – | – | 0.593 | – | – |

At `0.9995`, `β` falls below `2` at `a ≈ 0.098` and below `1` at `0.273` (samples: `1.037` at `0.27`,
`0.994` at `0.274`), and below `½` at `0.347` (`0.517` at `0.34`, `0.491` at `0.35`). The second method gives `0.3465`
for that last edge, and its counts, as in §4.3, find no other mode with `β < ½` on either side. At `0.999` it falls
below `1` at `0.224`. The gap past `a = 0.2` is the co-rotating `m = 2` mode; the short-wavelength limit
stays above `1.1` up to `a = 0.34`. Each region sits inside the last, so a spin need only push `β`
under the nearest threshold: the stronger the failure, the less rotation it takes to remove it.

---

## 5. What is not established

- **A proof that nothing slower exists.** The counts of §4.4 are double-precision evaluations over a
  finite strip and the 12 (or 18) angular branches of smallest separation constant. 1% above the crossings
  they reach `|Re ω| = 3` at every `m ≤ 8`.
- **`m > 12`, and high `ℓ` at low `m`, at the thresholds** (`m > 8` at most spins) rest on the
  short-wavelength limit and the trend towards it, not on a count. Modes growing faster than `Im ω = 0.12` were not looked for.
- **Between the sampled spins and charges.** Spin is sampled every `0.02` up to `0.24` and `0.34`, with a margin in
  `β`, not as a continuum; charge at `0.995` and `0.999` only.
- **`Λ` below `0.0002`.** Inferred from the `2H` scaling, not computed.
- **`Q/Q_ext > 0.9995` with rotation.** Not a precision limit: the multi-domain grid does not clear
  it. At `Λ = 0.10`, `Q/Q_ext = 0.9999`, `a = 0`, two unrelated cuttings agree to `4e-7` on a
  *growing* mode that is bound to the horizon (peak/median `3e5` at the first node, against `14`
  for the real gap, which is also present at `−0.0238926i`). The likeliest reading is that the
  horizon condition — enforced only through smoothness, a contrast set by `κ₊ = 0.0104` here — stops
  separating the physical solution from the unwanted one. It cuts both ways: a spurious
  `−0.00229i` would report `β = 0.21`, a false censorship. `k = 2` is what this solver can stand
  behind; further needs a formulation that fixes the horizon condition by construction.
- **`m > 6` at `Λ = 0.02`.** Damping rises with `m` towards the short-wavelength limit wherever it was
  measured, so higher `m` is not expected to set the gap; that is a trend, not a computation.
- **One `Λ` for the `C^k` map.** §4.5 is `Λ = 0.10` only.

---

## 6. Reproducing this

Everything runs from a checkout, on one machine; the heavy scans want a server.

```
python scripts/knds_printed_equations.py             # Appendix A against the solver
python scripts/knds_gravito_em_scan.py 0.02 0.995 0,0.1,0.2,0.3,0.45,0.6,0.75,0.9          # 4.1, 4.2
python scripts/knds_gravito_em_scan.py 0.02 0.995 0.22,0.24 56:12,72:16,88:14   # the edge
python scripts/knds_scalar_scan.py 0.02 0.995 0,0.1,0.2,0.3,0.45,0.6,0.75,0.9   # 4.1, scalar row
python scripts/knds_eikonal.py                       # every short-wavelength value
python scripts/knds_gravito_em_scan.py 0.02 0.9975 0,0.3,0.305,0.31,0.33        # 4.3, one charge
python scripts/knds_split_tables.py                  # 4.4, both Λ tables
LAMS=0.10 QFRACS=0.99,0.995,0.997,0.998,0.999,0.9995,0.9999 python scripts/rnds_ck_scan.py    # 4.5, a = 0
python scripts/knds_gravito_em_scan.py 0.10 0.9995 0,0.05,0.1,0.15,0.2,0.25,0.28,0.3,0.32,0.34   # 4.5
python scripts/knds_ds_threshold_compare.py out/knds_threshold/merged.jsonl     # 4.4, crossings
python scripts/knds_mode_count.py 0.2 0.995 0.002464 0 0.5,0.545   # 0 modes, then 1
python scripts/knds_mode_count.py 0.2 0.995 0.002464 6 0.5 1 3.0 18             # the wide counts
python scripts/knds_spin_sweep.py 0.999 0.1 2        # 4.4: one of the counts between those spins
python scripts/knds_edge_check.py roots              # 4.3, 4.5: the edges by the second method
python scripts/knds_edge_check.py counts 1 2 1       # and the counts beside them: edge 0-4, m, sector
python scripts/knds_sector_agreement.py 0.34 0.9995 0.10 6 3.0 old              # §3: the false modes
python scripts/knds_boundary_end.py 0.995            # where the crossing stops being the boundary
python scripts/knds_published.py run                 # §2: every frequency tabulated in [10]
python scripts/knds_published_rnds.py                # §2: the 21 of [4]
python scripts/knds_ripples.py 0.995 0.2 cross 0 50 10 1600 1                   # §4.4: evolve one disturbance
python checks.py                                     # 18 checks, ~10 min
```

**Raw data.** `out/knds_threshold/` holds the threshold map (`merged.jsonl`), every count of the
§4.4 table and its controls (`mode_count_final.jsonl`) and the wide counts (`mode_count_wide.jsonl`; for
those at `0.999` use `out/knds_edges/counts.jsonl`, which holds the corrected runs and the counts beside
every edge). `out/knds_edges/sector_drift.txt` has the accuracy of the counts not redone, and
`out/knds_edges/spin_sweep.jsonl` every count between the spins. `out/knds_ripples/` holds the evolutions: use
`long.jsonl`; `all.jsonl` has the eigenvalues (`operator`), but its readings of the signal (`beta`) are from before the
filter of §3 and some are false.
`out/knds_tables/` holds the solver output for the other tables: every spin and `m` of the gravito-EM
rows of §4.1 – 4.3 and the spinning rows of §4.5 (`scans.log`; the seven points that pin the edges of
§4.3 are `m = 2` only), both `Λ` tables of §4.4 (`split.jsonl`), §4.5 at `a = 0` (`ck_a0.log`), and the
scalar row of §4.1 (`scalar.log`), every `m` tried on a coarse grid with `m = −ℓ`, which sets the minimum
at each `a > 0`, repeated on finer ones. `scans.log` also has the `Λ = 0.01` scans on one radial domain,
where the gap often does not converge; `split.jsonl` replaces them.

**Corrections, 28 December 2026.** Rerunning every table changed these. Edge spins in §4.3: `0.064 → 0.066`,
`0.320 → 0.307`, `0.348 → 0.346`. Third digits: §4.1 at `a = 0.22`, `0.517 → 0.516`, and at `0.45`, `0.344 → 0.343`;
§4.5 at `0.997`, `0.793 → 0.792`. §4.2 said the lowest co-rotating multipole sets the gap at every
spin; from `a = 0.6` it is `m = 3`, by up to 0.14%. In §4.5 the quoted range of the dipole's damping was wrong. A
sign test in `rnds_ck_scan.py` could drop the purely damped mode that sets `β` at `0.9995` and `0.9999`;
the table had the right values. The edge at `0.995`, the order in §4.5 and the threshold in §4.4 did not change.

**Recount, 28 – 29 December 2026.** Checking the edges with the second method exposed the fault in the mode
counter described in §3. The wide counts at `0.999` were redone. No number in the tables changed; at
`m = 8`, `a = 0.10`, a run that had given no answer now gives zero.

**Added 29 December 2026.** The third method, the comparison with every frequency tabulated in [10] and in Table 1 of
[4], and the counts between the spins. The mode counter lost angular branches at `0.999`, `a = 0.04`, and gave no answer for nine
counts; it now keeps them, and those were redone. No earlier number changed.

`checks.py` pins some of the results quoted here: the censorship ratio at `a = 0.3`
(`β = 0.4079`), the pole artefact's signature, the dipole identity, and the
`C²` removal at `a = 0.15`.

---

## Appendix A. The equations in full

With `M = 1`, a prime for `d/dr` on `Δ_r` and for `d/dθ` elsewhere, and `*` for the complex conjugate
at real `r, θ`:

    Δ_r = (r² + a²)(1 − Λr²/3) − 2r + Q²        Δ_θ = 1 + (Λa²/3) cos²θ        Ξ = 1 + Λa²/3
    r̄ = r + ia cosθ        r̄* = r − ia cosθ        Σ = r̄ r̄*        q = ia sinθ √Δ_θ
    α± = 1 / [3(r̄² − r̄Q²) ± Q² r̄*]

    K_r = Ξ(am − (r²+a²)ω)                      K_θ = Ξ(m/sinθ − aω sinθ)/√Δ_θ
    D_j  = ∂_r + iK_r/Δ_r + jΔ_r′/Δ_r           D†_j = ∂_r − iK_r/Δ_r + jΔ_r′/Δ_r
    L_j  = √Δ_θ ∂_θ + K_θ + j(√Δ_θ sinθ)′/sinθ   L†_j = √Δ_θ ∂_θ − K_θ + j(√Δ_θ sinθ)′/sinθ

Operators act on everything to their right inside the bracket. The `ψ₋₂` row:

    [Δ_r D†₋₁ D₀ + L₋₁ L†₂ − 6iΞω r̄ − 2ΛΣ] ψ₋₂
     + Q² [Δ_r D†₋₁ α₋(r̄* D₀ − 3) − L₋₁ α₊(r̄* L†₂ − 3q)] ψ₋₂
     − Q² [Δ_r D†₋₁ α₋(r̄* L₋₁ + 3q) + L₋₁ α₊Δ_r(r̄* D†₋₁ + 3)] ψ₋₁ = 0

and the `ψ₋₁` row:

    [Δ_r D₁ D†₋₁ + L†₂ L₋₁ − 6iΞω r̄ − 4ΛΣ] ψ₋₁
     − Q² [D₀ α₊Δ_r(r̄* D†₋₁ + 3) − L†₂ α₋(r̄* L₋₁ + 3q)] ψ₋₁
     − Q² [D₀ α₊(r̄* L†₂ − 3q) + L†₂ α₋(r̄* D₀ − 3)] ψ₋₂ = 0

**Boundary conditions.** `ψ_s` is a smooth function times

    (r − r₊)^(−s + iK_r(r₊)/Δ_r′(r₊)) · (r_c − r)^(−iK_r(r_c)/Δ_r′(r_c)) · (1 − cosθ)^(|m+s|/2) · (1 + cosθ)^(|m−s|/2)

that is, ingoing at the event horizon, outgoing at the cosmological one, regular at the poles.
`scripts/knds_printed_equations.py` codes these two rows as printed, separately from the solver, and
the two agree to `1e-30` on arbitrary fields at a generic point.

---

## References

1. A. Davey, Ó. J. C. Dias, D. Sola Gil, *Strong Cosmic Censorship in Kerr–Newman–de Sitter*,
   JHEP **07** (2024) 113, arXiv:2404.03724.
2. V. Cardoso, J. L. Costa, K. Destounis, P. Hintz, A. Jansen, *Quasinormal modes and Strong
   Cosmic Censorship*, PRL **120** (2018) 031103, arXiv:1711.10502.
3. V. Cardoso, J. L. Costa, K. Destounis, P. Hintz, A. Jansen, *Strong cosmic censorship in
   charged black-hole spacetimes: still subtle*, PRD **98** (2018) 104007, arXiv:1808.03631.
4. Ó. J. C. Dias, H. S. Reall, J. E. Santos, *Strong cosmic censorship: taking the rough with the
   smooth*, JHEP **10** (2018) 001, arXiv:1808.02895.
5. Ó. J. C. Dias, F. C. Eperon, H. S. Reall, J. E. Santos, *Strong cosmic censorship in de Sitter
   space*, PRD **97** (2018) 104060, arXiv:1801.09694.
6. Ó. J. C. Dias, M. Godazgar, J. E. Santos, *Linear mode stability of the Kerr–Newman black hole and its
   quasinormal modes*, PRL **114** (2015) 151101, arXiv:1501.04625; extended study JHEP **07** (2022)
   076, arXiv:2205.13072.
7. S. Chandrasekhar, *The Mathematical Theory of Black Holes*, Oxford (1983) — the
   Reissner–Nordström potentials used as the `a → 0` reference.
8. E. W. Leaver, *An analytic representation for the quasinormal modes of Kerr black holes*,
   Proc. R. Soc. A **402** (1985) 285 — the `Λ → 0` reference.
9. B. Carter, *Hamilton–Jacobi and Schrödinger separable solutions of Einstein's equations*,
   Commun. Math. Phys. **10** (1968) 280 — the tetrad and the KNdS metric.
10. S. Sarkar, S. Gera, A. Chowdhury, C. Singha, S. Mundakkal Dasan, S. Chakraborty, *Quasinormal
    modes of Kerr-Newman-de Sitter black holes: Linear stability and strong cosmic censorship
    conjecture*, arXiv:2611.09606 (v1 6 November, v2 2 December 2026).
11. M. Casals, C. I. S. Marinho, *Glimpses of violation of strong cosmic censorship in rotating
    black holes*, PRD **106** (2022) 044060, arXiv:2006.06483.
12. S. Hod, *Quasinormal modes and strong cosmic censorship in near-extremal Kerr–Newman–de Sitter
    black-hole spacetimes*, PLB **780** (2018) 221, arXiv:1803.05443.
13. P. Hintz, *Perturbations of Kerr–Newman black holes: separation and mode stability*,
    arXiv:2609.33661.
14. D. Yoshida, *Separation of variables for coupled radiative perturbations of Kerr–Newman–de
    Sitter black holes*, arXiv:2610.20500.
15. J.-K. Zhao, *Exact algebraic separation of the gravitoelectromagnetic perturbations of
    Kerr–Newman–(anti-)de Sitter black holes*, arXiv:2610.22274.
16. H. Furugori, N. Kubo, H. Motohashi, D. Yoshida, *Quasinormal modes of Kerr-Newman-de Sitter black
    holes from Heun connection formulae*, arXiv:2609.17471.
