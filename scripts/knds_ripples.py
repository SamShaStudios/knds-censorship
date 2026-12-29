"""Disturb the black hole, step the ripple forward in time, and measure how fast the last of it fades.

    python scripts/knds_ripples.py F A LAMBDA|cross M [N_R N_X T SEED]

LAMBDA "cross": 1% above the crossing kappa_- = 4H. Random smooth data in all four fields
(bhsim/physics/knds_timedomain.py). By late times only the least damped ripples are left, so their decay
is read off the signal and nothing has to be searched for. beta = decay rate / kappa_- of the slowest.

The probes at one time are a vector; what is left spans as few directions as there are ripples left.
K is the smallest number of exponentials (up to 32) that reproduces every step of the window to TOL, and
`misfit` what remains. K = 1 is not enough in general: at m = 0 an oscillating ripple comes as a pair
+w, -conj(w) of equal decay, and near the edges of the window a dozen photon-sphere ripples decay almost
alike. `beta_early` is the same reading one
window earlier: if it differs from `beta`, the run was too short. `beta_overall` involves no fit: the decay
of the whole signal over the second half of the run. `operator` lists the slowest eigenvalues
of the same discretised equations, as a check on the reading (not on the equations); EIG=0 skips it.
"""
import json
import os
import sys
import time

import numpy as np

sys.path[:0] = [".", "scripts"]
from bhsim.physics.knds_timedomain import KNdSEvolution, last_ripples
from knds_boundary_end import crossing
from knds_mode_count import q_ext


def ripple(f, a, L, m, n_r=60, n_x=10, T=1500.0, seed=0, window=0.2):
    E = KNdSEvolution(a, f * q_ext(a, L), L, m, n_r, n_x)
    t = time.time()
    ts, S = E.evolve(E.bump(seed=seed), T, 1.0)
    n, dt = len(ts), ts[1] - ts[0]
    j = int(window * n)
    w, miss = last_ripples(S[-j:], dt)
    w0, miss0 = last_ripples(S[-2 * j:-j], dt)
    ev = 1j * np.linalg.eigvals(E.matrix()) if os.environ.get("EIG") != "0" else np.array([np.nan])
    ev = ev[np.argsort(-ev.imag)][:6]
    size = np.linalg.norm(S, axis=1)
    return dict(f=f, a=a, L=L, m=m, grid=[n_r, n_x], T=T, seed=seed, K=len(w), w=[[z.real, z.imag] for z in w[:6]], beta=-w[0].imag / E.kappa_m,
                misfit=miss, beta_overall=float(np.log(size[n // 2] / size[-1]) / (ts[-1] - ts[n // 2]) / E.kappa_m), beta_early=-w0[0].imag / E.kappa_m, misfit_early=miss0,
                **(dict(operator=[[z.real, z.imag] for z in ev], beta_operator=-ev[0].imag / E.kappa_m) if len(ev) > 1 else {}), H2=2 * np.sqrt(L / 3), kappa_m=E.kappa_m,
                spacelike=E.spacelike, start=float(size[0]), end=float(size[-1]), wall=round(time.time() - t, 1))


if __name__ == "__main__":
    f, a = float(sys.argv[1]), float(sys.argv[2])
    L = 1.01 * crossing(a, f) if sys.argv[3] == "cross" else float(sys.argv[3])
    opt = sys.argv[5:]
    kw = dict(zip(("n_r", "n_x", "T", "seed"), (int(opt[0]), int(opt[1]), float(opt[2]), int(opt[3])))) if len(opt) == 4 else {}
    print(json.dumps(ripple(f, a, L, int(sys.argv[4]), **kw)), flush=True)
