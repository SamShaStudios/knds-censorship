"""At which spin does the 2H crossing stop being the censorship boundary?

    python scripts/knds_boundary_end.py F

On the crossing kappa_- = 4H at charge F Q_ext, follow the co-rotating m = 2 mode in spin with
the separated solver. Where its beta falls through 1/2 it already restores censorship.
"""
import sys

import numpy as np

sys.path[:0] = [".", "scripts"]
from bhsim.physics.knds_separated import KNdSSeparated
from knds_mode_count import q_ext


def crossing(a, f):
    lo, hi = 1e-5, 0.02
    for _ in range(45):
        L = (lo * hi) ** 0.5
        k = KNdSSeparated.__new__(KNdSSeparated)
        Q = f * q_ext(a, L)
        z = np.roots([-L / 3, 0, 1 - L * a * a / 3, -2.0, a * a + Q * Q])
        rm = np.sort(z[abs(z.imag) < 1e-9].real)[-3]
        k.a, k.Q, k.L = a, Q, L
        km = abs(k.dDelta(rm)) / (2 * (1 + L * a * a / 3) * (rm * rm + a * a))
        lo, hi = (L, hi) if km > 4 * (L / 3) ** 0.5 else (lo, L)
    return L


def root(P, w, lam):
    """Secant on W along one angular branch; returns None unless it converges."""
    def g(w, l0):
        e = P.lambdas(np.array([w]))[0]
        l = e[np.argmin(abs(e - l0))]
        return P.W(w, l)[0], l
    x, y = w, w + 1e-5
    fx, l = g(x, lam)
    fy, l = g(y, l)
    for _ in range(15):
        z = y - fy * (y - x) / (fy - fx)
        x, fx, y = y, fy, z
        if abs(y - x) < 1e-8:
            return y, l
        fy, l = g(y, l)
    return None


if __name__ == "__main__":
    f = float(sys.argv[1])
    if f == 0.995:
        A, a0, L0, w = np.arange(0.2, 0.2701, 0.01), 0.2, 0.0028, 0.5010379 - 0.0628116j
    else:                           # the tracked 0.999 mode, spin 0.3, Lambda = 0.002: beta = 0.740
        A, a0, L0, w = np.arange(0.3, 0.3551, 0.0025), 0.3, 0.002, None
    if w is None:
        import json
        d = [d for d in map(json.loads, open("out/knds_threshold/probe_track999.jsonl")) if d["a"] == a0 and d["L"] == L0]
        w = min((complex(*v[:2]) for v in d[0]["modes"]), key=lambda z: abs(-z.imag / d[0]["kappa"] - 0.740) + 10 * (z.real < 0.3))
    P = KNdSSeparated(a0, f * q_ext(a0, L0), L0, 2)
    e = P.lambdas(np.array([w]))[0]
    e = e[np.argsort(abs(e))][:5]
    lam = e[np.argmin(abs(P.W(np.full(5, w), e)))]
    w, lam = root(P, w, lam)
    print(f"start a={a0} L={L0}: w={w:.6f} beta={-w.imag / P.kappa_m:.4f} lam={lam:.3f}", flush=True)
    L1 = crossing(a0, f)
    for L in np.geomspace(L0, L1, 2 if f == 0.995 else 9)[1:]:
        P = KNdSSeparated(a0, f * q_ext(a0, L), L, 2)
        w, lam = root(P, w, lam)
    print(f"on the crossing a={a0} L={L1:.7f}: w={w:.6f} beta={-w.imag / P.kappa_m:.4f}", flush=True)
    B, prev = [], []
    for a in A:
        L = crossing(a, f)
        P = KNdSSeparated(a, f * q_ext(a, L), L, 2)
        guess = 2 * prev[-1][0] - prev[-2][0] if len(prev) > 1 else w
        gl = 2 * prev[-1][1] - prev[-2][1] if len(prev) > 1 else lam
        w, lam = root(P, guess, gl)
        prev.append((w, lam))
        B.append(-w.imag / P.kappa_m)
        print(f"a={a:.4f} L_c={L:.7f} w={w:.6f} beta={B[-1]:.4f} lam={lam:.3f}", flush=True)
    B = np.array(B)
    i = np.where((B[:-1] > 0.5) & (B[1:] <= 0.5))[0]
    if len(i):
        i = i[0]
        print(f"beta = 1/2 at spin {A[i] + (B[i] - 0.5) / (B[i] - B[i + 1]) * (A[i + 1] - A[i]):.4f}")
