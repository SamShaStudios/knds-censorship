"""Every KNdS frequency tabulated in arXiv:2611.09606 (Tables IV, V) against the separated solver.

    python scripts/knds_published.py extract SRC_DIR     # their TeX tables -> out/knds_published/tables.json
    python scripts/knds_published.py run [PART OF]       # recompute; one JSON line a mode

Holes: r+/rc = 1/2, r-/r+ = 0.95^2, Theta = arctan(a/Q); their units rc = 1, here M = 1. Horizon radii
fix the hole exactly, so the rounding of the printed a, Q, M does not enter. The solver starts 1e-3 off
the printed frequency, on the branch nearest the printed separation constant, in the sector vs = -1:
here kappa_+ < kappa_c, and vs = +1 is then the noisy one (1e-5; at small Lambda it is the good one). Where the iteration does not settle, the horizon
series are summed at 3.6 instead of 4.8 and smaller offsets are tried; `start` records it.
"""
import json
import os
import re
import sys

import numpy as np

sys.path[:0] = [".", "scripts"]
OUT = "out/knds_published"


def hole(theta, y=0.5, R2=0.95 ** 2):
    """a, Q, L, rc in units M = 1, from r+ = y rc, r- = R2 r+ (their eq. for M, a, Q, Lambda, rederived)."""
    r = np.array([1.0, y, R2 * y])
    r = np.append(r, -r.sum())                      # Delta has no cubic term
    e2 = sum(r[i] * r[j] for i in range(4) for j in range(i))
    e3 = sum(np.prod(np.delete(r, i)) for i in range(4))
    e4 = np.prod(r)
    # Delta = -(L/3)(r^4 + e2 r^2 - e3 r + e4): 1 - L a^2/3 = -L e2/3, 2M = -L e3/3, a^2 + Q^2 = -L e4/3
    # with a^2 = s2 (a^2 + Q^2) and x = L/3:  1 + s2 e4 x^2 + e2 x = 0
    s2 = np.sin(theta) ** 2
    x = 1 / -e2 if s2 == 0 else min((z.real for z in np.roots([s2 * e4, e2, 1]) if z.real > 0), key=lambda z: abs(z + 1 / e2))
    M, rho = -x * e3 / 2, np.sqrt(-x * e4)
    return rho * np.sin(theta) / M, rho * np.cos(theta) / M, 3 * x * M * M, 1 / M


def extract(src):
    rows = []
    for name in ("ps", "zdm"):
        fam = th = None
        n = 0
        for line in open(os.path.join(src, "tables", f"gem_appendix_table_{name}.tex"), encoding="utf-8"):
            if h := re.search(r"b\) = \((\d), ([+-]1)\)", line):
                fam = int(h[1]), int(h[2])
            if h := re.match(r"(\d\.\d{6}) & (\d\.\d{6}) & (\d\.\d{6}) & (\d\.\d{6}) & (\d\.\d{6}) &", line):
                th, printed, n = float(h[1]), [float(h[k]) for k in range(2, 6)], 0
            if h := re.match(r"\$(\d)\$ & (counter|axisym\.|co) & .*?& \$(-?[\d.]+)\$ & \$\{\}([+-][\d.]+)i(\^\\dagger)?\$ & \$(-?[\d.]+)\$ & \$\{\}([+-][\d.]+)i", line):
                rows.append(dict(table=name, l=fam[0], b=fam[1], theta=th, printed=printed, m=int(h[1]), rot=h[2], w=[float(h[3]), float(h[4])],
                                 dagger=bool(h[5]), lam=[float(h[6]), float(h[7])]))
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(f"{OUT}/tables.json", "w"), indent=0)
    print(len(rows), "modes,", sum(r["dagger"] for r in rows), "with a dagger")


def root(P, w, lam):
    """Secant on one angular branch; None unless four iterates in a row agree to 1e-7."""
    def g(w, near):
        e = P.lambdas(np.array([w]))[0]
        k = e[np.argmin(abs(e - near))]
        return P.logW(w, k)[0], k
    x, y = w, w + 1e-5
    fx, k = g(x, lam)
    fy, k = g(y, k)
    seen = [y]
    for _ in range(20):
        q = np.exp(fx - fy)
        if not np.isfinite(q) or q == 1:
            return None
        x, y = y, y - (y - x) / (1 - q)
        fx = fy
        fy, k = g(y, k)
        seen.append(y)
        if np.ptp(np.real(seen[-4:])) + np.ptp(np.imag(seen[-4:])) < 1e-7 and len(seen) > 4:
            return y, k
    return None


def run(part=0, of=1, only=None):
    from bhsim.physics.knds_separated import WIDE, KNdSSeparated
    for i, r in enumerate(json.load(open(f"{OUT}/tables.json"))):
        if i % of != part or (only is not None and i not in only):
            continue
        a, Q, L, rc = hole(np.pi / 200 * round(r["theta"] * 200 / np.pi))
        assert np.allclose([a / rc, Q / rc, 1 / rc, L * rc * rc], r["printed"], atol=1e-6), r
        w0, lam = complex(*r["w"]) / rc, complex(*r["lam"])
        P = KNdSSeparated(a, Q, L, r["m"], -1, **WIDE)
        assert P.kappa_p < P.kappa_c
        z, start = root(P, w0 * (1 + 1e-3), lam), WIDE["start"]
        for off in (1e-3, 1e-4j, -1e-4):
            if z is None:
                start = 3.6
                P = KNdSSeparated(a, Q, L, r["m"], -1, **{**WIDE, "start": start})
                z = root(P, w0 * (1 + off), lam)
        d = {k: r[k] for k in ("table", "l", "b", "theta", "m", "rot", "dagger", "w")}
        if z is None:
            d["ours"] = None
        else:
            d.update(ours=[z[0].real * rc, z[0].imag * rc], err=abs(z[0] - w0) * rc, lam_err=abs(z[1] - lam), start=start, beta=-z[0].imag / P.kappa_m)
        print(json.dumps(d), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(sys.argv[2])
    elif sys.argv[1] == "redo":                     # the modes a finished run left open
        rows = json.load(open(f"{OUT}/tables.json"))
        key = lambda r: (*(r[k] for k in ("table", "l", "b", "theta", "m", "rot")), *r["w"])
        left = {key(d) for d in map(json.loads, open(f"{OUT}/separated.jsonl")) if d["ours"] is None}
        run(int(sys.argv[2]), int(sys.argv[3]), {i for i, r in enumerate(rows) if key(r) in left})
    else:
        run(*map(int, sys.argv[2:4]))
