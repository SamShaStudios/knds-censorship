"""Do the equations PRINTED in NOTE.md (Appendix A) match the solver?

    python scripts/knds_printed_equations.py

Codes the two rows as the note writes them, applies them to arbitrary smooth fields, and compares
with the operator the 2D solver discretises. Nothing but the boundary factors is taken from it.
"""
import sys

import mpmath as mp
import sympy as sp

sys.path.insert(0, ".")
from bhsim.physics import knds_qnm2d as K

mp.mp.dps = 40
r, t = sp.symbols("r theta")
I, R = sp.I, sp.Rational
m, a, Q, L, w = 2, R(3, 5), R(1, 2), R(1, 20), R(7, 10) - I * R(1, 9)
s, c = sp.sin(t), sp.cos(t)
Dr = (r**2 + a**2) * (1 - L * r**2 / 3) - 2 * r + Q**2
Dt, Xi = 1 + L * a**2 * c**2 / 3, 1 + L * a**2 / 3
rb, rs, Sig = r + I * a * c, r - I * a * c, r**2 + a**2 * c**2
Kr, Kt = Xi * (a * m - (r**2 + a**2) * w), Xi * (m / s - a * w * s) / sp.sqrt(Dt)
ap, am = (1 / (3 * (rb**2 - rb * Q**2) + e * Q**2 * rs) for e in (1, -1))
q = I * a * s * sp.sqrt(Dt)
D = lambda j, f: sp.diff(f, r) + (I * Kr + j * sp.diff(Dr, r)) / Dr * f
Dd = lambda j, f: sp.diff(f, r) + (-I * Kr + j * sp.diff(Dr, r)) / Dr * f
cot = sp.diff(sp.sqrt(Dt) * s, t) / s
Lo = lambda j, f: sp.sqrt(Dt) * sp.diff(f, t) + (Kt + j * cot) * f
Ld = lambda j, f: sp.sqrt(Dt) * sp.diff(f, t) + (-Kt + j * cot) * f


def row2(A, B):
    return (Dr * Dd(-1, D(0, A)) + Lo(-1, Ld(2, A)) - (6 * I * Xi * w * rb + 2 * L * Sig) * A
            + Q**2 * (Dr * Dd(-1, am * (rs * D(0, A) - 3 * A)) - Lo(-1, ap * (rs * Ld(2, A) - 3 * q * A)))
            - Q**2 * (Dr * Dd(-1, am * (rs * Lo(-1, B) + 3 * q * B)) + Lo(-1, ap * Dr * (rs * Dd(-1, B) + 3 * B))))


def row1(A, B):
    return (Dr * D(1, Dd(-1, B)) + Ld(2, Lo(-1, B)) - (6 * I * Xi * w * rb + 4 * L * Sig) * B
            - Q**2 * (D(0, ap * Dr * (rs * Dd(-1, B) + 3 * B)) - Ld(2, am * (rs * Lo(-1, B) + 3 * q * B)))
            - Q**2 * (D(0, ap * (rs * Ld(2, A) - 3 * q * A)) + Ld(2, am * (rs * D(0, A) - 3 * A))))


if __name__ == "__main__":
    hz = K.knds_horizons(float(a), float(Q), float(L))
    # exact enough horizons: polish in 40 digits
    f = lambda z: (z * z + mp.mpf(9) / 25) * (1 - z * z / 60) - 2 * z + mp.mpf(1) / 4
    rp, rc = (mp.findroot(f, h) for h in hz[-2:])
    RP, RC = sp.Float(rp, 40), sp.Float(rc, 40)
    dD = sp.diff(Dr, r)
    x = c
    F = {}
    for k in (-2, -1):
        ep, ec = -k + I * Kr.subs(r, RP) / dD.subs(r, RP), -I * Kr.subs(r, RC) / dD.subs(r, RC)
        F[k] = (r - RP)**ep * (RC - r)**ec * (1 - x)**R(abs(m + k), 2) * (1 + x)**R(abs(m - k), 2)
    u = {-2: sp.exp(r / 3) * (2 + sp.sin(t + r)), -1: sp.cos(r / 2) + r * c + 2 * I}
    pt = {r: R(27, 10), t: R(11, 10)}
    A, B = F[-2] * u[-2], F[-1] * u[-1]
    rows, _ = K.build(m)
    par = {K.a: a, K.Q: Q, K.L: L, K.M: 1, K.rp: RP, K.rc: RC, K.w: w}
    for k, row in ((-2, row2), (-1, row1)):
        mine = sp.N((row(A, B) / F[k]).subs(pt), 30)
        code = 0
        for col, op in rows[k].items():
            for (i, j), co in op.t.items():
                d = u[col]
                d = sp.diff(d, r, i) if i else d
                d = sp.diff(d, t, j) if j else d
                code += sp.N(co.subs(par).subs({K.r: pt[r], K.x: sp.cos(pt[t]), K.y: sp.sin(pt[t])}) * d.subs(pt), 30)
        code = sp.N(code, 30)
        print(f"row psi_{k}: printed {sp.N(mine, 12)}  solver {sp.N(code, 12)}  relative difference {float(abs(mine - code) / abs(code)):.1e}")
