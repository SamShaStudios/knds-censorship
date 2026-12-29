"""Is W accurate enough along a count's contour? Its two spin sectors must be proportional.

    python scripts/knds_sector_agreement.py A F LAMBDA M REMAX [old|wide]

W(vs = +1) / W(vs = -1) does not depend on w, on any angular branch: both hold the same modes. The
sectors lose accuracy in different places, so the drift of the ratio measures the error of the worse
one. Prints the largest drift along Im w = -kappa_-/2, the bottom of the counts, for |Re w| < REMAX.
A winding number needs only a phase right to well under a radian, so 1e-2 is ample; O(1) is noise.
Found 28 Dec 2026: with the old settings (start 2.4, rtol 1e-9) it is O(1) past Re w = -2.3 at
Q/Q_ext = 0.999, and at Lambda = 0.1 the counts there returned 40 and 51 modes that do not exist.
"""
import sys

sys.path[:0] = [".", "scripts"]
from bhsim.physics.knds_separated import WIDE, sector_drift
from knds_mode_count import q_ext


if __name__ == "__main__":
    a, f, L, m, remax = *map(float, sys.argv[1:4]), int(sys.argv[4]), float(sys.argv[5])
    name = sys.argv[6] if len(sys.argv) > 6 else "wide"
    d, at = sector_drift(a, f * q_ext(a, L), L, m, remax, WIDE if name == "wide" else dict(start=2.4, rtol=1e-9))
    print(f"a={a} f={f} L={L} m={m} |Re w|<{remax} {name}: drift {d:.0e} at Re w = {at:+.2f}", flush=True)
