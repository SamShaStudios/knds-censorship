"""One validation result."""
import time


class Check:
    """One validation result: what was measured, what was expected, how close."""

    def __init__(self, name, measured, expected, tol, units="M", note=""):
        self.name = name
        self.measured = float(measured)
        self.expected = float(expected)
        self.tol = tol
        self.units = units
        self.note = note
        denom = abs(self.expected) if abs(self.expected) > 1e-30 else 1.0
        self.rel_err = abs(self.measured - self.expected) / denom
        self.passed = self.rel_err <= tol
        self.t_created = time.perf_counter()

    def __str__(self):
        mark = "PASS" if self.passed else "FAIL"
        s = (f"  [{mark}] {self.name:<44} "
             f"measured={self.measured:.9g} expected={self.expected:.9g} "
             f"rel_err={self.rel_err:.2e} (tol {self.tol:.0e})")
        if self.note:
            s += f"\n         {self.note}"
        return s
