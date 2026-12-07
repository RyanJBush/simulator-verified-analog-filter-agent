"""Electrical acceptance tests. Reference calculations are available only to evaluation."""

import math
import unittest
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from filter_design.core import GRIDS, Spec, score
from filter_design.simulator import sweep


SPEC_DIR = Path(__file__).resolve().parents[1] / "specs"
HAND = {
    "a": ("11k", "11k", "22n", "10n"),
    "b": ("30k", "33k", "12n", "3.3n"),
    "d": ("11k", "11k", "2.2n", "1.0n"),
}
ABOVE = ("1.0k", "1.0k", "2.2n", "1.0n")
BELOW = ("91k", "91k", "82n", "82n")


def poles(parts):
    r1, r2, c1, c2 = (
        float(token[:-1]) * {"k": 1e3, "n": 1e-9}[token[-1]] for token in parts
    )
    tau = math.sqrt(r1 * r2 * c1 * c2)
    return 1 / (2 * math.pi * tau), tau / (c2 * (r1 + r2))


def gain_db(normalized_f, q):
    """20 log10 |H| for x = f / f0, evaluated independently of the netlist."""
    x = np.asarray(normalized_f)
    return -10 * np.log10((1 - x**2)**2 + (x / q)**2)


def cutoff(f0, q, power_ratio=2):
    """Upper positive root of |H|^-2 = power_ratio."""
    linear = 2 - q**-2
    root = (linear + math.sqrt(linear**2 + 4 * (power_ratio - 1))) / 2
    return f0 * math.sqrt(root)


def peak_db(q):
    peak_x = math.sqrt(max(0.0, 1 - 1 / (2 * q**2)))
    return float(gain_db(peak_x, q))


@lru_cache(maxsize=64)
def measured(parts, start, stop):
    """Reuse identical input sweeps across acceptance assertions only."""
    frequency, gain, _ = sweep(parts, start, stop)
    return np.asarray(frequency), np.asarray(gain)


class PhysicsAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = {
            case: Spec.load(SPEC_DIR / f"case_{case}.json") for case in "abcd"
        }

    def check_sampled(self, spec, parts):
        freq, observed = measured(parts, spec.start, spec.stop)
        f0, q = poles(parts)
        expected = gain_db(freq / f0, q)
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-3)
        actual = score(spec, freq, observed)
        reference = score(spec, freq, expected)
        for key in ("status", "passed", "P_lower_bound", "V_lower_bound",
                    "PEAK_NEAR_LIMIT", "RECROSS", "fc_bound", "fc_err_bound"):
            self.assertEqual(actual[key], reference[key], key)
        for key in ("fc_hz", "fc_3db_hz", "A", "P", "V"):
            value = reference[key]
            if value is None:
                self.assertIsNone(actual[key], key)
            else:
                delta = abs(value) * 2e-4 if key.startswith("fc_") else 1e-3
                self.assertAlmostEqual(actual[key], value, delta=delta, msg=key)
        return actual

    def test_50_fixed_grid_points(self):
        rng = np.random.default_rng(7416)
        for case in ("a", "d"):
            for _ in range(25):
                parts = tuple(str(rng.choice(grid)) for grid in GRIDS)
                with self.subTest(case=case, parts=parts):
                    self.check_sampled(self.specs[case], parts)

    def test_hand_tuples_and_cutoff_convention(self):
        for case, parts in HAND.items():
            with self.subTest(case=case):
                spec = self.specs[case]
                result = self.check_sampled(spec, parts)
                f0, q = poles(parts)
                fc = cutoff(f0, q)
                diagnostic = cutoff(f0, q, 10**0.3)
                self.assertEqual(result["status"], "OK")
                self.assertTrue(result["passed"])
                self.assertEqual(result["V"], 0)
                self.assertFalse(result["PEAK_NEAR_LIMIT"])
                self.assertAlmostEqual(result["fc_hz"], fc, delta=fc * 5e-4)
                self.assertAlmostEqual(result["A"], -gain_db(spec.fs_hz/f0, q), delta=0.02)
                difference = peak_db(q) - result["P"]
                self.assertGreaterEqual(difference, -1e-6)
                self.assertLessEqual(difference, 0.001)
                if case == "a":
                    observed_drop = 1 - result["fc_3db_hz"] / result["fc_hz"]
                    self.assertAlmostEqual(observed_drop, 1 - diagnostic/fc, delta=1e-5)
                    self.assertAlmostEqual(result["fc_3db_hz"], diagnostic, delta=diagnostic * 5e-4)

    def test_out_of_sweep_fixtures(self):
        for case, parts, status, bound, err_bound in [
            ("a", ABOVE, "ABOVE_SWEEP", "> 100000 Hz", "> +9900%"),
            ("d", BELOW, "BELOW_SWEEP", "< 100 Hz", "< -99%"),
        ]:
            with self.subTest(case=case):
                spec = self.specs[case]
                result = self.check_sampled(spec, parts)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["fc_bound"], bound)
                self.assertEqual(result["fc_err_bound"], err_bound)
                for field in ("fc_hz", "fc_3db_hz", "fc_err_pct"):
                    self.assertIsNone(result[field], field)
                self.assertFalse(result["passed"])
                self.assertFalse(result["PEAK_NEAR_LIMIT"])
                self.assertFalse(result["RECROSS"])
                self.assertTrue(result["V_lower_bound"])
                above = status == "ABOVE_SWEEP"
                self.assertEqual(result["P_lower_bound"], above)
                edge = spec.stop if above else spec.start
                fc_error = abs(edge / spec.fc_target_hz - 1)
                expected_v = (fc_error - spec.fc_tol_frac) / spec.fc_tol_frac
                freq, _ = measured(parts, spec.start, spec.stop)
                f0, q = poles(parts)
                sample_gain = gain_db(freq/f0, q)
                attenuation = -np.interp(np.log10(spec.fs_hz), np.log10(freq), sample_gain)
                expected_v += max(0, spec.a_min_db - attenuation) / 3
                if above:
                    self.assertAlmostEqual(result["P"], max(0, max(sample_gain)), delta=0.001)
                else:
                    self.assertIsNone(result["P"])
                self.assertAlmostEqual(result["V"], expected_v, delta=1e-3)

    def test_case_c_bound(self):
        spec = self.specs["c"]
        k = (spec.fs_hz / (spec.fc_target_hz * (1 - spec.fc_tol_frac)))**2
        q_limit = 1 / math.sqrt(2 * (1 - math.sqrt(1 - 10**(-spec.peak_max_db/10))))
        u_limit = cutoff(1, q_limit)**2
        attenuation_bound = 10 * math.log10(1 + k + k * (k - 1) * u_limit**2)
        unlimited_q_bound = 10 * math.log10(1 + k + k * (k - 1) * (1 + math.sqrt(2))**2)
        self.assertLess(unlimited_q_bound, spec.a_min_db)
        for case in ("a", "b"):
            with self.subTest(parts=HAND[case]):
                result = self.check_sampled(spec, HAND[case])
                self.assertEqual(result["status"], "OK")
                self.assertLessEqual(abs(result["fc_err_pct"]), 100 * spec.fc_tol_frac)
                self.assertLessEqual(result["P"], spec.peak_max_db)
                self.assertLessEqual(result["A"], attenuation_bound + 0.05)
                self.assertFalse(result["passed"])

    def test_dc_gain(self):
        freq, observed = measured(HAND["a"], 0.001, 0.01)
        self.assertAlmostEqual(freq[0], 0.001, delta=1e-12)
        self.assertAlmostEqual(observed[0], 0.0, delta=1e-4)

    def test_peak_sampling_near_limit(self):
        # Offset the peak through a full grid spacing. Its two neighboring samples
        # dominate all others because the peak is unique on this transfer function.
        offsets = np.linspace(0, 1, 101)
        for q in np.linspace(0.950, 0.960, 200):
            x_peak = math.sqrt(1 - 1/(2*q*q))
            low = x_peak * 10**(-offsets/200)
            high = x_peak * 10**((1-offsets)/200)
            errors = peak_db(q) - np.maximum(gain_db(low, q), gain_db(high, q))
            self.assertGreaterEqual(errors.min(), -1e-12)
            self.assertLessEqual(errors.max(), 0.0002)
        self.assertAlmostEqual(peak_db(0.95652), 1, delta=1e-4)

    def test_short_sweep_and_recross_rejected(self):
        spec = self.specs["a"]
        frequency = np.geomspace(spec.start, spec.stop, 801)
        gain = np.zeros_like(frequency)
        # A sweep that reaches 10 * fs can still be short of the configured f_stop.
        short = frequency <= 0.75 * spec.stop
        self.assertGreater(frequency[short][-1], 10 * spec.fs_hz)
        with self.assertRaises(ValueError):
            score(spec, frequency[short], gain[short])
        gain[350:450] = -4
        with self.assertRaisesRegex(ValueError, "RECROSS"):
            score(spec, frequency, gain)

    def test_stop_between_log_grid_samples(self):
        # The physical cutoff lies just above this configured stop, inside the
        # next grid interval. Extending the raw sweep must preserve ABOVE_SWEEP.
        spec = replace(self.specs["a"], fs_hz=11223)
        freq, observed = measured(ABOVE, spec.start, spec.stop)
        self.assertGreaterEqual(freq[-1], spec.stop * (1 - 1e-9))
        self.assertGreater(cutoff(*poles(ABOVE)), spec.stop)
        result = score(spec, freq, observed)
        self.assertEqual(result["status"], "ABOVE_SWEEP")
        self.assertIsNone(result["fc_hz"])


if __name__ == "__main__":
    unittest.main()
