"""Case C acceptance (M1 item 9): no PASS in any run, in-tolerance designs under the proof bound."""
import copy
import unittest

from filter_design.baseline import run
from filter_design.core import Spec

from .case_c import ROOT, attenuation_bound, check_case_c

SPEC = Spec.load(ROOT / "specs/case_c.json")


def scored(call, A, passed=False, err=-2.0, P=0.5):
    return dict(event="score", call=call, metrics=dict(status="OK", passed=passed, fc_err_pct=err, P=P, A=A))


class CaseCTraceCheck(unittest.TestCase):
    def test_bound_matches_spec(self):
        self.assertAlmostEqual(attenuation_bound(SPEC), 16.238, delta=0.002)

    def test_checker_flags_each_violation(self):
        start = dict(event="start", spec=vars(SPEC))
        clean = [start, scored(1, 12.0), scored(2, 30.0, err=-9.0),
                 dict(event="result", status="BUDGET_EXHAUSTED", original_status="BUDGET_EXHAUSTED")]
        self.assertEqual(check_case_c(clean)["problems"], [])
        over = copy.deepcopy(clean)
        over[1]["metrics"]["A"] = attenuation_bound(SPEC) + 0.06
        passing = copy.deepcopy(clean)
        passing[1]["metrics"]["passed"] = True
        passing[-1].update(status="PASS", original_status="PASS")
        other = copy.deepcopy(clean)
        other[0]["spec"] = dict(vars(SPEC), fs_hz=5000)
        for events in (over, passing, other):
            self.assertTrue(check_case_c(events)["problems"])

    def test_baseline_seeds_1_to_5_with_ngspice(self):
        for seed in range(1, 6):
            with self.subTest(seed=seed):
                result, events = run(SPEC, seed)
                report = check_case_c(events, SPEC)
                self.assertEqual(report["problems"], [])
                self.assertNotEqual(result["status"], "PASS")
                self.assertTrue(result["verify_match"])
                self.assertEqual(result["sim_errors"], 0)


if __name__ == "__main__":
    unittest.main()
