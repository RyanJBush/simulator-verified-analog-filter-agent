"""Budget and verification acceptance checks with controlled simulator responses."""
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from filter_design.baseline import exit_code, format_report, run, verification_matches
from filter_design.core import Spec

ROOT = Path(__file__).resolve().parents[1]
SPEC = Spec.load(ROOT / "specs/case_a.json")


class ScriptedSimulator:
    def __init__(self, failures=(), pass_at=None):
        self.failures = set(failures)
        self.pass_at = pass_at
        self.calls = 0
        self.candidates = {}

    def __call__(self, spec, parts):
        self.calls += 1
        if self.calls in self.failures:
            raise RuntimeError("Injected simulator fault")
        number = self.candidates.setdefault(parts, len(self.candidates) + 1)
        passes = number == self.pass_at
        return dict(status="OK", passed=passes, fc_hz=1000., fc_err_pct=0., A=25. if passes else 5.,
                    P=0., V=0. if passes else 100.-number, fc_bound=None, fc_err_bound=None,
                    P_lower_bound=False, V_lower_bound=False, PEAK_NEAR_LIMIT=False, RECROSS=False)


class BudgetAcceptance(unittest.TestCase):
    def checked(self, simulator, spec=SPEC):
        result, events = run(spec, 1, simulator)
        pending = int(result["original_status"] == "INFRA_ERROR")
        self.assertEqual(result["attempts"], result["sim_calls"] + result["cache_hits"]
                         + result["invalid_llm"] + result["invalid_parse"] + pending)
        self.assertLessEqual(result["sim_calls"], spec.sim_budget)
        self.assertEqual(result["ngspice_invocations"], result["sim_calls"] + result["sim_errors"])
        self.assertEqual(simulator.calls, result["ngspice_invocations"] + result["verify_calls"])
        return result, events

    def test_recovered_first_invocation(self):
        result, _ = self.checked(ScriptedSimulator([1], pass_at=1))
        keys = ("attempts", "sim_calls", "sim_errors", "infra_retries", "ngspice_invocations")
        self.assertEqual(tuple(result[k] for k in keys), (1, 1, 1, 1, 2))
        self.assertEqual((result["status"], result["verify_match"]), ("PASS", True))

    def test_recovered_last_call(self):
        for first_pass, status in ((30, "PASS"), (None, "BUDGET_EXHAUSTED")):
            with self.subTest(status=status):
                result, _ = self.checked(ScriptedSimulator([30], pass_at=first_pass))
                self.assertEqual((result["status"], result["sim_calls"], result["sim_errors"]),
                                 (status, 30, 1))

    def test_failed_retry_on_last_call(self):
        result, _ = self.checked(ScriptedSimulator([30, 31]))
        self.assertEqual((result["status"], result["sim_calls"], exit_code(result["status"])),
                         ("INFRA_ERROR", 29, 3))
        self.assertEqual(result["verify_calls"], 1)

    def test_no_scored_candidate(self):
        result, _ = self.checked(ScriptedSimulator([1, 2]))
        self.assertEqual((result["selected"], result["first_pass_call"], result["verify_match"]),
                         (None, None, None))
        self.assertEqual((result["verify_calls"], exit_code(result["status"])), (0, 3))
        self.assertIn("none (no candidate evaluated)", format_report(SPEC, 1, result))

    def test_third_error_stops_before_next_retry(self):
        result, _ = self.checked(ScriptedSimulator([1, 3, 5]))
        self.assertEqual((result["infra_retries"], result["sim_errors"], result["sim_calls"],
                          result["original_status"]), (2, 3, 2, "INFRA_ERROR"))

    def test_verification_failures_and_retry(self):
        for failures, status, calls in (([2], "PASS", 2), ([2, 3], "VERIFY_ERROR", 2)):
            result, _ = self.checked(ScriptedSimulator(failures, pass_at=1))
            self.assertEqual((result["status"], result["verify_calls"]), (status, calls))
        class Mismatch(ScriptedSimulator):
            def __call__(self, spec, parts):
                metrics = super().__call__(spec, parts)
                if self.calls == 2:
                    metrics["fc_hz"] += 1.
                return metrics
        result, events = self.checked(Mismatch(pass_at=1))
        self.assertEqual((result["status"], result["original_status"], result["first_pass_call"]),
                         ("VERIFY_MISMATCH", "PASS", None))
        self.assertEqual(exit_code(result["status"]), 3)
        self.assertEqual(events[-2]["metrics"]["fc_hz"], 1001.)

    def test_attempt_cap_and_stalled_search(self):
        result, _ = self.checked(ScriptedSimulator(), replace(SPEC, attempt_cap=1))
        self.assertEqual(result["status"], "ATTEMPT_CAP")

        class Plateau(ScriptedSimulator):
            def __call__(self, spec, parts):
                metrics = super().__call__(spec, parts)
                metrics["V"] = 1.
                return metrics
        result, events = self.checked(Plateau())
        self.assertEqual(result["status"], "STALLED")
        self.assertEqual(result["selected"]["call"], 1)
        self.assertGreater(result["cache_hits"], 0)
        self.assertTrue(any(e["event"] == "duplicate" for e in events))

    def test_verification_flags_are_exact(self):
        record = ScriptedSimulator()(SPEC, ("11k", "11k", "22n", "10n"))
        record["P"] = 0.9989999
        self.assertFalse(verification_matches(record, dict(record, P=0.9990001, PEAK_NEAR_LIMIT=True)))
        self.assertFalse(verification_matches(record, dict(record, RECROSS=True)))

    def test_bad_specs_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            for invalid in ({"label":"FEASIBLE"}, {"sim_budget":0}, {"sim_budget":201},
                            {"fc_tol_frac":0.21}, {"fs_hz":1020}, {"a_min_db":0},
                            {"attempt_cap":False}, {"fc_target_hz":0}):
                with self.subTest(invalid=invalid):
                    data = dict(vars(SPEC), **invalid)
                    path.write_text(json.dumps(data), encoding="utf-8")
                    cli = subprocess.run([sys.executable, "-m", "filter_design.baseline", "--spec", str(path)],
                                         cwd=ROOT, capture_output=True)
                    self.assertEqual(cli.returncode, 2)

    def test_real_cli_repeats_byte_identical_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            traces = []
            for repeat in range(2):
                path = Path(tmp) / f"trace-{repeat}.jsonl"
                cli = subprocess.run([sys.executable, "-m", "filter_design.baseline",
                                      "--spec", "specs/case_a.json", "--seed", "1", "--trace", str(path)],
                                     cwd=ROOT, capture_output=True, text=True, timeout=300)
                self.assertIn(cli.returncode, (0, 1), cli.stderr)
                data = path.read_bytes()
                summary = json.loads(data.splitlines()[-1])
                self.assertEqual(cli.returncode, exit_code(summary["status"]))
                self.assertTrue(summary["verify_match"])
                self.assertLessEqual(summary["sim_calls"], SPEC.sim_budget)
                self.assertEqual(summary["attempts"], summary["sim_calls"] + summary["cache_hits"])
                self.assertEqual(summary["ngspice_invocations"], summary["sim_calls"] + summary["sim_errors"])
                traces.append(data)
            self.assertEqual(traces[0], traces[1])
