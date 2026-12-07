"""Comparison pipeline checks with scripted competitors: no Ollama or ngspice needed."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from filter_design import agent, baseline
from filter_design.baseline import exit_code, write_trace
from filter_design.core import Spec

from . import check_results, compare
from .oracle import grid_metrics, run_oracle
from .test_agent import ScriptedModel
from .test_baseline import ScriptedSimulator
from .test_physics import HAND, cutoff, poles


def fake_sweep(parts, start, stop):
    f0, q = poles(parts)
    freq = start * 10 ** (np.arange(int(round(200 * math.log10(stop / start))) + 1) / 200)
    x = freq / f0
    return freq, -10 * np.log10((1 - x**2)**2 + (x / q)**2), 34


def build(out, crash=None):
    runs = out / "runs"
    runs.mkdir(parents=True)
    for case in compare.CASES:
        spec = Spec.load(compare.ROOT / f"specs/case_{case}.json")
        for seed in compare.SEEDS:
            for method in compare.METHODS:
                name = compare.run_name(case, method, seed)
                if name == crash:
                    (runs / f"{name}.time.json").write_text(json.dumps(dict(wall_s=1.0, exit_code=1)))
                    continue
                pass_at = None if case == "c" else seed + 1
                if method == "baseline":
                    result, events = baseline.run(spec, seed, ScriptedSimulator(pass_at=pass_at))
                else:
                    result, events = agent.run(spec, seed, ScriptedModel([HAND["a"], "x", HAND["a"]]),
                                               ScriptedSimulator(pass_at=pass_at), sleep=lambda s: None)
                write_trace(runs / f"{name}.jsonl", events)
                (runs / f"{name}.time.json").write_text(json.dumps(dict(
                    wall_s=2.0, exit_code=exit_code(result["status"]))))
    (out / "eval").mkdir()
    for case in compare.CASES:
        spec = Spec.load(compare.ROOT / f"specs/case_{case}.json")
        report = run_oracle(case, spec, compare.LABELS[case],
                            simulate=lambda s, p, c=case: dict(passed=c != "c"))
        (out / "eval" / f"oracle_{case}.json").write_text(json.dumps(report))
    env = dict(git={}, model_digest="0" * 64, ngspice=34, ollama="test")
    compare.plots(out, simulate_sweep=fake_sweep)
    compare.report(out, True, env)
    (out / "env.json").write_text(json.dumps(dict(start=env, end=env)))


class ComparisonPipeline(unittest.TestCase):
    def test_outputs_and_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            build(out)
            lines = (out / "results.csv").read_text().splitlines()
            self.assertEqual(len(lines), 41)
            self.assertEqual(lines[0].split(","), compare.COLUMNS)
            text = (out / "summary.md").read_text()
            self.assertIn("**baseline** 5/5", text)
            self.assertIn("Case C check baseline seed 1: ok", text)
            self.assertIn("s1:2", text)
            for case in compare.CASES:
                svg = (out / "plots" / f"case_{case}_seed1.svg").read_text()
                self.assertIn("<polyline", svg)
                self.assertIn("at fs: gain", svg)
            check_results.main(["--out", str(out), "--no-ngspice"])
            checks = {c["check"]: c for c in json.loads((out / "checks.json").read_text())["checks"]}
            for name in ("all 40 runs present", "results.csv matches the traces",
                         "counters, budgets, exit codes, verification",
                         "agent prompts rebuilt, hash-matched and leak-free",
                         "Case C: no PASS and in-tolerance A under the bound", "oracle labels and confirmations",
                         "seed-1 plots", "competitor code never imports evaluation code"):
                self.assertTrue(checks[name]["ok"], (name, checks[name]["problems"]))
            # Tampering with a trace is caught by the CSV and audit checks.
            path = out / "runs" / "case_b_agent_seed2.jsonl"
            events = [json.loads(l) for l in path.read_text().splitlines()]
            next(e for e in events if e["event"] == "llm")["prompt_sha256"] = "0" * 64
            write_trace(path, events)
            check_results.main(["--out", str(out), "--no-ngspice"])
            checks = {c["check"]: c for c in json.loads((out / "checks.json").read_text())["checks"]}
            self.assertFalse(checks["agent prompts rebuilt, hash-matched and leak-free"]["ok"])

    def test_crash_is_excluded_not_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            build(out, crash="case_d_agent_seed4")
            rows, excluded = compare.collect(out)
            row = next(r for r in rows if r["case"] == "d" and r["method"] == "agent" and r["seed"] == 4)
            self.assertEqual((row["status"], row["excluded"]), ("CRASH", True))
            self.assertIn("EXCLUDED(CRASH)", (out / "summary.md").read_text())
            self.assertTrue(any("CRASH" in x for x in excluded))

    def test_oracle_matches_closed_form(self):
        spec = Spec.load(compare.ROOT / "specs/case_a.json")
        m = grid_metrics(spec)
        # Case A hand tuple (11k, 11k, 22n, 10n) at grid indices (25, 25, 16, 12).
        self.assertAlmostEqual(float(m["fc"][25, 25, 16, 12]), cutoff(*poles(HAND["a"])), delta=1e-6)
        self.assertEqual(float(m["V"][25, 25, 16, 12]), 0.0)
        c = Spec.load(compare.ROOT / "specs/case_c.json")
        self.assertEqual(int((grid_metrics(c)["V"] == 0).sum()), 0)


if __name__ == "__main__":
    unittest.main()
