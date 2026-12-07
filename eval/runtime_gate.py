"""A5 runtime gate: time one Case A seed-1 run of each method separately, then project.

This never freezes the experiment and never runs a held-out case. It writes only to
evidence/pilot/. Usage:
    python -m eval.runtime_gate [--hours-used H] [--remaining-dev-hours D]
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from filter_design.agent import REQUEST_TIMEOUT_S
from filter_design.core import Spec

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "pilot"
CAP_HOURS = 30
RUNS_PER_METHOD = 4 * 5  # Cases A-D, seeds 1-5, rerun after the freeze


def timed(module, trace):
    command = [sys.executable, "-m", module, "--spec", "specs/case_a.json", "--seed", "1",
               "--trace", str(trace)]
    started = time.perf_counter()
    cli = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    seconds = time.perf_counter() - started
    (trace.with_suffix(".txt")).write_text(cli.stdout + cli.stderr, encoding="utf-8")
    summary = json.loads(trace.read_text(encoding="utf-8").splitlines()[-1]) if trace.exists() else None
    return dict(exit_code=cli.returncode, seconds=seconds, summary=summary, report=cli.stdout)


def project(spec, baseline, agent):
    a = agent["summary"]
    requests = a["attempts"] + a["server_retries"]
    llm_per_request = a["llm_seconds"] / requests if requests else REQUEST_TIMEOUT_S
    sim_per_call = (a["sim_seconds"] / a["ngspice_invocations"] if a["ngspice_invocations"]
                    else baseline["seconds"] / max(baseline["summary"]["ngspice_invocations"], 1))
    overhead = agent["seconds"] - a["wall_seconds"] + a["verify_seconds"]
    # A run that uses its whole simulator budget at the pilot's ratio of attempts to calls.
    fill_attempts = (spec.attempt_cap if not a["sim_calls"] else
                     min(spec.attempt_cap, math.ceil(a["attempts"] * spec.sim_budget / a["sim_calls"])))
    budget_fill = llm_per_request * fill_attempts + sim_per_call * spec.sim_budget + overhead
    worst = REQUEST_TIMEOUT_S * spec.attempt_cap + sim_per_call * spec.sim_budget + overhead
    per_run = dict(baseline_measured_s=baseline["seconds"], agent_measured_s=agent["seconds"],
                   agent_budget_fill_s=max(agent["seconds"], budget_fill), agent_timeout_worst_s=worst,
                   llm_s_per_request=llm_per_request, sim_s_per_call=sim_per_call,
                   fill_attempts=fill_attempts)
    hours = lambda seconds: RUNS_PER_METHOD * seconds / 3600
    totals = dict(baseline_h=hours(baseline["seconds"]), agent_measured_h=hours(agent["seconds"]),
                  agent_budget_fill_h=hours(per_run["agent_budget_fill_s"]),
                  agent_timeout_worst_h=hours(worst))
    totals["expected_compute_h"] = totals["baseline_h"] + totals["agent_budget_fill_h"]
    totals["worst_compute_h"] = totals["baseline_h"] + totals["agent_timeout_worst_h"]
    return per_run, totals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours-used", type=float, help="project hours spent so far")
    parser.add_argument("--remaining-dev-hours", type=float, help="estimated build hours left")
    args = parser.parse_args(argv)
    spec = Spec.load(ROOT / "specs/case_a.json")
    OUT.mkdir(parents=True, exist_ok=True)
    baseline = timed("filter_design.baseline", OUT / "baseline_case_a_seed1.jsonl")
    agent = timed("filter_design.agent", OUT / "agent_case_a_seed1.jsonl")
    m1 = ROOT / "evidence" / "case_a_seed1.jsonl"
    report = dict(baseline=dict(exit_code=baseline["exit_code"], seconds=baseline["seconds"],
                                status=(baseline["summary"] or {}).get("status"),
                                matches_m1_trace=(OUT / "baseline_case_a_seed1.jsonl").read_bytes()
                                == m1.read_bytes() if m1.exists() else None),
                  agent=dict(exit_code=agent["exit_code"], seconds=agent["seconds"]),
                  runs_per_method=RUNS_PER_METHOD, cap_hours=CAP_HOURS)
    usable = agent["summary"] and baseline["summary"] and agent["exit_code"] in (0, 1)
    if usable:
        report["per_run"], report["totals"] = project(spec, baseline, agent)
        if args.hours_used is not None:
            left = CAP_HOURS - args.hours_used
            needed = report["totals"]["expected_compute_h"] + (args.remaining_dev_hours or 0)
            worst = report["totals"]["worst_compute_h"] + (args.remaining_dev_hours or 0)
            report["cap"] = dict(hours_used=args.hours_used, remaining_dev_hours=args.remaining_dev_hours,
                                 hours_left=left, expected_needed_h=needed, worst_needed_h=worst,
                                 expected_fits=needed <= left, worst_fits=worst <= left)
    (OUT / "runtime_gate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(baseline["report"])
    print(agent["report"])
    print(json.dumps({k: report.get(k) for k in ("baseline", "per_run", "totals", "cap")}, indent=2))
    print("Not frozen; no held-out case was run.")
    return 0 if usable and baseline["exit_code"] in (0, 1) else 3


if __name__ == "__main__":
    sys.exit(main())
