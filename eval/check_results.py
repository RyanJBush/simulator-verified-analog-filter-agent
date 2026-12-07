"""Output checks for an official comparison folder (evaluation only).

    python -m eval.check_results [--out results/official] [--no-ngspice]

Writes checks.json beside the results and exits 0 only if every check passes.
"""
import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

from filter_design import agent as agent_module
from filter_design.agent import REPLAY_FIELDS, replay
from filter_design.baseline import exit_code, run as baseline_run
from filter_design.core import Spec

from .case_c import check_case_c
from .compare import CASES, COLUMNS, HARNESS, LABELS, METHODS, ROOT, SEEDS, collect, read_trace, run_name
from .freeze import check as freeze_check, git_state
from .test_prompt import check_public_text


def pending_attempts(events):
    errored = {e["attempt"] for e in events if e.get("event") == "sim_error"}
    scored = {e["attempt"] for e in events if e.get("event") == "score"}
    return len(errored - scored)


def invariants(events, timing):
    r, spec = events[-1], Spec(**events[0]["spec"])
    problems = []
    if r["attempts"] != (r["sim_calls"] + r["cache_hits"] + r["invalid_parse"] + r["invalid_llm"]
                         + pending_attempts(events)):
        problems.append("attempt invariant")
    if r["ngspice_invocations"] != r["sim_calls"] + r["sim_errors"]:
        problems.append("invocation invariant")
    if r["sim_calls"] > spec.sim_budget or r["attempts"] > spec.attempt_cap:
        problems.append("budget or attempt cap exceeded")
    if timing and timing["exit_code"] != exit_code(r["status"]):
        problems.append(f"exit code {timing['exit_code']} vs status {r['status']}")
    if r["status"] not in HARNESS and r["selected"] is not None and r["verify_match"] is not True:
        problems.append("included run without verification match")
    if r["status"] == "PASS" and not (r["first_pass_call"] == r["sim_calls"] and r["selected"]["metrics"]["passed"]):
        problems.append("PASS bookkeeping")
    return problems


class AuditedReplay:
    """Logged replies in order; every rebuilt prompt must pass the leak check and match its hash."""

    def __init__(self, events):
        self.replies = [(e["prompt_sha256"], e["reply"]) for e in events if e["event"] in ("server_error", "llm")]
        self.index, self.problems = 0, []

    def __call__(self, parts, seed):
        try:
            check_public_text(parts)
        except ValueError as exc:
            self.problems.append(f"prompt {self.index + 1}: {exc}")
        if self.index >= len(self.replies):
            self.index += 1
            return dict(kind="server_error", error="past log", seconds=0.0)
        logged, reply = self.replies[self.index]
        self.index += 1
        if agent_module.prompt_hash(parts) != logged:
            self.problems.append(f"prompt {self.index} hash differs")
        return reply


def offline_agent_audit(events):
    """Rebuild every prompt from the trace (logged replies and metrics, no ngspice)."""
    start = events[0]
    scored = {tuple(e["parts"]): e["metrics"] for e in events if e["event"] == "score"}
    verify = [e["metrics"] for e in events if e["event"] == "verify"]

    def simulate(spec, parts):
        if parts in scored:
            return scored.pop(parts)
        return verify.pop(0)
    llm = AuditedReplay(events)
    result, _ = agent_module.run(Spec(**start["spec"]), start["seed"], llm, simulate,
                                 meta=start.get("model"), sleep=lambda s: None)
    problems = list(llm.problems)
    problems += [f"{k} differs" for k in REPLAY_FIELDS if result[k] != events[-1][k]]
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "official")
    parser.add_argument("--no-ngspice", action="store_true", help="skip the ngspice replays")
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    checks = []

    def record(name, problems):
        checks.append(dict(check=name, ok=not problems, problems=problems))

    rows, excluded = collect(out)
    record("all 40 runs present", [f"{r['case']} {r['method']} seed {r['seed']}" for r in rows if r["status"] == "MISSING"])
    expected = io.StringIO()
    csv_path = out / "results.csv"
    writer = csv.DictWriter(expected, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    actual = csv_path.read_text(encoding="utf-8") if csv_path.exists() else None
    record("results.csv matches the traces", [] if actual == expected.getvalue() else ["results.csv missing or differs"])
    trace_problems, leak_problems = [], []
    for case in CASES:
        for method in METHODS:
            for seed in SEEDS:
                name = run_name(case, method, seed)
                events = read_trace(out / "runs" / f"{name}.jsonl")
                if events is None:
                    continue
                timing_path = out / "runs" / f"{name}.time.json"
                timing = json.loads(timing_path.read_text()) if timing_path.exists() else None
                trace_problems += [f"{name}: {p}" for p in invariants(events, timing)]
                if method == "agent":
                    leak_problems += [f"{name}: {p}" for p in offline_agent_audit(events)]
    record("counters, budgets, exit codes, verification", trace_problems)
    record("agent prompts rebuilt, hash-matched and leak-free", leak_problems)
    case_c = []
    for method in METHODS:
        for seed in SEEDS:
            events = read_trace(out / "runs" / f"{run_name('c', method, seed)}.jsonl")
            if events:
                case_c += [f"{method} seed {seed}: {p}" for p in check_case_c(events)["problems"]]
    record("Case C: no PASS and in-tolerance A under the bound", case_c)
    oracle_problems = []
    for case in CASES:
        path = out / "eval" / f"oracle_{case}.json"
        if not path.exists():
            oracle_problems.append(f"oracle_{case}.json missing")
            continue
        o = json.loads(path.read_text(encoding="utf-8"))
        if o["derived_label"] != LABELS[case]:
            oracle_problems.append(f"case {case}: derived {o['derived_label']} vs declared {LABELS[case]}")
        if case == "c" and (o["analytic_pass_count"] or o["max_A_within_cutoff_and_peaking"] > o["case_c_bound_db"] + 0.05):
            oracle_problems.append("case c oracle contradicts the bound")
    record("oracle labels and confirmations", oracle_problems)
    record("seed-1 plots", [f"case_{c}_seed1.svg" for c in CASES
                            if not (out / "plots" / f"case_{c}_seed1.svg").exists()
                            or "<svg" not in (out / "plots" / f"case_{c}_seed1.svg").read_text(encoding="utf-8")])
    env = json.loads((out / "env.json").read_text(encoding="utf-8")) if (out / "env.json").exists() else None
    freeze_problems = ["env.json missing"] if env is None else freeze_check(env["end"]["model_digest"])
    if env and env["start"]["model_digest"] != env["end"]["model_digest"]:
        freeze_problems.append("model digest changed during the comparison")
    state = git_state()
    if not state.get("available"):
        freeze_problems.append("no git commit")
    elif state["dirty"]:
        freeze_problems.append(f"frozen paths modified: {state['dirty']}")
    if env and env["start"]["git"].get("head") != state.get("head"):
        freeze_problems.append("comparison did not start from the current commit")
    record("freeze, model digest and git state", freeze_problems)
    isolation = []
    for path in sorted((ROOT / "filter_design").glob("*.py")):
        if re.search(r"^\s*(from|import)\s+(\.\.|eval\b)|oracle", path.read_text(encoding="utf-8"), re.M):
            isolation.append(f"{path.name} refers to evaluation code")
    record("competitor code never imports evaluation code", isolation)
    if not args.no_ngspice:
        replays = []
        for case in CASES:
            name = run_name(case, "agent", 1)
            events = read_trace(out / "runs" / f"{name}.jsonl")
            if events:
                outcome = replay(events)
                replays += [f"{name}: {d}" for d in outcome["differences"]]
        record("agent seed-1 traces replay with fresh ngspice", replays)
        events = read_trace(out / "runs" / f"{run_name('a', 'baseline', 1)}.jsonl")
        if events:
            _, fresh = baseline_run(Spec(**events[0]["spec"]), 1)
            same = json.loads(json.dumps(fresh)) == events
            record("baseline case A seed 1 reruns identically", [] if same else ["baseline rerun differs"])
    (out / "checks.json").write_text(json.dumps(dict(checks=checks, excluded=excluded), indent=2) + "\n", encoding="utf-8")
    for c in checks:
        print(f"{'ok  ' if c['ok'] else 'FAIL'} {c['check']}" + ("" if c["ok"] else f": {c['problems'][:5]}"))
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
