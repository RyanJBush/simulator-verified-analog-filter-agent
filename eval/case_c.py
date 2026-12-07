"""Case C trace check: no PASS, and every in-tolerance design stays under the proof bound.

Usage: python -m eval.case_c TRACE.jsonl [...]   (baseline or agent traces)
"""
import json
import math
import sys
from pathlib import Path

from filter_design.core import Spec

ROOT = Path(__file__).resolve().parents[1]
MARGIN_DB = 0.05


def attenuation_bound(spec):
    """Largest A(fs) of any 2nd-order all-pole low-pass meeting the cutoff and peaking limits."""
    k = (spec.fs_hz / (spec.fc_target_hz * (1 - spec.fc_tol_frac)))**2
    q = 1 / math.sqrt(2 * (1 - math.sqrt(1 - 10**(-spec.peak_max_db / 10))))
    linear = 2 - q**-2
    u = (linear + math.sqrt(linear**2 + 4)) / 2
    return 10 * math.log10(1 + k + k * (k - 1) * u * u)


def check_case_c(events, spec=None):
    spec = spec or Spec.load(ROOT / "specs/case_c.json")
    if Spec(**events[0]["spec"]) != spec:
        return dict(bound_db=None, in_tolerance=0, max_in_tolerance_A=None,
                    problems=["trace is not a Case C run"])
    bound = attenuation_bound(spec)
    problems, in_tolerance = [], []
    for event in events:
        if event.get("event") not in ("score", "verify"):
            continue
        m, where = event["metrics"], f"{event['event']} call {event.get('call', '-')}"
        if m["passed"]:
            problems.append(f"PASS reported by {where}")
        if (m["status"] == "OK" and abs(m["fc_err_pct"]) <= 100 * spec.fc_tol_frac
                and m["P"] is not None and m["P"] <= spec.peak_max_db):
            in_tolerance.append(m["A"])
            if m["A"] > bound + MARGIN_DB:
                problems.append(f"{where}: A={m['A']:.4f} dB exceeds bound {bound:.4f} dB")
    result = events[-1]
    if result.get("event") != "result":
        problems.append("trace has no result event")
    elif "PASS" in (result.get("status"), result.get("original_status")):
        problems.append(f"run status {result['status']} (original {result['original_status']})")
    return dict(bound_db=bound, in_tolerance=len(in_tolerance),
                max_in_tolerance_A=max(in_tolerance, default=None), problems=problems)


def main(paths):
    failed = False
    for path in paths:
        events = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        report = check_case_c(events)
        failed |= bool(report["problems"])
        print(f"{path}: {'FAIL' if report['problems'] else 'ok'}  bound={report['bound_db']}  "
              f"in_tolerance={report['in_tolerance']}  max_A={report['max_in_tolerance_A']}")
        for problem in report["problems"]:
            print("  " + problem)
    return 1 if failed or not paths else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
