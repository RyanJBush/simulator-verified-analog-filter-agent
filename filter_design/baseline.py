"""Seeded discrete compass search with per-run accounting and fresh verification."""
import argparse
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .core import GRIDS, PART_NAMES, Spec
from .simulator import measure


@dataclass
class Counts:
    sim_calls: int = 0
    attempts: int = 0
    cache_hits: int = 0
    sim_errors: int = 0
    infra_retries: int = 0
    verify_calls: int = 0
    invalid_parse: int = 0
    invalid_llm: int = 0

    @property
    def ngspice_invocations(self):
        return self.sim_calls + self.sim_errors


def compass(seed):
    """Yield indices, receiving each point's V from the caller (cached or measured)."""
    rng = np.random.default_rng(seed)
    current = tuple(int(rng.integers(len(grid))) for grid in GRIDS)
    best = yield current
    steps = (4, 4, 2, 2)
    while True:
        improved = False
        for axis, step in enumerate(steps):
            for delta in (step, -step):
                index = current[axis] + delta
                if not 0 <= index < len(GRIDS[axis]):
                    continue
                candidate = current[:axis] + (index,) + current[axis + 1:]
                value = yield candidate
                if best - value > 1e-9:
                    current, best, improved = candidate, value, True
                    break
            if improved:
                break
        if not improved:
            if max(steps) == 1:
                return
            steps = tuple(max(1, step // 2) for step in steps)


def verification_matches(original, repeated):
    for field in ("status", "passed", "fc_bound", "fc_err_bound", "P_lower_bound", "V_lower_bound",
                  "PEAK_NEAR_LIMIT", "RECROSS"):
        if original[field] != repeated[field]:
            return False
    for field in ("fc_hz", "A", "P"):
        x, y = original[field], repeated[field]
        if x is None or y is None:
            if x != y:
                return False
        elif field == "fc_hz":
            if not math.isclose(x, y, rel_tol=1e-6):
                return False
        elif abs(x - y) > 1e-6:
            return False
    return True


SIM_FAILURES = (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired)


def run(spec, seed, simulate=measure):
    counts = Counts()
    cache = {}
    events = [dict(event="start", spec=asdict(spec), seed=seed)]
    search = compass(seed)
    indices = next(search)
    status = None
    while status is None:
        parts = tuple(grid[index] for grid, index in zip(GRIDS, indices))
        counts.attempts += 1
        if parts in cache:
            counts.cache_hits += 1
            record = cache[parts]
            events.append(dict(event="duplicate", attempt=counts.attempts, parts=parts, call=record["call"]))
        else:
            for invocation in (1, 2):
                if invocation == 2:
                    counts.infra_retries += 1
                try:
                    metrics = simulate(spec, parts)
                except SIM_FAILURES as exc:
                    counts.sim_errors += 1
                    events.append(dict(event="sim_error", attempt=counts.attempts, parts=parts,
                                       invocation=invocation, error=str(exc)))
                    if invocation == 2 or counts.sim_errors == 3:
                        status = "INFRA_ERROR"
                        break
                else:
                    counts.sim_calls += 1
                    record = dict(event="score", attempt=counts.attempts, call=counts.sim_calls,
                                  parts=parts, metrics=metrics)
                    events.append(record)
                    cache[parts] = record
                    break
        if status is not None:
            break
        if record["metrics"]["passed"]:
            status = "PASS"
        elif counts.sim_calls >= spec.sim_budget:
            status = "BUDGET_EXHAUSTED"
        elif counts.attempts >= spec.attempt_cap:
            status = "ATTEMPT_CAP"
        else:
            try:
                indices = search.send(record["metrics"]["V"])
            except StopIteration:
                status = "STALLED"

    # Insertion order resolves equal V in favor of the earliest scored call.
    selected = min(cache.values(), key=lambda r: r["metrics"]["V"], default=None)
    original_status = status
    verify_match = None
    if selected is not None:
        for verification in (1, 2):
            counts.verify_calls += 1
            try:
                repeated = simulate(spec, selected["parts"])
            except SIM_FAILURES as exc:
                events.append(dict(event="verify_error", invocation=verification, error=str(exc)))
                if verification == 2:
                    status = "VERIFY_ERROR"
            else:
                verify_match = verification_matches(selected["metrics"], repeated)
                events.append(dict(event="verify", metrics=repeated, match=verify_match))
                if not verify_match:
                    status = "VERIFY_MISMATCH"
                break
    summary = dict(event="result", status=status, original_status=original_status,
                   selected=selected, first_pass_call=counts.sim_calls if status == "PASS" else None,
                   start=next(iter(cache.values()), None), verify_match=verify_match,
                   **asdict(counts), ngspice_invocations=counts.ngspice_invocations)
    events.append(summary)
    return summary, events


def write_trace(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8", newline="\n") as file:
        temporary = Path(file.name)
        try:
            for event in events:
                file.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def exit_code(status):
    if status in {"INFRA_ERROR", "VERIFY_MISMATCH", "VERIFY_ERROR"}:
        return 3
    return 0 if status == "PASS" else 1


def format_report(spec, seed, result):
    def design(record):
        return " ".join(f"{k}={v}" for k, v in zip(PART_NAMES, record["parts"]))

    lines = [f"spec      fc={spec.fc_target_hz:g} Hz +/-{100*spec.fc_tol_frac:g}%  "
             f"fs={spec.fs_hz:g} Hz  A_min={spec.a_min_db:g} dB  P_max={spec.peak_max_db:g} dB  seed={seed}"]
    start, selected = result["start"], result["selected"]
    if start:
        lines.append(f"start     {design(start)}  V={start['metrics']['V']:.6g}")
    else:
        lines.append("start     no scored design")
    if selected:
        m = selected["metrics"]
        cutoff = f"{m['fc_hz']:.4f} Hz" if m["fc_hz"] is not None else m["fc_bound"]
        error = f"{m['fc_err_pct']:+.4f}%" if m["fc_err_pct"] is not None else m["fc_err_bound"]
        peak = "n/a" if m["P"] is None else f"{m['P']:.5f} dB"
        if m["P_lower_bound"]:
            peak += " (lower bound)"
        lines += [f"selected  {design(selected)}",
                  f"cutoff    {cutoff} ({error}) [half-power -3.0103 dB]  status={m['status']}",
                  f"stopband  A({spec.fs_hz:g} Hz)={m['A']:.5f} dB", f"peaking   {peak}"]
    else:
        lines.append("selected  none (no candidate evaluated)")
    lines += [f"budget    sim_calls={result['sim_calls']}/{spec.sim_budget}  attempts={result['attempts']}  "
              f"cache_hits={result['cache_hits']}  sim_errors={result['sim_errors']}  "
              f"infra_retries={result['infra_retries']}  ngspice_invocations={result['ngspice_invocations']}",
              f"verify    verify_calls={result['verify_calls']}  match="
              + {True: "yes", False: "no", None: "n/a"}[result["verify_match"]]]
    status = result["status"]
    outcome = ("HARNESS FAILURE" if exit_code(status) == 3 else "FAIL") + f" ({status})"
    if status == "PASS":
        outcome = f"PASS (first pass at call {result['first_pass_call']})"
    return "\n".join(lines + ["result    " + outcome])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--trace", type=Path, default=Path("trace.jsonl"))
    args = parser.parse_args(argv)
    try:
        spec = Spec.load(args.spec)
        if args.seed < 0:
            raise ValueError("seed must be nonnegative")
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    result, events = run(spec, args.seed)
    write_trace(args.trace, events)
    print(format_report(spec, args.seed, result))
    return exit_code(result["status"])


if __name__ == "__main__":
    sys.exit(main())
