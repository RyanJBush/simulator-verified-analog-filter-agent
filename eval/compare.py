"""Official comparison: Cases A-D x baseline/agent x seeds 1-5, run as separate CLI processes.

    python -m eval.compare --official [--out results/official] [--max-hours 18] [--rerun-excluded]

Each competitor run is the unchanged `filter_design.baseline` or `filter_design.agent` CLI,
given only a public spec file and a seed. This orchestrator is evaluation code: the oracle,
labels, Case C checks and plots live here and never reach a competitor. Runs are resumable:
a finished run is skipped, and harness failures stay excluded unless --rerun-excluded moves
them to runs/excluded/ and repeats them with the same seed. Outputs, under --out:
    results.csv, summary.md, env.json, plots/case_<x>_seed1.svg, runs/*.jsonl|.txt|.time.json,
    eval/oracle_<x>.json
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from filter_design.agent import OPTIONS, OllamaClient
from filter_design.core import HALF_POWER, PART_NAMES, Spec
from filter_design.simulator import sweep

from .case_c import check_case_c
from .freeze import CASES, METHODS, ROOT, SEEDS, check as freeze_check, git_state, live_digest
from .oracle import random_search_pass_probability, run_oracle

LABELS = dict(a="FEASIBLE", b="FEASIBLE", c="PROVABLY_INFEASIBLE", d="FEASIBLE")
HARNESS = {"INFRA_ERROR", "VERIFY_MISMATCH", "VERIFY_ERROR", "CRASH"}
SHORT = dict(BUDGET_EXHAUSTED="BUDGET", STALLED="STALLED", ATTEMPT_CAP="CAP")
COLUMNS = ["case", "label", "method", "seed", "status", "original_status", "passed", "first_pass_call",
           "V_call1", "sim_calls", "ngspice_invocations", "attempts", "invalid_parse", "invalid_llm",
           "timeouts", "cache_hits", "sim_errors", "infra_retries", "server_retries", "verify_calls",
           "verify_match", "R1", "R2", "C1", "C2", "fc_hz", "fc_bound", "fc_err_pct", "fc_err_bound",
           "A_db", "P_db", "P_lower_bound", "V", "V_lower_bound", "distinct_designs", "llm_seconds",
           "wall_s", "excluded", "trace"]


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def run_name(case, method, seed):
    return f"case_{case}_{method}_seed{seed}"


def read_trace(path):
    try:
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError):
        return None
    return events if events and events[-1].get("event") == "result" else None


def run_status(runs, name):
    events = read_trace(runs / f"{name}.jsonl")
    return "CRASH" if events is None else events[-1]["status"]


def execute(runs, case, method, seed):
    name = run_name(case, method, seed)
    trace = runs / f"{name}.jsonl"
    command = [sys.executable, "-m", f"filter_design.{method}", "--spec", f"specs/case_{case}.json",
               "--seed", str(seed), "--trace", str(trace)]
    started, clock = utc(), time.perf_counter()
    cli = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    seconds = time.perf_counter() - clock
    (runs / f"{name}.txt").write_text(cli.stdout + cli.stderr, encoding="utf-8")
    (runs / f"{name}.time.json").write_text(json.dumps(dict(
        wall_s=seconds, exit_code=cli.returncode, started_utc=started, finished_utc=utc(),
        command=command[1:]), indent=2) + "\n", encoding="utf-8")
    return seconds


def move_excluded(runs, name):
    target = runs / "excluded"
    target.mkdir(exist_ok=True)
    k = 1 + len(list(target.glob(f"{name}.*.jsonl")))
    for suffix in (".jsonl", ".txt", ".time.json"):
        source = runs / f"{name}{suffix}"
        if source.exists():
            source.replace(target / f"{name}.{k}{suffix}")


def spent_hours(runs):
    return sum(json.loads(p.read_text())["wall_s"] for p in runs.glob("*.time.json")) / 3600


def environment(out, digest):
    def pkg(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    client = OllamaClient()
    try:
        ollama = client._request("version").get("version")
        loaded = client._request("ps").get("models", [])
    except Exception as exc:  # recorded only
        ollama, loaded = f"unavailable: {exc}", []
    _, _, spice = sweep(("10k", "10k", "10n", "10n"), 10, 100000)
    freeze = ROOT / "freeze.json"
    return dict(python=platform.python_version(), platform=platform.platform(), numpy=pkg("numpy"),
                pyspice=pkg("PySpice"), ngspice=spice, gpu=gpu, ollama=ollama, model_digest=digest,
                ollama_loaded=[dict(name=m.get("name"), size=m.get("size"), size_vram=m.get("size_vram"))
                               for m in loaded],
                agent_options=OPTIONS, git=git_state(),
                freeze_sha256=hashlib.sha256(freeze.read_bytes()).hexdigest() if freeze.exists() else None,
                argv=sys.argv, out=str(out))


def row(case, method, seed, events, wall_s, excluded, trace):
    r = events[-1]
    selected = r["selected"]
    m = selected["metrics"] if selected else {}
    parts = selected["parts"] if selected else [None] * 4
    llm = r.get("llm_seconds")
    return dict(case=case, label=LABELS[case], method=method, seed=seed, status=r["status"],
                original_status=r["original_status"], passed=r["status"] == "PASS",
                first_pass_call=r["first_pass_call"],
                V_call1=r["start"]["metrics"]["V"] if r["start"] else None,
                **{k: r.get(k, 0) for k in ("sim_calls", "ngspice_invocations", "attempts", "invalid_parse",
                                            "invalid_llm", "timeouts", "cache_hits", "sim_errors",
                                            "infra_retries", "server_retries", "verify_calls")},
                verify_match=r["verify_match"], **dict(zip(PART_NAMES, parts)),
                fc_hz=m.get("fc_hz"), fc_bound=m.get("fc_bound"), fc_err_pct=m.get("fc_err_pct"),
                fc_err_bound=m.get("fc_err_bound"), A_db=m.get("A"), P_db=m.get("P"),
                P_lower_bound=m.get("P_lower_bound"), V=m.get("V"), V_lower_bound=m.get("V_lower_bound"),
                distinct_designs=sum(1 for e in events if e.get("event") == "score"),
                llm_seconds=llm, wall_s=wall_s, excluded=excluded, trace=trace)


def collect(out):
    runs, rows, excluded = out / "runs", [], []
    for case in CASES:
        for method in METHODS:
            for seed in SEEDS:
                name = run_name(case, method, seed)
                events = read_trace(runs / f"{name}.jsonl")
                timing = runs / f"{name}.time.json"
                wall = json.loads(timing.read_text())["wall_s"] if timing.exists() else None
                if events is None:
                    crashed = timing.exists()  # the CLI ran but left no complete trace
                    rows.append(dict(case=case, label=LABELS[case], method=method, seed=seed,
                                     status="CRASH" if crashed else "MISSING", excluded=crashed,
                                     wall_s=wall, trace=None))
                    if crashed:
                        excluded.append(f"{name} (CRASH: no complete trace)")
                    continue
                is_excluded = events[-1]["status"] in HARNESS
                if is_excluded:
                    excluded.append(name)
                rows.append(row(case, method, seed, events, wall, is_excluded, f"runs/{name}.jsonl"))
    for path in sorted((runs / "excluded").glob("*.jsonl")) if (runs / "excluded").exists() else []:
        excluded.append(f"excluded/{path.name} (replaced by a rerun)")
    return rows, excluded


def write_csv(out, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    (out / "results.csv").write_text(buffer.getvalue(), encoding="utf-8")


def seed_cells(rows):
    cells = []
    for r in sorted(rows, key=lambda r: r["seed"]):
        if r["status"] == "PASS":
            cells.append(f"s{r['seed']}:{r['first_pass_call']}")
        elif r["status"] == "MISSING":
            cells.append(f"s{r['seed']}:×MISSING")
        elif r.get("excluded"):
            cells.append(f"s{r['seed']}:×EXCLUDED({r['status']})")
        else:
            cells.append(f"s{r['seed']}:×{SHORT.get(r['status'], r['status'])}")
    return "  ".join(cells)


def summary(out, rows, excluded, oracles, case_c, complete, env):
    lines = ["# Official comparison summary", "",
             f"- Freeze commit: {env['git'].get('head')}  (frozen files clean: {not env['git'].get('dirty')})",
             f"- Model: qwen3:4b, digest {env['model_digest'][:12]}…; ngspice {env['ngspice']}; Ollama {env['ollama']}",
             f"- Complete: {complete}.  Competitor compute: {sum(r.get('wall_s') or 0 for r in rows) / 3600:.2f} h",
             "- Successes out of five, then each seed (number = calls to first PASS; × = no PASS and why).", ""]
    for case in CASES:
        o = oracles.get(case, {})
        lines.append(f"## Case {case.upper()} — {LABELS[case]} (evaluation only: {o.get('analytic_pass_count')} of "
                     f"{o.get('grid_size')} grid designs pass analytically; ngspice confirmed "
                     f"{o.get('confirmations_passed')}/5; derived label {o.get('derived_label')})")
        for method in METHODS:
            group = [r for r in rows if r["case"] == case and r["method"] == method]
            usable = [r for r in group if r["status"] != "MISSING" and not r.get("excluded")]
            passes = [r for r in usable if r["status"] == "PASS"]
            calls = [r["first_pass_call"] for r in passes]
            median = f"median first-pass call {statistics.median(calls):g} (n={len(calls)})" if calls else "no passes"
            counts = {s: sum(1 for r in usable if r["status"] == s)
                      for s in ("BUDGET_EXHAUSTED", "STALLED", "ATTEMPT_CAP")}
            verify = sum(1 for r in group if r["status"] in ("VERIFY_MISMATCH", "VERIFY_ERROR"))
            lines.append(f"- **{method}** {len(passes)}/5 — {seed_cells(group)}; {median}; "
                         f"budget {counts['BUDGET_EXHAUSTED']}, stalled {counts['STALLED']}, "
                         f"attempt cap {counts['ATTEMPT_CAP']}, verification failures {verify}, "
                         f"excluded {sum(1 for r in group if r.get('excluded'))}")
        if case == "c":
            for name, report in case_c.items():
                verdict = "ok" if not report["problems"] else "; ".join(report["problems"])
                lines.append(f"  - Case C check {name}: {verdict} (max in-tolerance A "
                             f"{report['max_in_tolerance_A']}, bound {report['bound_db']:.3f} dB)")
        lines.append(f"- Seed-1 plot: plots/case_{case}_seed1.svg")
        lines.append("")
    agent_rows = [r for r in rows if r["method"] == "agent" and r["status"] not in ("MISSING", "CRASH")]
    if agent_rows:
        requests = sum((r["attempts"] or 0) + (r["server_retries"] or 0) for r in agent_rows)
        llm = sum(r["llm_seconds"] or 0 for r in agent_rows)
        lines += ["## Agent behaviour", "",
                  f"- Distinct designs simulated per run: "
                  f"{', '.join(str(r['distinct_designs']) for r in agent_rows)}",
                  f"- Mean model latency {llm / requests:.1f} s per request over {requests} requests; "
                  f"timeouts {sum(r['timeouts'] or 0 for r in agent_rows)}", ""]
    lines += ["## Reference only", "",
              "- Chance that 30 distinct uniformly random designs include a pass (from the oracle counts): "
              + ", ".join(f"{c.upper()} {random_search_pass_probability(oracles[c]['analytic_pass_count'], oracles[c]['grid_size']):.3f}"
                          for c in CASES if c in oracles), "",
              "## Excluded runs", ""] + ([f"- {x}" for x in excluded] or ["- none"])
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def svg_plot(spec, case, curves, path):
    """Dependency-free log-frequency magnitude plot with requirement markers."""
    import math
    w, h, left, right, top, bottom = 760, 440, 70, 20, 40, 130
    ymin, ymax = -80.0, 6.0
    lx0, lx1 = math.log10(spec.start), math.log10(spec.stop)
    X = lambda f: left + (math.log10(f) - lx0) / (lx1 - lx0) * (w - left - right)
    Y = lambda g: top + (ymax - min(max(g, ymin), ymax)) / (ymax - ymin) * (h - top - bottom)
    e = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" font-family="sans-serif" font-size="12">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="{left}" y="22" font-size="14">Case {case.upper()}, seed 1: |H(f)| of each method\'s selected design</text>']
    lo, hi = spec.fc_target_hz * (1 - spec.fc_tol_frac), spec.fc_target_hz * (1 + spec.fc_tol_frac)
    e.append(f'<rect x="{X(lo):.1f}" y="{top}" width="{X(hi) - X(lo):.1f}" height="{h - top - bottom}" fill="#2ca02c" fill-opacity="0.18" stroke="none"/>')
    for decade in range(math.ceil(lx0), math.floor(lx1) + 1):
        x = X(10 ** decade)
        e.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{h - bottom}" stroke="#ddd"/>')
        e.append(f'<text x="{x:.1f}" y="{h - bottom + 16}" text-anchor="middle">{10 ** decade:g}</text>')
    for g in range(-80, 1, 20):
        e.append(f'<line x1="{left}" y1="{Y(g):.1f}" x2="{w - right}" y2="{Y(g):.1f}" stroke="#eee"/>')
        e.append(f'<text x="{left - 6}" y="{Y(g) + 4:.1f}" text-anchor="end">{g}</text>')
    e.append(f'<text x="{(left + w - right) / 2}" y="{h - bottom + 34}" text-anchor="middle">Frequency (Hz)</text>')
    e.append(f'<text transform="translate(20,{(top + h - bottom) / 2}) rotate(-90)" text-anchor="middle">Gain (dB, 0 dB = DC)</text>')
    for y, color, text, anchor, x in ((HALF_POWER, "#555", "−3.0103 dB", "end", w - right - 4),
                                      (spec.peak_max_db, "#9467bd", f"+P_max {spec.peak_max_db:g} dB", "start", left + 4)):
        e.append(f'<line x1="{left}" y1="{Y(y):.1f}" x2="{w - right}" y2="{Y(y):.1f}" stroke="{color}" stroke-dasharray="4 3"/>')
        e.append(f'<text x="{x}" y="{Y(y) - 4:.1f}" text-anchor="{anchor}" fill="{color}">{text}</text>')
    xs = X(spec.fs_hz)
    e.append(f'<line x1="{xs:.1f}" y1="{top}" x2="{xs:.1f}" y2="{h - bottom}" stroke="#ff7f0e"/>')
    e.append(f'<rect x="{xs - 14:.1f}" y="{Y(-spec.a_min_db) - 7:.1f}" width="28" height="14" fill="none" stroke="#ff7f0e" stroke-width="2"/>')
    e.append(f'<text x="{xs + 18:.1f}" y="{Y(-spec.a_min_db) + 20:.1f}" fill="#ff7f0e">at fs: gain ≤ −{spec.a_min_db:g} dB</text>')
    legend_y = h - bottom + 56
    for i, c in enumerate(curves):
        color = {"baseline": "#1f77b4", "agent": "#d62728"}[c["method"]]
        y = legend_y + 18 * i
        if c.get("freq") is None:
            e.append(f'<text x="{left}" y="{y}" fill="{color}">{c["method"]}: no design evaluated ({c["status"]})</text>')
            continue
        points = " ".join(f"{X(f):.1f},{Y(g):.1f}" for f, g in zip(c["freq"], c["gain"]))
        dash = "" if c["passed"] else ' stroke-dasharray="7 4"'
        e.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        if c.get("fc_hz"):
            e.append(f'<circle cx="{X(c["fc_hz"]):.1f}" cy="{Y(HALF_POWER):.1f}" r="4" fill="{color}"/>')
        verdict = "PASS" if c["passed"] else f"FAIL ({c['status']})"
        design = " ".join(f"{k}={v}" for k, v in zip(PART_NAMES, c["parts"]))
        e.append(f'<line x1="{left}" y1="{y - 4}" x2="{left + 24}" y2="{y - 4}" stroke="{color}" stroke-width="2"{dash}/>')
        e.append(f'<text x="{left + 30}" y="{y}">{c["method"]}: {design} — {verdict}</text>')
    e.append(f'<text x="{w - right}" y="{legend_y}" text-anchor="end" fill="#2ca02c">shaded: fc target ± tol</text>')
    e.append("</svg>")
    path.write_text("\n".join(e) + "\n", encoding="utf-8")


def plots(out, simulate_sweep=sweep):
    folder = out / "plots"
    folder.mkdir(exist_ok=True)
    count = 0
    for case in CASES:
        spec = Spec.load(ROOT / f"specs/case_{case}.json")
        curves = []
        for method in METHODS:
            events = read_trace(out / "runs" / f"{run_name(case, method, 1)}.jsonl")
            result = events[-1] if events else dict(status="MISSING", selected=None)
            selected = result.get("selected")
            curve = dict(method=method, status=result["status"], passed=result["status"] == "PASS")
            if selected:
                freq, gain, _ = simulate_sweep(tuple(selected["parts"]), spec.start, spec.stop)
                count += 1
                curve.update(parts=selected["parts"], freq=list(freq), gain=list(gain),
                             fc_hz=selected["metrics"]["fc_hz"])
            curves.append(curve)
        svg_plot(spec, case, curves, folder / f"case_{case}_seed1.svg")
    return count


def oracle_reports(out):
    folder = out / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    reports = {}
    for case in CASES:
        path = folder / f"oracle_{case}.json"
        if not path.exists():
            spec = Spec.load(ROOT / f"specs/case_{case}.json")
            path.write_text(json.dumps(run_oracle(case, spec, LABELS[case]), indent=2) + "\n", encoding="utf-8")
        reports[case] = json.loads(path.read_text(encoding="utf-8"))
    return reports


def report(out, complete, env):
    rows, excluded = collect(out)
    write_csv(out, rows)
    case_c = {}
    for method in METHODS:
        for seed in SEEDS:
            events = read_trace(out / "runs" / f"{run_name('c', method, seed)}.jsonl")
            if events:
                case_c[f"{method} seed {seed}"] = check_case_c(events)
    oracles = oracle_reports(out)
    summary(out, rows, excluded, oracles, case_c, complete, env)
    return rows, excluded, case_c


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--official", action="store_true", help="require a clean, matching freeze")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "official")
    parser.add_argument("--max-hours", type=float, default=18.0, help="stop launching runs past this compute")
    parser.add_argument("--rerun-excluded", action="store_true")
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    runs = out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    try:
        digest = live_digest()
    except Exception as exc:
        print(f"Ollama is not reachable: {exc}")
        return 3
    if args.official:
        problems = freeze_check(digest)
        state = git_state()
        if not state.get("available"):
            problems.append("no git freeze commit")
        elif state["dirty"]:
            problems.append(f"frozen paths modified since the freeze commit: {state['dirty']}")
        if problems:
            print("Refusing to start: " + "; ".join(problems))
            return 2
    env = dict(start=environment(out, digest), started_utc=utc())
    oracle_reports(out)
    complete = True
    for seed in SEEDS:
        for case in CASES:
            for method in METHODS:
                name = run_name(case, method, seed)
                started_before = any((runs / f"{name}{x}").exists() for x in (".jsonl", ".time.json"))
                status = run_status(runs, name) if started_before else None
                if status is not None and status not in HARNESS:
                    continue
                if status in HARNESS and not args.rerun_excluded:
                    continue
                if spent_hours(runs) >= args.max_hours:
                    complete = False
                    break
                if status in HARNESS:
                    move_excluded(runs, name)
                seconds = execute(runs, case, method, seed)
                print(f"{name}: {run_status(runs, name)} in {seconds:.1f} s "
                      f"(competitor compute {spent_hours(runs):.2f} h)", flush=True)
    env.update(end=environment(out, digest), finished_utc=utc(), plot_sweeps=plots(out))
    (out / "env.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    rows, excluded, case_c = report(out, complete, env["end"])
    missing = sum(1 for r in rows if r["status"] == "MISSING")
    print((out / "summary.md").read_text(encoding="utf-8"))
    if not complete or missing:
        print(f"INCOMPLETE: {missing} runs missing; rerun the same command to resume.")
        return 4
    return 3 if excluded or any(r["problems"] for r in case_c.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
