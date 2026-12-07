"""Local Ollama agent under the baseline's budget, scoring, accounting and verification rules."""
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

from .baseline import Counts, SIM_FAILURES, exit_code, format_report, verification_matches, write_trace
from .core import PART_NAMES, Spec
from .proposal import prompt_parts, schema, validate_proposal
from .simulator import measure

MODEL = "qwen3:4b"
# num_predict bounds a runaway reply; a valid four-token JSON object needs well under 100 tokens.
OPTIONS = dict(num_ctx=8192, num_predict=256, temperature=0.7, top_p=0.8, top_k=20)
REQUEST_TIMEOUT_S = 120
SERVER_RETRY_DELAY_S = 10
STALL_LIMIT = 4


def prompt_text(parts):
    return "\n".join(part.text for part in parts)


def prompt_hash(parts):
    return hashlib.sha256(prompt_text(parts).encode("utf-8")).hexdigest()


class OllamaClient:
    """One blocking, schema-constrained request per attempt. It never retries by itself."""

    def __init__(self, url="http://127.0.0.1:11434", model=MODEL, timeout=REQUEST_TIMEOUT_S):
        self.url, self.model, self.timeout = url.rstrip("/"), model, timeout

    def _request(self, route, body=None, timeout=30):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(f"{self.url}/api/{route}", data=data,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def describe(self):
        tags = self._request("tags")
        model = next((m for m in tags.get("models", []) if m.get("name") == self.model), None)
        if model is None:
            raise RuntimeError(f"Model {self.model} is not installed in Ollama")
        return dict(model=self.model, digest=model.get("digest"),
                    ollama=self._request("version").get("version"))

    def __call__(self, parts, seed):
        body = dict(model=self.model, prompt=prompt_text(parts), stream=False, think=False,
                    format=schema(), options=dict(seed=seed, **OPTIONS))
        started = time.perf_counter()

        def failed(kind, error):
            return dict(kind=kind, error=error, seconds=time.perf_counter() - started)
        try:
            data = self._request("generate", body, timeout=self.timeout)
        except urllib.error.HTTPError as exc:  # before URLError, its parent class
            return failed("server_error", f"HTTP {exc.code}")
        except urllib.error.URLError as exc:
            timed_out = isinstance(exc.reason, TimeoutError)
            return failed("timeout" if timed_out else "server_error", str(exc.reason))
        except TimeoutError:
            return failed("timeout", f"no reply within {self.timeout} s")
        except (OSError, ValueError) as exc:  # connection reset, malformed server reply
            return failed("server_error", f"{type(exc).__name__}: {exc}")
        text = data.get("response") or ""
        return dict(kind="ok" if text.strip() else "empty", text=text,
                    seconds=time.perf_counter() - started, done=data.get("done"),
                    done_reason=data.get("done_reason"), prompt_tokens=data.get("prompt_eval_count"),
                    output_tokens=data.get("eval_count"),
                    thinking_chars=len(data.get("thinking") or ""))


class UnavailableModel:
    """Stands in for a client whose model check failed, so the run records INFRA_ERROR."""

    def __init__(self, error):
        self.error = error

    def __call__(self, parts, seed):
        return dict(kind="server_error", error=self.error, seconds=0.0)


def feedback(record):
    """Evaluator-written result for one scored call, as the agent sees it."""
    m = record["metrics"]
    out = dict(call=record["call"], status=m["status"], passed=m["passed"])
    if m["fc_hz"] is not None:
        out.update(fc_hz=round(m["fc_hz"], 2), fc_err_pct=round(m["fc_err_pct"], 3))
    else:
        out.update(fc_bound=m["fc_bound"], fc_err_bound=m["fc_err_bound"])
    out.update(A_db_at_fs=round(m["A"], 3),
               P_db=None if m["P"] is None else round(m["P"], 4), V=round(m["V"], 4))
    if m["P_lower_bound"]:
        out["P_lower_bound"] = True
    return out


def run(spec, seed, llm, simulate=measure, meta=None, sleep=time.sleep, clock=time.perf_counter):
    started_run = clock()
    counts = Counts()
    cache, history, notice = {}, [], ""
    timing = dict(llm_seconds=0.0, sim_seconds=0.0, verify_seconds=0.0)
    status, streak, timeouts, server_retries = None, 0, 0, 0
    first_reply = first_proposal = None
    events = [dict(event="start", spec=asdict(spec), seed=seed, options=OPTIONS, think=False,
                   request_timeout_s=REQUEST_TIMEOUT_S, model=meta or {})]

    while status is None:
        parts = prompt_parts(spec, spec.sim_budget - counts.sim_calls, history, notice)
        digest = prompt_hash(parts)
        reply = llm(parts, seed)
        timing["llm_seconds"] += reply.get("seconds", 0.0)
        if reply["kind"] == "server_error":
            # The server, not the model, failed: one retry that is not an attempt.
            server_retries += 1
            events.append(dict(event="server_error", before_attempt=counts.attempts + 1, retry=1,
                               prompt_sha256=digest, reply=reply))
            sleep(SERVER_RETRY_DELAY_S)
            reply = llm(parts, seed)
            timing["llm_seconds"] += reply.get("seconds", 0.0)
            if reply["kind"] == "server_error":
                events.append(dict(event="server_error", before_attempt=counts.attempts + 1,
                                   retry=2, prompt_sha256=digest, reply=reply))
                status = "INFRA_ERROR"
                break
        counts.attempts += 1
        attempt = counts.attempts
        tokens = reply.get("prompt_tokens")
        events.append(dict(event="llm", attempt=attempt, prompt_sha256=digest, reply=reply,
                           context_risk=bool(tokens and tokens + OPTIONS["num_predict"] > OPTIONS["num_ctx"])))
        if first_reply is None:
            first_reply = dict(attempt=attempt, kind=reply["kind"], text=reply.get("text"))
        scored = None
        if reply["kind"] in ("timeout", "empty"):
            counts.invalid_llm += 1
            timeouts += reply["kind"] == "timeout"
            streak += 1
            notice = ("The previous request timed out. " if reply["kind"] == "timeout"
                      else "The previous reply was empty. ") + \
                "Return one JSON object with R1, R2, C1 and C2."
            events.append(dict(event="invalid", attempt=attempt, kind="llm_" + reply["kind"]))
        else:
            try:
                proposal = validate_proposal(json.loads(reply["text"]))
            except (ValueError, TypeError) as exc:
                counts.invalid_parse += 1
                streak += 1
                reason = "not valid JSON" if isinstance(exc, json.JSONDecodeError) else str(exc)
                notice = f"The previous reply was rejected: {reason}. Use exactly the permitted tokens."
                events.append(dict(event="invalid", attempt=attempt, kind="parse", error=str(exc)))
            else:
                candidate = tuple(proposal[name] for name in PART_NAMES)
                if first_proposal is None:
                    first_proposal = dict(attempt=attempt, parts=candidate)
                if candidate in cache:
                    counts.cache_hits += 1
                    streak += 1
                    call = cache[candidate]["call"]
                    notice = (f"Duplicate of call #{call}; no simulator call was used. "
                              "Propose a design that has not been simulated.")
                    events.append(dict(event="duplicate", attempt=attempt, parts=candidate, call=call))
                else:
                    for invocation in (1, 2):
                        if invocation == 2:
                            counts.infra_retries += 1
                        started = clock()
                        try:
                            metrics = simulate(spec, candidate)
                        except SIM_FAILURES as exc:
                            timing["sim_seconds"] += clock() - started
                            counts.sim_errors += 1
                            events.append(dict(event="sim_error", attempt=attempt, parts=candidate,
                                               invocation=invocation, error=str(exc)))
                            if invocation == 2 or counts.sim_errors == 3:
                                status = "INFRA_ERROR"
                                break
                        else:
                            timing["sim_seconds"] += clock() - started
                            counts.sim_calls += 1
                            scored = dict(event="score", attempt=attempt, call=counts.sim_calls,
                                          parts=candidate, metrics=metrics)
                            events.append(scored)
                            cache[candidate] = scored
                            history.append((proposal, feedback(scored)))
                            notice, streak = "", 0
                            break
        if status is not None:
            break
        if scored is not None and scored["metrics"]["passed"]:
            status = "PASS"
        elif counts.sim_calls >= spec.sim_budget:
            status = "BUDGET_EXHAUSTED"
        elif counts.attempts >= spec.attempt_cap:
            status = "ATTEMPT_CAP"
        elif streak >= STALL_LIMIT:
            status = "STALLED"

    # Insertion order resolves equal V in favor of the earliest scored call.
    selected = min(cache.values(), key=lambda r: r["metrics"]["V"], default=None)
    original_status, verify_match = status, None
    if selected is not None:
        for verification in (1, 2):
            counts.verify_calls += 1
            started = clock()
            try:
                repeated = simulate(spec, selected["parts"])
            except SIM_FAILURES as exc:
                timing["verify_seconds"] += clock() - started
                events.append(dict(event="verify_error", invocation=verification, error=str(exc)))
                if verification == 2:
                    status = "VERIFY_ERROR"
            else:
                timing["verify_seconds"] += clock() - started
                verify_match = verification_matches(selected["metrics"], repeated)
                events.append(dict(event="verify", metrics=repeated, match=verify_match))
                if not verify_match:
                    status = "VERIFY_MISMATCH"
                break
    summary = dict(event="result", method="agent", status=status, original_status=original_status,
                   selected=selected, first_pass_call=counts.sim_calls if status == "PASS" else None,
                   start=next(iter(cache.values()), None), verify_match=verify_match,
                   first_reply=first_reply, first_proposal=first_proposal, timeouts=timeouts,
                   server_retries=server_retries, wall_seconds=clock() - started_run,
                   **timing, **asdict(counts), ngspice_invocations=counts.ngspice_invocations)
    events.append(summary)
    return summary, events


class ReplayLLM:
    """Returns the logged replies in order and records any prompt that differs from the log."""

    def __init__(self, events):
        self.replies = [(e["prompt_sha256"], e["reply"]) for e in events
                        if e["event"] in ("server_error", "llm")]
        self.index, self.prompt_mismatches = 0, []

    def __call__(self, parts, seed):
        if self.index >= len(self.replies):
            self.index += 1
            return dict(kind="server_error", error="replay ran past the logged replies", seconds=0.0)
        logged_hash, reply = self.replies[self.index]
        self.index += 1
        if prompt_hash(parts) != logged_hash:
            self.prompt_mismatches.append(self.index)
        return reply


REPLAY_FIELDS = ("status", "original_status", "first_pass_call", "verify_match", "sim_calls",
                 "attempts", "cache_hits", "invalid_parse", "invalid_llm", "timeouts",
                 "server_retries", "sim_errors", "infra_retries", "ngspice_invocations")


def replay(events, simulate=measure):
    """Re-score the logged replies with fresh simulations; timings are not compared."""
    start, logged = events[0], events[-1]
    spec = Spec(**start["spec"])
    llm = ReplayLLM(events)
    result, new_events = run(spec, start["seed"], llm, simulate, meta=start.get("model"),
                             sleep=lambda seconds: None)
    differences = [f"{key}: {logged[key]!r} -> {result[key]!r}" for key in REPLAY_FIELDS
                   if logged[key] != result[key]]
    if llm.prompt_mismatches:
        differences.append(f"prompts differ at replies {llm.prompt_mismatches}")
    if llm.index != len(llm.replies):
        differences.append(f"used {llm.index} of {len(llm.replies)} logged replies")
    old = [e for e in events if e["event"] == "score"]
    new = [e for e in new_events if e["event"] == "score"]
    if [tuple(e["parts"]) for e in old] != [tuple(e["parts"]) for e in new]:
        differences.append("scored designs differ")
    else:
        for a, b in zip(old, new):
            if not verification_matches(a["metrics"], b["metrics"]):
                differences.append(f"metrics differ at call {a['call']}")
    return dict(match=not differences, differences=differences, result=result)


def format_agent_report(spec, seed, result):
    lines = format_report(spec, seed, result).split("\n")
    first = result["first_proposal"]
    reply = result["first_reply"]
    if first and first["attempt"] == 1:
        record = next((r for r in [result["start"]] if r and tuple(r["parts"]) == tuple(first["parts"])), None)
        text = " ".join(f"{k}={v}" for k, v in zip(PART_NAMES, first["parts"]))
        lines.insert(1, f"first     attempt 1: {text}"
                     + (f"  V={record['metrics']['V']:.6g}" if record else ""))
    else:
        lines.insert(1, "first     attempt 1: " + (reply["kind"] if reply else "no reply"))
    lines.insert(-1, f"llm       invalid_parse={result['invalid_parse']}  invalid_llm={result['invalid_llm']}  "
                     f"timeouts={result['timeouts']}  server_retries={result['server_retries']}")
    lines.insert(-1, f"time      wall={result['wall_seconds']:.1f}s  llm={result['llm_seconds']:.1f}s  "
                     f"sim={result['sim_seconds']:.1f}s  verify={result['verify_seconds']:.1f}s")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--trace", type=Path, default=Path("agent_trace.jsonl"))
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--replay", type=Path, help="re-score a logged agent trace without Ollama")
    args = parser.parse_args(argv)
    if args.replay:
        try:
            events = [json.loads(line) for line in args.replay.read_text(encoding="utf-8").splitlines()]
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        outcome = replay(events)
        print("replay match: " + ("yes" if outcome["match"] else "no"))
        for difference in outcome["differences"]:
            print("  " + difference)
        return 0 if outcome["match"] else 3
    if args.spec is None:
        parser.error("--spec is required unless --replay is given")
    try:
        spec = Spec.load(args.spec)
        if args.seed < 0:
            raise ValueError("seed must be nonnegative")
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    client = OllamaClient(args.url)
    try:
        meta, llm = client.describe(), client
    except (OSError, ValueError, RuntimeError) as exc:
        meta, llm = dict(model=MODEL, error=str(exc)), UnavailableModel(str(exc))
    result, events = run(spec, args.seed, llm, meta=meta)
    write_trace(args.trace, events)
    print(format_agent_report(spec, args.seed, result))
    return exit_code(result["status"])


if __name__ == "__main__":
    sys.exit(main())
