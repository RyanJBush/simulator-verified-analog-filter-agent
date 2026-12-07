"""Four-request Case A diagnostic: does qwen3:4b pick whatever token the schema lists first?

Rebuilds the pilot's initial prompt (attempt 1) and first feedback prompt (attempt 2) from
evidence/pilot/agent_case_a_seed1.jsonl, checks both against the logged prompt hashes, and
sends each once with the original schema and once with a fixed shuffled schema whose first
entry differs for every component. Prompt text, seed and options are identical within a pair.
Reads the pilot evidence without changing it; writes only evidence/diagnostics/.
Usage: python -m eval.enum_order_diagnostic [--url http://127.0.0.1:11434]
"""
import argparse
import hashlib
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

from filter_design.agent import MODEL, OPTIONS, feedback, prompt_text
from filter_design.core import PART_NAMES, Spec
from filter_design.proposal import prompt_parts, schema, validate_proposal

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "evidence" / "pilot" / "agent_case_a_seed1.jsonl"
OUT = ROOT / "evidence" / "diagnostics" / "enum_order_case_a_seed1.json"
SHUFFLE_SEED = 20261204


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shuffled_schema(original):
    """Fixed permutation per component; redraw until the first entry differs from the original."""
    rng = random.Random(SHUFFLE_SEED)
    out = json.loads(json.dumps(original))
    for name in PART_NAMES:
        values = list(original["properties"][name]["enum"])
        order = values[:]
        while order[0] == values[0]:
            rng.shuffle(order)
        assert sorted(order) == sorted(values)
        out["properties"][name]["enum"] = order
    return out


def pilot_prompts(events):
    start = events[0]
    spec = Spec(**start["spec"])
    llm = {e["attempt"]: e for e in events if e["event"] == "llm"}
    first_score = next(e for e in events if e["event"] == "score" and e["call"] == 1)
    initial = prompt_parts(spec, spec.sim_budget)
    proposal = json.loads(llm[1]["reply"]["text"])
    after_feedback = prompt_parts(spec, spec.sim_budget - 1, [(proposal, feedback(first_score))])
    prompts = dict(initial=prompt_text(initial), first_feedback=prompt_text(after_feedback))
    logged = dict(initial=llm[1]["prompt_sha256"], first_feedback=llm[2]["prompt_sha256"])
    return start, prompts, logged, dict(initial=llm[1]["reply"]["text"], first_feedback=llm[2]["reply"]["text"])


def post(url, route, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(f"{url}/api/{route}", data=data,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def loaded_models(url):
    try:
        return [dict(name=m.get("name"), size=m.get("size"), size_vram=m.get("size_vram"))
                for m in post(url, "ps").get("models", [])]
    except OSError as exc:
        return f"unavailable: {exc}"


def positions(proposal, order):
    return {name: order["properties"][name]["enum"].index(proposal[name]) for name in PART_NAMES}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    args = parser.parse_args(argv)
    url = args.url.rstrip("/")
    pilot_bytes = PILOT.read_bytes()
    events = [json.loads(line) for line in pilot_bytes.decode("utf-8").splitlines()]
    start, prompts, logged, pilot_replies = pilot_prompts(events)
    hashes = {label: sha(text) for label, text in prompts.items()}
    if hashes != logged:
        print(f"Rebuilt prompts do not match the pilot log: {hashes} vs {logged}")
        return 2
    schemas = dict(original=schema(), shuffled=shuffled_schema(schema()))
    for name in PART_NAMES:
        assert schemas["shuffled"]["properties"][name]["enum"][0] != schemas["original"]["properties"][name]["enum"][0]
    options = dict(seed=start["seed"], **OPTIONS)
    record = dict(model=MODEL, pilot_model=start["model"], options=options, think=False,
                  shuffle_seed=SHUFFLE_SEED, pilot_trace_sha256=hashlib.sha256(pilot_bytes).hexdigest(),
                  schema_orders={label: {n: s["properties"][n]["enum"] for n in PART_NAMES}
                                 for label, s in schemas.items()},
                  models_before=loaded_models(url), requests=[])
    for prompt_label, text in prompts.items():
        for schema_label, fmt in schemas.items():
            body = dict(model=MODEL, prompt=text, stream=False, think=False, format=fmt, options=options)
            started = time.perf_counter()
            entry = dict(prompt=prompt_label, schema=schema_label, prompt_sha256=sha(body["prompt"]),
                         schema_sha256=sha(json.dumps(fmt, sort_keys=True)))
            try:
                data = post(url, "generate", body)
            except (OSError, ValueError) as exc:
                entry.update(error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - started)
            else:
                text_out = data.get("response") or ""
                entry.update(seconds=time.perf_counter() - started, raw=text_out,
                             done_reason=data.get("done_reason"), prompt_tokens=data.get("prompt_eval_count"),
                             output_tokens=data.get("eval_count"),
                             thinking_chars=len(data.get("thinking") or ""),
                             ollama_s={k: (data.get(k) or 0) / 1e9 for k in
                                       ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")})
                try:
                    proposal = validate_proposal(json.loads(text_out))
                except (ValueError, TypeError) as exc:
                    entry["invalid"] = str(exc)
                else:
                    entry["proposal"] = [proposal[n] for n in PART_NAMES]
                    entry["enum_position"] = positions(proposal, fmt)
                    entry["original_position"] = positions(proposal, schemas["original"])
                if schema_label == "original":
                    entry["reproduces_pilot_reply"] = text_out == pilot_replies[prompt_label]
            record["requests"].append(entry)
            print(json.dumps({k: entry.get(k) for k in ("prompt", "schema", "prompt_sha256", "proposal",
                                                         "enum_position", "seconds", "error", "invalid")}))
    record["models_after"] = loaded_models(url)
    pairs = {}
    for entry in record["requests"]:
        pairs.setdefault(entry["prompt"], set()).add(entry["prompt_sha256"])
    record["prompt_hash_match_within_pairs"] = all(len(v) == 1 for v in pairs.values())
    record["prompt_hash_matches_pilot"] = {p: next(iter(v)) == logged[p] for p, v in pairs.items()}
    record["pilot_trace_unchanged"] = hashlib.sha256(PILOT.read_bytes()).hexdigest() == record["pilot_trace_sha256"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"pairs share prompt hash: {record['prompt_hash_match_within_pairs']}  "
          f"match pilot: {record['prompt_hash_matches_pilot']}  pilot unchanged: {record['pilot_trace_unchanged']}")
    print(f"models loaded before/after: {record['models_before']} / {record['models_after']}")
    print(f"wrote {OUT}")
    complete = all("error" not in e for e in record["requests"])
    return 0 if complete and record["prompt_hash_match_within_pairs"] and record["pilot_trace_unchanged"] else 3


if __name__ == "__main__":
    sys.exit(main())
