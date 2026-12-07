"""Two-request Case A diagnostic: does the order of the printed choice lists drive the proposal?

Rebuilds the pilot's initial prompt and first feedback prompt, changes only the four printed
"R1/R2/C1/C2 choices:" lines to the fixed shuffled order already recorded by the enum-order
diagnostic, and sends each once with the original JSON schema, model, seed 1 and settings.
The controls are the enum-order diagnostic's original-schema replies to the unmodified
prompts (which reproduced the pilot). Reads earlier evidence without changing it; writes
only evidence/diagnostics/visible_order_case_a_seed1.json. Diagnostic only: no tuning.
Usage: python -m eval.visible_order_diagnostic [--url http://127.0.0.1:11434]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from filter_design.agent import MODEL, OPTIONS, feedback, prompt_text
from filter_design.core import GRIDS, PART_NAMES, Spec
from filter_design.proposal import PromptPart, prompt_parts, schema, validate_proposal

from .enum_order_diagnostic import PILOT, loaded_models, post, sha

ROOT = Path(__file__).resolve().parents[1]
ENUM = ROOT / "evidence" / "diagnostics" / "enum_order_case_a_seed1.json"
OUT = ROOT / "evidence" / "diagnostics" / "visible_order_case_a_seed1.json"


def pilot_parts(events):
    spec = Spec(**events[0]["spec"])
    llm = {e["attempt"]: e for e in events if e["event"] == "llm"}
    first_score = next(e for e in events if e["event"] == "score" and e["call"] == 1)
    proposal = json.loads(llm[1]["reply"]["text"])
    return spec, dict(initial=prompt_parts(spec, spec.sim_budget),
                      first_feedback=prompt_parts(spec, spec.sim_budget - 1,
                                                  [(proposal, feedback(first_score))]))


def reorder(parts, orders):
    """Replace only the four printed choice lists; every other part must stay identical."""
    out, replaced = [], 0
    for part in parts:
        name = next((n for n in PART_NAMES if part.text.startswith(f"{n} choices: ")), None)
        if part.source == "evaluator" and name:
            out.append(PromptPart("evaluator", f"{name} choices: {', '.join(orders[name])}"))
            replaced += 1
        else:
            out.append(part)
    assert replaced == 4
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    args = parser.parse_args(argv)
    url = args.url.rstrip("/")
    pilot_bytes, enum_bytes = PILOT.read_bytes(), ENUM.read_bytes()
    events = [json.loads(line) for line in pilot_bytes.decode("utf-8").splitlines()]
    enum = json.loads(enum_bytes)
    orders = enum["schema_orders"]["shuffled"]
    for name, grid in zip(PART_NAMES, GRIDS):
        assert sorted(orders[name]) == sorted(grid) and orders[name][0] != grid[0]
    controls = {e["prompt"]: e for e in enum["requests"] if e["schema"] == "original"}
    spec, parts = pilot_parts(events)
    options = dict(seed=events[0]["seed"], **OPTIONS)
    record = dict(model=MODEL, pilot_model=events[0]["model"], options=options, think=False,
                  schema="original (unchanged)", visible_orders=orders,
                  source_hashes=dict(pilot=hashlib.sha256(pilot_bytes).hexdigest(),
                                     enum_diagnostic=hashlib.sha256(enum_bytes).hexdigest()),
                  models_before=loaded_models(url), requests=[])
    for label, original in parts.items():
        control = controls[label]
        if sha(prompt_text(original)) != control["prompt_sha256"]:
            print(f"Rebuilt {label} prompt does not match the control; nothing sent.")
            return 2
        changed = reorder(original, orders)
        differing = [i for i, (a, b) in enumerate(zip(original, changed)) if a != b]
        assert len(original) == len(changed) and len(differing) == 4
        body = dict(model=MODEL, prompt=prompt_text(changed), stream=False, think=False,
                    format=schema(), options=options)
        entry = dict(prompt=label, control_prompt_sha256=control["prompt_sha256"],
                     prompt_sha256=sha(body["prompt"]), changed_part_indices=differing,
                     control=dict(proposal=control.get("proposal"), seconds=control.get("seconds"),
                                  raw=control.get("raw")))
        started = time.perf_counter()
        try:
            data = post(url, "generate", body)
        except (OSError, ValueError) as exc:
            entry.update(error=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter() - started)
        else:
            raw = data.get("response") or ""
            entry.update(seconds=time.perf_counter() - started, raw=raw,
                         done_reason=data.get("done_reason"), prompt_tokens=data.get("prompt_eval_count"),
                         output_tokens=data.get("eval_count"), thinking_chars=len(data.get("thinking") or ""),
                         ollama_s={k: (data.get(k) or 0) / 1e9 for k in
                                   ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")})
            try:
                proposal = validate_proposal(json.loads(raw))
            except (ValueError, TypeError) as exc:
                entry["invalid"] = str(exc)
            else:
                entry["proposal"] = [proposal[n] for n in PART_NAMES]
                entry["visible_position"] = {n: orders[n].index(proposal[n]) for n in PART_NAMES}
                entry["original_position"] = {n: g.index(proposal[n]) for n, g in zip(PART_NAMES, GRIDS)}
                entry["same_as_control"] = entry["proposal"] == control.get("proposal")
        record["requests"].append(entry)
        print(json.dumps({k: entry.get(k) for k in ("prompt", "prompt_sha256", "proposal", "visible_position",
                                                     "same_as_control", "seconds", "error", "invalid")}))
    record["models_after"] = loaded_models(url)
    record["sources_unchanged"] = (hashlib.sha256(PILOT.read_bytes()).hexdigest() == record["source_hashes"]["pilot"]
                                   and hashlib.sha256(ENUM.read_bytes()).hexdigest() == record["source_hashes"]["enum_diagnostic"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"sources unchanged: {record['sources_unchanged']}  models after: {record['models_after']}")
    print(f"wrote {OUT}")
    complete = all("error" not in e for e in record["requests"])
    return 0 if complete and record["sources_unchanged"] else 3


if __name__ == "__main__":
    sys.exit(main())
