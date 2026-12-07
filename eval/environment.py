"""M0 environment and reproducible local schema/seed probe."""
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from urllib.request import Request, urlopen

from filter_design.core import Spec, score
from filter_design.proposal import prompt_parts, schema, validate_proposal
from filter_design.simulator import sweep

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen3:4b"


def ollama(route, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = Request("http://127.0.0.1:11434/api/" + route, data=data,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def main():
    spec = Spec.load(ROOT / "specs/case_a.json")
    started = time.perf_counter()
    freq, gain, spice_version = sweep(("11k", "11k", "22n", "10n"), spec.start, spec.stop)
    observed = score(spec, freq, gain)
    elapsed = time.perf_counter() - started
    model = next(m for m in ollama("tags")["models"] if m["name"] == MODEL)
    opts = dict(seed=1, num_ctx=8192, temperature=0.7, top_p=0.8, top_k=20)
    prompt = "\n".join(part.text for part in prompt_parts(spec, spec.sim_budget))
    requests = []
    for _ in range(2):
        started = time.perf_counter()
        answer = ollama("generate", dict(model=MODEL, prompt=prompt, stream=False,
                                         think=False, format=schema(), options=opts))
        proposal = validate_proposal(json.loads(answer["response"]))
        requests.append(dict(proposal=proposal, done=answer["done"],
                             thinking_chars=len(answer.get("thinking", "")),
                             prompt_tokens=answer["prompt_eval_count"],
                             seconds=time.perf_counter() - started))
    report = dict(python=platform.python_version(), platform=platform.platform(),
                  pyspice=version("PySpice"), numpy=version("numpy"), ngspice=spice_version,
                  gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                              text=True).strip(), ollama=ollama("version")["version"],
                  model=MODEL, digest=model["digest"], installed_parameters=ollama("show", {"model": MODEL}).get("parameters"),
                  options=opts, think=False, case_a_seconds=elapsed, case_a_handcheck=observed,
                  schema_probes=requests, same_seed_match=requests[0]["proposal"] == requests[1]["proposal"])
    output = ROOT / "evidence/env.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"))
    return 0 if (elapsed < 5 and observed["passed"] and report["same_seed_match"]
                 and all(r["done"] and not r["thinking_chars"] for r in requests)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
