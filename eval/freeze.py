"""Freeze manifest for the official comparison.

python -m eval.freeze write   # records hashes, frozen settings and the live model digest
python -m eval.freeze check   # verifies files, settings and the live digest still match
The manifest is committed in the local freeze commit; eval.compare --official refuses to
start unless `check` passes and the frozen files are unmodified in git.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from filter_design import agent

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "freeze.json"
CASES = ("a", "b", "c", "d")
SEEDS = (1, 2, 3, 4, 5)
METHODS = ("baseline", "agent")
PILOT_DIGEST = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7"


def frozen_files():
    paths = sorted([*ROOT.glob("specs/*.json"), *ROOT.glob("filter_design/*.py"), *ROOT.glob("eval/*.py")])
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def settings():
    specs = {case: json.loads((ROOT / f"specs/case_{case}.json").read_text(encoding="utf-8-sig")) for case in CASES}
    return dict(model=agent.MODEL, options=agent.OPTIONS, think=False,
                request_timeout_s=agent.REQUEST_TIMEOUT_S, stall_limit=agent.STALL_LIMIT,
                server_retry_delay_s=agent.SERVER_RETRY_DELAY_S, cases=list(CASES), seeds=list(SEEDS),
                methods=list(METHODS), specs=specs)


def live_digest(url="http://127.0.0.1:11434"):
    return agent.OllamaClient(url).describe()["digest"]


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "specs", "filter_design", "eval", "freeze.json"],
                               cwd=ROOT, capture_output=True, text=True)
    except OSError as exc:
        return dict(available=False, error=str(exc))
    return dict(available=head.returncode == 0, head=head.stdout.strip() or None,
                dirty=[line for line in dirty.stdout.splitlines() if line.strip()])


def write(digest):
    if digest != PILOT_DIGEST:
        raise SystemExit(f"Live model digest {digest} differs from the pilot's {PILOT_DIGEST}; not freezing.")
    manifest = dict(files=frozen_files(), settings=settings(), model_digest=digest)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def check(digest):
    problems = []
    if not MANIFEST.exists():
        return ["freeze.json is missing"]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = frozen_files()
    for path in sorted(set(files) | set(manifest["files"])):
        if files.get(path) != manifest["files"].get(path):
            problems.append(f"frozen file changed, added or removed: {path}")
    if json.loads(json.dumps(settings())) != manifest["settings"]:
        problems.append("frozen settings changed")
    if digest != manifest["model_digest"]:
        problems.append(f"live model digest {digest} differs from frozen {manifest['model_digest']}")
    return problems


def main(argv):
    command = argv[0] if argv else "check"
    try:
        digest = live_digest()
    except Exception as exc:
        print(f"Cannot read the live model digest: {exc}")
        return 3
    if command == "write":
        manifest = write(digest)
        print(f"wrote {MANIFEST.name}: {len(manifest['files'])} files, digest {digest[:12]}")
        return 0
    problems = check(digest)
    state = git_state()
    if not state.get("available"):
        problems.append("git repository or commit not available")
    elif state["dirty"]:
        problems.append(f"frozen paths differ from the freeze commit: {state['dirty']}")
    print("freeze check: " + ("ok" if not problems else "FAILED") + f"  commit={state.get('head')}")
    for problem in problems:
        print("  " + problem)
    return 0 if not problems else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
