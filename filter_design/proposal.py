"""Public prompt used by the M0 local-model capability check."""
import json
from dataclasses import asdict, dataclass

from .core import GRIDS, NETLIST, PART_NAMES


@dataclass(frozen=True)
class PromptPart:
    source: str
    text: str


def prompt_parts(spec, remaining, history=(), notice=""):
    parts = [
        PromptPart("evaluator", "Choose R1, R2, C1 and C2 for the low-pass filter below. "
                   "Target the half-power cutoff fc_target_hz within fc_tol_frac. "
                   "Attenuation at fs_hz must be at least a_min_db. Peaking must be at most "
                   "peak_max_db. Measure gain relative to 0 dB at DC. Return one JSON "
                   "object using exactly the permitted component tokens."),
        PromptPart("evaluator", json.dumps(asdict(spec))),
        PromptPart("evaluator", NETLIST),
        PromptPart("evaluator", f"Remaining simulator calls: {remaining}"),
    ]
    for name, grid in zip(PART_NAMES, GRIDS):
        parts.append(PromptPart("evaluator", f"{name} choices: {', '.join(grid)}"))
    if history:
        parts.append(PromptPart("evaluator", "Simulated history, oldest first. Each of your "
                                "proposals is followed by its measured result. V is the violation "
                                "score; V = 0 means every requirement is met."))
    for proposal, feedback in history:
        parts.append(PromptPart("agent", json.dumps(proposal)))
        parts.append(PromptPart("evaluator", json.dumps(feedback)))
    if notice:
        parts.append(PromptPart("evaluator", notice))
    return parts


def schema():
    return dict(type="object", required=list(PART_NAMES), additionalProperties=False,
                properties={key: dict(type="string", enum=list(values))
                            for key, values in zip(PART_NAMES, GRIDS)})


def validate_proposal(proposal):
    if not isinstance(proposal, dict) or set(proposal) != set(PART_NAMES):
        raise ValueError("Expected exactly four component fields")
    if any(proposal[key] not in grid for key, grid in zip(PART_NAMES, GRIDS)):
        raise ValueError("Component outside allowed values")
    return proposal
