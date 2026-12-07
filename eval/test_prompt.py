"""Audit evaluator-authored text, preserving the agent's own proposals."""
import json
import re
import unittest

from filter_design.core import PART_NAMES, Spec
from filter_design.proposal import prompt_parts, validate_proposal
from .test_physics import ABOVE, BELOW, HAND, SPEC_DIR


def check_public_text(parts):
    text = "\n".join(part.text for part in parts if part.source == "evaluator")
    if re.search(r"\b(case[ _-]?[abcd]|(?:grid_|provably_)?infeasible|feasible|oracle|fixture)\b",
                 text, flags=re.I):
        raise ValueError("Private evaluation label or source")
    for fixture in (*HAND.values(), ABOVE, BELOW):
        # Recognize positional tuples and named JSON, including whitespace and quoting.
        separator = r"""[\s,'"()\[\]{}:=]+"""
        pattern = separator.join(r"(?:" + key + separator + r")?" + re.escape(value)
                                 for key, value in zip(PART_NAMES, fixture))
        if re.search(pattern, text, flags=re.I):
            raise ValueError("Private evaluation tuple")


class PromptAcceptance(unittest.TestCase):
    def test_public_fields_only(self):
        for path in sorted(SPEC_DIR.glob("*.json")):
            spec = Spec.load(path)
            for notice in ("", "Expected exactly four component fields", "Timeout", "duplicate of call #2"):
                feedback = dict(fc_hz=1000, A=10, P=0, V=5, status="OK", passed=False)
                check_public_text(prompt_parts(spec, 29, [(dict(zip(PART_NAMES, HAND["a"])), feedback)], notice))

    def test_detects_leak_and_preserves_self_proposal(self):
        spec = Spec.load(SPEC_DIR / "case_a.json")
        proposal = dict(zip(PART_NAMES, HAND["a"]))
        history = [(proposal, {"status":"OK", "V":0})]
        parts = prompt_parts(spec, 29, history)
        check_public_text(parts)
        self.assertEqual([json.loads(p.text) for p in parts if p.source == "agent"], [proposal])
        for leak in (json.dumps(proposal), "(11k, 11k, 22n, 10n)", "case_b", "PROVABLY_INFEASIBLE"):
            with self.subTest(leak=leak), self.assertRaises(ValueError):
                check_public_text(prompt_parts(spec, 29, history, notice=leak))

    def test_component_validation(self):
        good = dict(zip(PART_NAMES, HAND["a"]))
        self.assertEqual(validate_proposal(good), good)
        for proposal in (dict(good, R1="999k"), dict(good, label="feasible"), {"R1":"11k"}, []):
            with self.assertRaises(ValueError):
                validate_proposal(proposal)
