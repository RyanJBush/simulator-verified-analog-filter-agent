"""Agent accounting, feedback and replay checks with a scripted model and simulator."""
import itertools
import json
import unittest
from dataclasses import replace

from filter_design.agent import (OPTIONS, SERVER_RETRY_DELAY_S, ReplayLLM, format_agent_report,
                                 replay, run)
from filter_design.baseline import exit_code
from filter_design.core import GRIDS, PART_NAMES

from .test_baseline import SPEC, ScriptedSimulator
from .test_physics import HAND
from .test_prompt import check_public_text

DESIGNS = itertools.product(*GRIDS)


class ScriptedModel:
    """Replies from a script; every prompt it receives must pass the leak check."""

    def __init__(self, script):
        self.script, self.prompts = list(script), []

    def __call__(self, parts, seed):
        check_public_text(parts)
        self.prompts.append(parts)
        item = self.script.pop(0) if self.script else next(DESIGNS)
        if item in ("timeout", "server_error"):
            return dict(kind=item, error=item, seconds=0.5)
        if item == "empty":
            return dict(kind="empty", text="", seconds=0.5)
        text = item if isinstance(item, str) else json.dumps(dict(zip(PART_NAMES, item)))
        return dict(kind="ok", text=text, seconds=0.5, prompt_tokens=1000)


def agent(script, simulator=None, spec=SPEC):
    model, sleeps = ScriptedModel(script), []
    simulator = simulator or ScriptedSimulator()
    result, events = run(spec, 1, model, simulator, sleep=sleeps.append)
    return result, events, model, sleeps


def texts(parts, source):
    return [p.text for p in parts if p.source == source]


class AgentAccounting(unittest.TestCase):
    def test_first_proposal_passes(self):
        result, _, model, _ = agent([HAND["a"]], ScriptedSimulator(pass_at=1))
        self.assertEqual((result["status"], result["first_pass_call"], result["attempts"],
                          result["sim_calls"], result["verify_match"]), ("PASS", 1, 1, 1, True))
        self.assertEqual(tuple(result["first_proposal"]["parts"]), HAND["a"])
        self.assertEqual(len(model.prompts), 1)
        self.assertEqual(exit_code(result["status"]), 0)

    def test_invalid_duplicate_timeout_empty_stall(self):
        script = [HAND["a"], '{"R1": "999k"}', HAND["a"], "timeout", "empty"]
        result, events, model, _ = agent(script)
        keys = ("status", "attempts", "sim_calls", "invalid_parse", "invalid_llm", "cache_hits", "timeouts")
        self.assertEqual(tuple(result[k] for k in keys), ("STALLED", 5, 1, 1, 2, 1, 1))
        notices = [texts(p, "evaluator")[-1] for p in model.prompts[1:]]
        self.assertIn("V = 0 means", texts(model.prompts[1], "evaluator")[-2])
        self.assertTrue(notices[1].startswith("The previous reply was rejected"))
        self.assertTrue(notices[2].startswith("Duplicate of call #1"))
        self.assertTrue(notices[3].startswith("The previous request timed out"))
        # The agent's own tuple stays in its history, as it wrote it.
        self.assertEqual(texts(model.prompts[-1], "agent"), [json.dumps(dict(zip(PART_NAMES, HAND["a"])))])
        self.assertEqual([e["event"] for e in events].count("score"), 1)

    def test_scored_call_resets_the_stall_streak(self):
        script = ["timeout", "timeout", "timeout", HAND["a"], "empty", "empty", "empty", HAND["b"]]
        result, *_ = agent(script, spec=replace(SPEC, sim_budget=2))
        self.assertEqual((result["status"], result["attempts"], result["invalid_llm"]),
                         ("BUDGET_EXHAUSTED", 8, 6))

    def test_server_error_retry_is_not_an_attempt(self):
        result, _, _, sleeps = agent(["server_error", HAND["a"]], ScriptedSimulator(pass_at=1))
        self.assertEqual((result["status"], result["attempts"], result["server_retries"]), ("PASS", 1, 1))
        self.assertEqual(sleeps, [SERVER_RETRY_DELAY_S])
        result, *_ = agent(["server_error", "server_error"])
        self.assertEqual((result["status"], result["attempts"], result["selected"], result["verify_calls"]),
                         ("INFRA_ERROR", 0, None, 0))
        self.assertEqual(exit_code(result["status"]), 3)
        self.assertIn("none (no candidate evaluated)", format_agent_report(SPEC, 1, result))

    def test_simulator_error_counters_match_baseline_rules(self):
        result, *_ = agent([HAND["a"]], ScriptedSimulator([1], pass_at=1))
        keys = ("attempts", "sim_calls", "sim_errors", "infra_retries", "ngspice_invocations")
        self.assertEqual(tuple(result[k] for k in keys), (1, 1, 1, 1, 2))
        result, *_ = agent([], ScriptedSimulator([30, 31]))
        self.assertEqual((result["status"], result["sim_calls"]), ("INFRA_ERROR", 29))

    def test_budget_and_attempt_cap(self):
        result, *_ = agent([])
        self.assertEqual((result["status"], result["sim_calls"], result["attempts"]), ("BUDGET_EXHAUSTED", 30, 30))
        result, *_ = agent(["x", "x", "x"], spec=replace(SPEC, attempt_cap=3))
        self.assertEqual((result["status"], result["invalid_parse"]), ("ATTEMPT_CAP", 3))

    def test_invariants_and_context_flag(self):
        result, events, *_ = agent([HAND["a"], "x", HAND["a"], HAND["b"]])
        self.assertEqual(result["attempts"], result["sim_calls"] + result["cache_hits"]
                         + result["invalid_parse"] + result["invalid_llm"])
        self.assertEqual(result["ngspice_invocations"], result["sim_calls"] + result["sim_errors"])
        self.assertFalse(any(e.get("context_risk") for e in events))
        self.assertEqual(events[0]["options"], OPTIONS)

    def test_replay_reproduces_accounting(self):
        script = ["server_error", HAND["a"], "x", HAND["a"], "timeout", HAND["b"]]
        result, events, *_ = agent(script)
        outcome = replay(events, ScriptedSimulator())
        self.assertTrue(outcome["match"], outcome["differences"])
        tampered = json.loads(json.dumps(events))
        next(e for e in tampered if e["event"] == "llm")["reply"]["text"] = json.dumps(
            dict(zip(PART_NAMES, HAND["d"])))
        self.assertFalse(replay(tampered, ScriptedSimulator())["match"])
        self.assertEqual(ReplayLLM(events).replies[0][1]["kind"], "server_error")


if __name__ == "__main__":
    unittest.main()
