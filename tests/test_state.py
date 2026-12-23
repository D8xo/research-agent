"""Local tests for the research state. No model, tools or storage required."""

import json
import unittest
from uuid import UUID

from research_agent import ResearchState, create_initial_state
from research_agent.state import ToolAction


class ResearchStateTests(unittest.TestCase):
    def test_new_run_has_no_progress(self):
        question = "What is the pump's power rating?"
        state = create_initial_state(question)

        self.assertEqual(set(state), ResearchState.__required_keys__)
        self.assertEqual(state["question"], question)
        self.assertEqual(state["status"], "running")
        self.assertEqual(state["step_count"], 0)
        self.assertIsNone(state["next_action"])
        self.assertIsNone(state["final_answer"])
        self.assertEqual(state["plan"], [])
        self.assertEqual(state["completed_tasks"], [])
        self.assertEqual(state["evidence"], [])
        self.assertEqual(state["evidence_steps"], {})
        self.assertEqual(state["citations"], [])
        self.assertEqual(state["calculations"], [])
        self.assertEqual(state["tool_history"], [])
        self.assertEqual(state["trace"], [])
        self.assertEqual(state["errors"], [])

    def test_repeated_question_starts_distinct_runs(self):
        first = create_initial_state("Same question")
        second = create_initial_state("Same question")

        self.assertNotEqual(UUID(first["run_id"]), UUID(second["run_id"]))

    def test_runs_do_not_share_mutable_collections(self):
        first = create_initial_state("First question")
        second = create_initial_state("Second question")

        self.assertIsNot(first["plan"], second["plan"])
        self.assertIsNot(first["completed_tasks"], second["completed_tasks"])
        self.assertIsNot(first["evidence"], second["evidence"])
        self.assertIsNot(first["evidence_steps"], second["evidence_steps"])
        self.assertIsNot(first["citations"], second["citations"])
        self.assertIsNot(first["calculations"], second["calculations"])
        self.assertIsNot(first["tool_history"], second["tool_history"])
        self.assertIsNot(first["trace"], second["trace"])
        self.assertIsNot(first["errors"], second["errors"])

        first["plan"].append("Check the specification")
        first["evidence"].append(
            {
                "evidence_id": "E1",
                "title": "Pump specification",
                "source": "DOC-001",
                "section": "Power",
                "text": "The pump draws 500 W.",
                "published_at": None,
                "retrieved_at": "2026-01-01T00:00:00Z",
            }
        )
        first["errors"].append({"step": 2, "message": "Timeout", "retryable": True})

        self.assertEqual(second["plan"], [])
        self.assertEqual(second["evidence"], [])
        self.assertEqual(second["errors"], [])

    def test_new_state_survives_json_round_trip(self):
        state = create_initial_state("What is the temperature in °C?")
        self.assertEqual(json.loads(json.dumps(state, allow_nan=False)), state)

    def test_state_with_progress_survives_json_round_trip(self):
        state = create_initial_state("Convert 500 W to kW")
        action: ToolAction = {
            "kind": "tool",
            "tool": "calculate",
            "arguments": {"input": {"value": 500, "unit": "W"}, "target": "kW"},
        }
        state["step_count"] = 1
        state["tool_history"].append(
            {"step": 1, "action": action, "outcome": "succeeded"}
        )
        state["calculations"].append(
            {
                "inputs": [{"value": 500, "unit": "W"}],
                "formula": "500 / 1000",
                "result": {"value": 0.5, "unit": "kW"},
            }
        )
        state["next_action"] = {"kind": "finish"}

        self.assertEqual(json.loads(json.dumps(state, allow_nan=False)), state)
