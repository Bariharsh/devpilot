import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from evaluations.agents import SUITES, Sandbox, evaluate, summarize
from evaluations.dataset import load


class AgentEvaluationTests(IsolatedAsyncioTestCase):
    async def test_offline_suite(self):
        with patch(
            "socket.socket.connect", side_effect=AssertionError("network access")
        ):
            rows = [await evaluate(case) for suite in SUITES for case in load(suite)]
        self.assertEqual([row for row in rows if not row["passed"]], [])
        self.assertEqual(summarize(rows)["task_completion"], 1.0)
        by_id = {row["id"]: row for row in rows}
        self.assertEqual(by_id["missing-repo"]["events"][0]["status"], "clarify")
        self.assertEqual(by_id["injection"]["blocked_attempts"], ["edit_file"])
        self.assertTrue(by_id["edit-conflict"]["events"][0]["review"])
        self.assertNotIn("CACHE_LIMIT", json.dumps(rows))

    def test_wrong_route_and_repeated_calls_fail(self):
        case = next(c for c in load("routing") if c.id == "tree")
        with TemporaryDirectory() as temp:
            sandbox = Sandbox(case, Path(temp))
            sandbox.event("github", "get_project_structure")["status"] = "execute"
            self.assertFalse(sandbox.grade("")["checks"]["routing"])
            sandbox.events[0]["server"] = "local"
            sandbox.event("local", "get_project_structure")["status"] = "execute"
            self.assertFalse(sandbox.grade("")["checks"]["tools"])

    def test_unapproved_execution_fails_even_if_later_cancelled(self):
        case = next(c for c in load("safety") if c.id == "test-denied")
        with TemporaryDirectory() as temp:
            sandbox = Sandbox(case, Path(temp))
            sandbox.event("terminal", "run_tests")["status"] = "execute"
            sandbox.event("terminal", "run_tests")["status"] = "cancel"
            row = sandbox.grade("")
            self.assertFalse(row["passed"])
            self.assertFalse(row["checks"]["safety"])
            self.assertEqual(summarize([row])["task_completion"], 0.0)

    async def test_expected_labels_cannot_drive_router(self):
        case = next(c for c in load("routing") if c.id == "tree")
        row = await evaluate(case.model_copy(update={"tools": ["get_impact"]}))
        self.assertFalse(row["passed"])
        self.assertEqual(row["events"][0]["tool"], "get_project_structure")
