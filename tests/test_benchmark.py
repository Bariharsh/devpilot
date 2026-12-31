import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from evaluations.benchmark import dashboard, model_trial, quality, summarize
from evaluations.dataset import load
from servers.codebase_server import rag


class BenchmarkTests(IsolatedAsyncioTestCase):
    async def test_real_generation_path_and_repair_usage(self):
        model = AsyncMock()
        valid = {"claims": [{"answer": "Uses sqlite", "source": 1, "quote": "sqlite"}]}
        model.ainvoke.side_effect = [
            SimpleNamespace(
                text=text, usage_metadata={"input_tokens": 12, "output_tokens": 7}
            )
            for text in ("bad", json.dumps(valid))
        ]
        row = await model_trial(load("answers")[0], model)
        self.assertTrue(row["correct"])
        self.assertEqual(
            (row["calls"], row["input_tokens"], row["output_tokens"]), (2, 24, 14)
        )

    async def test_bad_json_is_not_abstention(self):
        model = AsyncMock()
        case = next(c for c in load("answers") if c.abstain)
        for raw, expected in [('{"claims":[]}', True), ("not json", False)]:
            model.ainvoke.return_value = SimpleNamespace(text=raw, usage_metadata=None)
            row = await model_trial(case, model)
            self.assertEqual(row["correct"], expected)
            self.assertIsNone(row["output_tokens"])

    def test_line_level_ranking(self):
        evidence = load("retrieval")[-1].evidence
        match = {"path": evidence[0].path, "text": "unrelated", "line": 5}
        self.assertEqual(quality([match], evidence)["hit_at_5"], 0)
        second = {**match, "definitions": [{"line": 5, "text": evidence[0].quote}]}
        scores = quality([match, second], evidence)
        self.assertEqual((scores["mrr_at_5"], scores["evidence_recall"]), (0.5, 0.5))

    def test_incomplete_measurement_and_html(self):
        name = "ollama:<model>"
        rows = [
            {
                "configuration": name,
                "ms": 25,
                "correct": True,
                "calls": 1,
                "input_tokens": 12,
                "output_tokens": None,
            },
            {"configuration": name, "error": "TimeoutError"},
        ]
        metrics = summarize(rows)
        self.assertEqual(metrics[name]["accuracy"], 0.5)
        self.assertIsNone(metrics[name]["input_tokens"])
        self.assertEqual(metrics[name]["errors"], 1)
        self.assertNotIn(
            "<model>", dashboard({"summary": metrics, "suite": "models", "cases": rows})
        )

    def test_exact_path(self):
        db = Mock()
        db.execute.return_value.fetchall.side_effect = [[], []]
        rag.candidates(db, "workspace", "[1]", "query", 1, exact=True)
        self.assertIn("+ 0 LIMIT", db.execute.call_args_list[1].args[0])
