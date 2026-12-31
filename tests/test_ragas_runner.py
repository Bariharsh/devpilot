from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from evaluations.run import FIELDS, Capture, score, summary


class RunnerTests(IsolatedAsyncioTestCase):
    async def test_metric_inputs_and_partial_failures(self):
        sample = {
            "user_input": "question",
            "response": "generated",
            "retrieved_contexts": ["actual"],
            "reference": "expected",
        }
        metrics = {
            key: Mock(ascore=AsyncMock(return_value=SimpleNamespace(value=0.75)))
            for key in FIELDS
        }
        metrics["faithfulness"].ascore.side_effect = TimeoutError("secret")
        metrics["answer_correctness"].ascore.return_value.value = float("nan")
        scores, errors = await score(sample, metrics, 2)
        self.assertEqual(len(scores), 4)
        self.assertEqual(
            errors, {"faithfulness": "TimeoutError", "answer_correctness": "ValueError"}
        )
        metrics["faithfulness"].ascore.assert_awaited_once_with(
            user_input="question", response="generated", retrieved_contexts=["actual"]
        )
        metrics["context_recall"].ascore.assert_awaited_once_with(
            user_input="question", reference="expected", retrieved_contexts=["actual"]
        )
        result = summary([{"scores": scores}, {"scores": {"semantic_similarity": 0}}])
        self.assertEqual(result["semantic_similarity"], {"count": 2, "mean": 0.375})
        self.assertEqual(result["context_precision"]["count"], 1)
        self.assertNotIn("faithfulness", result)

    async def test_repaired_context_replaces_first_attempt(self):
        def response(match):
            return SimpleNamespace(
                is_error=False, structured_content={"matches": [match]}
            )

        client = Mock(
            call_tool=AsyncMock(
                side_effect=[
                    response({"text": "old"}),
                    response(
                        {"text": "new", "definitions": [{"text": "const value = 2"}]}
                    ),
                ]
            )
        )
        recorder = Capture(client)
        await recorder.call_tool("semantic_search", {})
        await recorder.call_tool("semantic_search", {"recovery": True})
        self.assertEqual(recorder.contexts, ["new\nconst value = 2"])

    async def test_real_metric_classes_with_controlled_inference(self):
        import os
        from importlib.util import find_spec
        from unittest.mock import patch

        if not find_spec("ragas"):
            self.skipTest("requires evaluation extra")
        os.environ["RAGAS_DO_NOT_TRACK"] = "true"
        from openai import AsyncOpenAI, OpenAI
        from ragas.embeddings.openai_provider import OpenAIEmbeddings

        from evaluations.run import metrics

        async with AsyncOpenAI(api_key="test", base_url="http://127.0.0.1:1") as local:
            with OpenAI(api_key="test", base_url="http://127.0.0.1:1") as sync:
                instances = metrics(local, local, "llama3.2", sync)
                statement = {"statement": "Uses SQLite", "reason": "In evidence"}
                outputs = {
                    "StatementGeneratorOutput": {"statements": ["Uses SQLite"]},
                    "NLIStatementOutput": {"statements": [{**statement, "verdict": 1}]},
                    "ContextRecallOutput": {
                        "classifications": [{**statement, "attributed": 1}]
                    },
                    "ContextPrecisionOutput": {"reason": "yes", "verdict": 1},
                    "AnswerRelevanceOutput": {
                        "question": "Which DB?",
                        "noncommittal": 0,
                    },
                    "ClassificationWithReason": {"TP": [statement], "FP": [], "FN": []},
                }

                async def fake(prompt, schema):
                    return schema(**outputs[schema.__name__])

                with (
                    patch.object(
                        instances["faithfulness"].llm, "agenerate", side_effect=fake
                    ),
                    patch.object(
                        OpenAIEmbeddings, "embed_text", return_value=[1.0, 0.0]
                    ),
                    patch.object(
                        OpenAIEmbeddings, "aembed_text", return_value=[1.0, 0.0]
                    ),
                    patch.object(
                        OpenAIEmbeddings, "aembed_texts", return_value=[[1.0, 0.0]] * 3
                    ),
                ):
                    scores, errors = await score(
                        {
                            "user_input": "Which DB?",
                            "reference": "SQLite",
                            "response": "Uses SQLite",
                            "retrieved_contexts": ["DB = SQLite"],
                        },
                        instances,
                        5,
                    )
                self.assertFalse(errors, errors)
                self.assertEqual(set(scores), set(FIELDS))
                self.assertTrue(all(v > 0.99 for v in scores.values()))
