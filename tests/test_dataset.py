import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from evaluations.dataset import ROOT, SUITES, load
from servers.codebase_server import rag


class DatasetTests(TestCase):
    def test_all(self):
        cases = [case for suite in SUITES for case in load(suite)]
        self.assertEqual(len({case.id for case in cases}), len(cases))
        self.assertTrue(any(case.abstain for case in load("answers")))
        navbar = next(c for c in load("retrieval") if c.id == "navbar-order")
        self.assertEqual([item.line for item in navbar.evidence], [5, 13])

    def invalid(self, suite, *rows):
        with TemporaryDirectory() as directory:
            path = Path(directory) / f"{suite}.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, suite + r".jsonl:\d+"):
                load(suite, Path(directory))

    def test_stale_and_unsafe_evidence(self):
        row = load("retrieval")[0].model_dump()
        row["evidence"][0]["line"] = 999999
        self.invalid("retrieval", row)
        row["evidence"][0]["path"] = "../outside.py"
        self.invalid("retrieval", row)

    def test_conflicts(self):
        row = load("routing")[0].model_dump()
        self.invalid("routing", row, row)
        self.invalid("routing", dict(row, forbidden_tools=row["tools"]))
        self.invalid("routing", dict(row, server="github"))
        self.invalid("answers", dict(load("answers")[0].model_dump(), abstain=True))

    def test_no_answer_key_indexed(self):
        workspace = Mock(root=ROOT)
        workspace.walk.return_value = (["evaluations/datasets/retrieval.jsonl", "client/chat.py"], False)
        workspace.read.return_value = "example"
        self.assertEqual(list(rag.sources(workspace)[0]), ["client/chat.py"])
