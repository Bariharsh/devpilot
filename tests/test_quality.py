import json
from unittest import TestCase

from client.citations import verify
from scripts.evaluate_answers import grade
from servers.codebase_server.context import expand, rewrite


class QualityTests(TestCase):
    def test_preserve_identifier(self):
        self.assertEqual(rewrite("PR auth get_user"), "PR auth get_user authentication login pull request")
        self.assertEqual(rewrite("display"), "display")

    def test_neighbor_imports(self):
        lines = ["import os", "import sys"] + [""]*6 + ["def f():", "    return os.getcwd()", "# end"]
        match = expand({"path": "m.py", "line": 10, "end_line": 10}, lines)
        self.assertEqual(match["imports"], [{"line": 1, "text": "import os"}])
        self.assertEqual(match["text"], "\n".join(lines[match["line"]-1:match["end_line"]]))
        self.assertIn("def f()", match["text"])
        raw = json.dumps({"claims": [{"source": 1, "quote": "os.getcwd()", "answer": "Calls getcwd"}]})
        self.assertEqual(verify(raw, [match]), ["Calls getcwd [m.py:10-10]"])

    def test_reject_fabrications(self):
        matches = [{"path": "settings.py", "text": "LIMIT = 128", "line": 2}]
        for source, quote, answer in [(2, "LIMIT = 128", "Limit 128"),
                                      (1, "LIMIT = 64", "Limit 64"),
                                      (1, "LIMIT = 128", "Limit 64"),
                                      (1, "LIMIT = 128", "Authentication enabled"),
                                      (1, "LIMIT = 128", "Limit 128 [fake.py:2]")]:
            raw = json.dumps({"claims": [dict(source=source, quote=quote, answer=answer)]})
            self.assertEqual(verify(raw, matches), [])
        for raw in ["oops", "{}", "null", '{"claims":[null]}']:
            self.assertEqual(verify(raw, matches), [])

    def test_grade_requires_value_and_line(self):
        self.assertTrue(grade("128 [settings.py:2-2]", False, "128", 2))
        self.assertFalse(grade("2 [settings.py:2-2]", False, "128", 2))
        self.assertFalse(grade("128 [settings.py:1-1]", False, "128", 2))
        self.assertFalse(grade("Database error", True, None, None))

    def test_setting_question(self):
        from client.citations import literal_answer
        matches = [dict(path="config.py", line=4, text='LOG_LEVEL = "warning"\nDB_ENGINE = "sqlite"')]
        question = "Which database engine is configured?"
        self.assertEqual(literal_answer(question, matches), 'DB_ENGINE = "sqlite" [config.py:5-5]')
        raw = json.dumps({"claims": [dict(source=1, answer="warning", quote="warning")]})
        self.assertFalse(verify(raw, matches, question))
        self.assertIsNone(literal_answer(question, matches + [dict(matches[0], path="other.py")]))

    def test_definition_outside_chunk(self):
        from servers.codebase_server.context import definitions
        lines = ["MAX_CHUNKS = 4000", "run_task()", "def run_task():", "    pass"]
        hits = definitions("What is MAX_CHUNKS in run_task?", {"a.py": lines})
        self.assertEqual([m["line"] for m in hits], [1, 3])
