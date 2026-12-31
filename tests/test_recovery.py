import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

from client import citations
from client.agent import grounded_answer
from servers.codebase_server.context import enrich_parent, normalize, prioritize


class RecoveryTests(IsolatedAsyncioTestCase):
    def test_navbar(self):
        question = normalize("how the avbar items are arraged")
        self.assertEqual(question, "how the navbar items are arranged")
        self.assertEqual(normalize("src/avbar.ts avbar_state"), "src/avbar.ts avbar_state")
        lines = [""] * 4 + ["const navItems = ['Projects', 'Skills', 'About', 'Contact'];"]
        lines += [""] * 7 + ["{navItems.map((item) => item)}"]
        match = enrich_parent(dict(path="Navbar.astro", line=13, end_line=13, text=lines[-1]), lines)
        self.assertIs(prioritize([{"path": "Footer.astro"}, match], question)[0], match)
        self.assertIn("Projects → Skills → About → Contact [Navbar.astro:5-5]",
                      citations.mapped_items(question, [match]))
        raw = json.dumps({"claims": [{"source": 1, "quote": lines[4], "answer": "Includes Skills"}]})
        self.assertEqual(citations.verify(raw, [match]), ["Includes Skills [Navbar.astro:5-5]"])
        self.assertIsNone(citations.mapped_items(question, [dict(match, text="unrelated")]))

    async def test_one_repair_or_abstain(self):
        for valid in (True, False):
            match = dict(path="app.py", line=1, text="color = 'red'")
            result = SimpleNamespace(is_error=False, structured_content={"matches": [match]})
            client = Mock(call_tool=AsyncMock(return_value=result))
            bad = SimpleNamespace(text="invalid", usage_metadata={})
            good = SimpleNamespace(text=json.dumps({"claims": [
                {"source": 1, "quote": "red", "answer": "Color is red"},
                {"source": 1, "quote": "blue", "answer": "Color is blue"}]}), usage_metadata={})
            llm = AsyncMock()
            llm.ainvoke.side_effect = [bad, good if valid else bad]
            log = Mock()
            answer, failed = await grounded_answer(client, llm, "color?", log, semantic=True)
            self.assertEqual(failed, not valid)
            self.assertEqual(client.call_tool.await_count, 2)
            self.assertTrue(client.call_tool.await_args.args[1]["recovery"])
            self.assertEqual(llm.ainvoke.await_count, 2)
            self.assertNotIn("blue", answer)
            self.assertIn("invalid_json", str(log.call_args_list))
            if valid:
                self.assertIn("app.py:1-1", answer)
