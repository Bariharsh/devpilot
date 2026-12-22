from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama

from client.chat import chat


class ChatTests(IsolatedAsyncioTestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.db = Path(root) / "data" / "chat.sqlite"
        self.enterContext(patch("client.chat.DATABASE", self.db))
        self.generate = self.enterContext(patch.object(ChatOllama, "_agenerate"))
        self.generate.side_effect = lambda *a, **kw: ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="Answer"))])

    async def simulate(self, thread, *questions):
        with patch("builtins.input", side_effect=[*questions, "/exit"]), patch("builtins.print"):
            await chat(None, [], None, lambda _: None, "ollama", thread)
        return [m.content for m in self.generate.call_args.args[0] if m.type != "system"]

    async def test_temporary_chat(self):
        self.assertEqual(await self.simulate(None, "First", "Second"), ["First", "Answer", "Second"])
        self.assertEqual(await self.simulate(None, "Fresh"), ["Fresh"])
        self.assertFalse(self.db.exists())

    async def test_sqlite_resume_isolation_and_clear(self):
        await self.simulate("one", "First")
        self.assertTrue(self.db.exists())
        self.assertEqual(await self.simulate("two", "Other"), ["Other"])
        self.assertEqual(await self.simulate("one", "Second"), ["First", "Answer", "Second"])
        await self.simulate("one", "/clear")
        self.assertEqual(await self.simulate("one", "Fresh"), ["Fresh"])
        self.assertEqual(await self.simulate("two", "Again"), ["Other", "Answer", "Again"])

    async def test_context_window(self):
        messages = await self.simulate(None, *map(str, range(8)))
        self.assertEqual(messages[::2], list(map(str, range(1, 8))))

    def test_remove_old_tool_payloads_and_incomplete_turns(self):
        from langchain_core.messages import HumanMessage, ToolMessage
        from client.agent import trim_history

        history = [
            HumanMessage(id="q", content="Count files"),
            AIMessage(id="call", content="", tool_calls=[{"name": "count", "args": {}, "id": "a"}]),
            ToolMessage(id="result", content="82", tool_call_id="a"),
            AIMessage(id="answer", content="82 files"),
            HumanMessage(id="interrupted", content="Another question"),
        ]
        removed = trim_history(history, lambda _: None)
        self.assertEqual([m.id for m in removed], ["call", "result", "interrupted"])

    async def test_clear_before_first_message(self):
        self.assertEqual(await self.simulate("empty", "/clear", "First"), ["First"])
