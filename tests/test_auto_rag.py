import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama

from client.agent import ask
from client.auto_rag import automatic, relevant
from client.connection import connect
from client.runtime import Runtime


def result(data):
    return SimpleNamespace(is_error=False, structured_content=data)


READY = result({"chunks": 1, "updated": 1, "removed": 0})
HIT = result({"matches": [{"path": "app.py", "line": 1, "end_line": 1, "text": "limit = 72"}]})


class AutoRagTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = AsyncMock()
        self.runtime = Runtime(self.session, lambda _: None)
        self.runtime.workspace = Path("/tmp/demo")
        self.enterContext(patch("client.auto_rag.URI_FILE", Path(__file__)))

    def test_routes(self):
        self.assertTrue(relevant("How does login work?"))
        for text in ("hello", "/read app.py", "Please update app.py", "Can you fix this?"):
            self.assertFalse(relevant(text))

    async def test_quiet_unchanged_refresh(self):
        logs = []
        self.runtime.log = logs.append
        same = result({"chunks": 1, "updated": 0, "removed": 0})
        self.session.call_tool.side_effect = [same, same, READY]
        async with automatic(self.runtime, False, True):
            for _ in range(3):
                await self.runtime.auto_rag.start()
        self.assertEqual(len(logs), 2)
        self.assertIn("1 updated", logs[-1])

    async def test_offline(self):
        with patch("client.auto_rag.URI_FILE", Path("/nonexistent/uri")):
            async with automatic(self.runtime, False, True):
                self.assertEqual(await self.runtime.auto_rag.retrieve("login"), [])
        self.session.call_tool.assert_not_called()
        async with automatic(self.runtime, True, False):
            self.assertIsNone(self.runtime.auto_rag)

    async def test_one_shot_uses_retrieved_evidence(self):
        self.session.call_tool.side_effect = [READY, HIT]
        reply = ChatResult(generations=[ChatGeneration(message=AIMessage(content="It is 72."))])
        with patch.object(ChatOllama, "_agenerate", return_value=reply) as model:
            async with automatic(self.runtime, False, True):
                answer, failed = await ask(self.runtime, [], "What limit?", "test",
                                           self.runtime.log, provider="ollama")
        self.assertFalse(failed)
        self.assertIn("limit = 72", model.await_args.args[0][-1].content)
        self.assertIn("app.py:1-1", answer)
        self.assertEqual([c.args[0] for c in self.session.call_tool.await_args_list],
                         ["index_workspace", "semantic_search"])

    async def test_slow_build_and_queued_edit(self):
        started, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def call(name, args, **kwargs):
            calls.append(name)
            if name == "edit_file":
                return result({"status": "updated"})
            started.set()
            await release.wait()
            return READY

        self.session.call_tool.side_effect = call
        async with automatic(self.runtime, True, True):
            await asyncio.wait_for(started.wait(), 2)
            manager = self.runtime.auto_rag
            self.assertEqual(await manager.retrieve("login"), [])
            await self.runtime.call_tool("edit_file", {})
            release.set()
            await asyncio.wait_for(manager.job, 2)
        self.assertEqual(calls, ["index_workspace", "edit_file", "index_workspace"])
        self.assertIsNone(self.runtime.auto_rag)

    @skipUnless(os.getenv("DEVPILOT_TEST_RAG") == "1", "requires PostgreSQL")
    async def test_live_auto_refresh(self):
        from servers.codebase_server import rag
        root = Path(self.enterContext(TemporaryDirectory()))
        file = root / "app.py"
        file.write_text("LIMIT = 72")
        try:
            async with connect(workspace=root) as (session, _):
                runtime = Runtime(session, lambda _: None)
                runtime.workspace = root
                async with automatic(runtime, True, True):
                    manager = runtime.auto_rag
                    await asyncio.sleep(0)
                    self.assertEqual((await manager.job).structured_content["updated"], 1)
                    self.assertIn("72", (await manager.retrieve("LIMIT"))[0]["text"])
                    file.write_text("LIMIT = 91")
                    await manager.start()
                    self.assertIn("91", (await manager.retrieve("LIMIT"))[0]["text"])
                    file.unlink()
                    self.assertEqual((await manager.start()).structured_content["removed"], 1)
        finally:
            with rag.database() as db:
                for table in ("code_chunks", "code_revisions"):
                    db.execute(f"DELETE FROM {table} WHERE workspace=%s", (rag.digest(str(root)),))
