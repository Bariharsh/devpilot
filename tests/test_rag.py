import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, Mock, patch

import httpx

from client.agent import grounded_answer
from servers.codebase_server import rag
from servers.codebase_server.workspace import Workspace


class RetrievalTests(IsolatedAsyncioTestCase):
    def test_boundaries(self):
        code = "class A:\n    @staticmethod\n    async def read_file():\n        pass"
        blocks = list(rag.chunks("app.py", code))
        self.assertEqual([b[:3] for b in blocks], [(1, 1, "A"), (2, 4, "read_file")])
        broken = "def (\n" * 33
        self.assertEqual([b[:2] for b in rag.chunks("broken.py", broken)], [(1, 32), (33, 33)])
        self.assertEqual(rag.keywords("readFile_fromDisk"), "read file from disk")

    async def test_embedding_validation(self):
        client = AsyncMock()
        request = httpx.Request("POST", "http://localhost/api/embed")
        client.post.side_effect = [
            httpx.Response(400, text="context length", request=request),
            httpx.Response(200, json={"embeddings": [[1]*384]}, request=request),
            httpx.Response(200, json={"embeddings": [[1]]}, request=request),
        ]
        await rag.embed(client, ["word " * 200])
        self.assertLess(len(client.post.call_args.kwargs["json"]["input"][0]), 400)
        with self.assertRaises(rag.ToolError):
            await rag.embed(client, ["hello"])

    async def test_grounding(self):
        result = SimpleNamespace(is_error=False, structured_content={"matches": []})
        client = Mock(call_tool=AsyncMock(return_value=result))
        llm = AsyncMock()
        args = client, llm, "what?", Mock()
        self.assertTrue((await grounded_answer(*args, semantic=True))[1])
        llm.ainvoke.assert_not_called()
        result.structured_content["matches"].append(
            dict(path="app.py", line=3, end_line=6, text="color = 42"))
        llm.ainvoke.return_value = SimpleNamespace(text='{"claims":[{"answer":"Color is 42","source":1,"quote":"color = 42"}]}', usage_metadata={})
        answer, failed = await grounded_answer(*args, semantic=True)
        self.assertFalse(failed)
        self.assertIn("app.py:3-3", answer)
        client.call_tool.assert_awaited_with("semantic_search", {"query": "what?"})

    def test_cache_eviction(self):
        cache = rag.OrderedDict()
        for i in range(129):
            rag.remember(cache, i, i)
        self.assertEqual(len(cache), 128)
        self.assertNotIn(0, cache)

    def test_filtered_vector_fallback(self):
        db = Mock()
        db.execute.return_value.fetchall.side_effect = [[], [("main.py", 1, 0.1)], []]
        rag.candidates(db, "workspace", "[1]", "main", 1)
        self.assertIn(") + 0 LIMIT", db.execute.call_args_list[2].args[0])
        self.assertEqual(db.execute.call_args.args[1][0], ["main.py"])

    @skipUnless(os.getenv("DEVPILOT_TEST_RAG") == "1", "requires local PostgreSQL and Ollama")
    async def test_incremental_index(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        workspace = Workspace(root)
        source = root / "app.py"
        source.write_text("def greet(): return 'hello'")
        (root / ".env").write_text("secret")
        progress = AsyncMock()
        try:
            self.assertEqual((await rag.index(workspace, progress))["files"], 1)
            self.assertEqual((await rag.index(workspace, progress))["embedded"], 0)
            self.assertEqual((await rag.search(workspace, "hello"))["matches"][0]["path"], "app.py")
            with patch.object(rag, "encode", side_effect=AssertionError("unexpected embedding")):
                repeat = await rag.search(workspace, "hello")
                self.assertTrue(repeat["cache_hit"])
            source.write_text("def greet(): return 'hi'")
            self.assertFalse((await rag.search(workspace, "hello"))["matches"])
            self.assertEqual((await rag.index(workspace, progress))["updated"], 1)
            with patch.object(rag, "encode", side_effect=AssertionError("query vector lost")):
                refreshed = await rag.search(workspace, "hello")
                self.assertFalse(refreshed["cache_hit"])
                self.assertNotIn("hello", str(refreshed["matches"]))
            source.unlink()
            self.assertEqual((await rag.index(workspace, progress))["removed"], 1)
        finally:
            with rag.database() as db:
                db.execute("DELETE FROM code_revisions WHERE workspace=%s", (rag.digest(str(workspace.root)),))
                db.execute("DELETE FROM code_chunks WHERE workspace=%s", (rag.digest(str(workspace.root)),))
