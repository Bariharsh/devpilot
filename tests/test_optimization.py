import asyncio
from io import StringIO
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import httpx

from client.chat import chat
from client.cli import run
from client.runtime import Runtime, route, workflow
from servers.github_server.server import github


def response(**data):
    return SimpleNamespace(is_error=False, structured_content=data)


class OptimizationTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = AsyncMock()
        self.session.call_tool.return_value = response(file_count=12)
        self.runtime = Runtime(self.session, lambda _: None)

    async def test_cache_keys_expiry_and_isolation(self):
        r = self.runtime
        with patch("client.runtime.monotonic", return_value=10) as clock:
            await route(r, "How many files are in a/demo?")
            await route(r, "How many files does it contain?")
            self.assertEqual((r.calls, r.hits), (1, 1))
            clock.return_value = 71
            await route(r, "How many files does it contain?")
            await route(r, "How many files are in b/demo?")
            await route(r, "/refresh")
            await route(r, "How many files does it contain?")
            self.assertEqual(r.calls, 4)
            other = Runtime(self.session, lambda _: None)
            await route(other, "How many files are in b/demo?")
            self.assertEqual(other.calls, 1)

    async def test_parallel_and_coalescing(self):
        calls = set()
        ready = asyncio.Event()

        async def fetch(name, args, **kw):
            calls.add(name)
            if len(calls) == 4:
                ready.set()
            await asyncio.wait_for(ready.wait(), 2)
            return response(entries=[], issues=[], commits=[])

        self.session.call_tool.side_effect = fetch
        self.runtime.repo = "a/demo"
        await asyncio.gather(self.runtime.overview(), self.runtime.overview())
        self.assertEqual(self.session.call_tool.await_count, 4)
        self.assertEqual(self.runtime.hits, 4)

    async def test_errors_and_writes_never_cached(self):
        self.session.call_tool.return_value = SimpleNamespace(is_error=True)
        for _ in range(2):
            await self.runtime.call_tool("list_issues", {})
        self.session.call_tool.return_value = response()
        for _ in range(2):
            await self.runtime.call_tool("create_issue", {})
        self.assertEqual(self.runtime.calls, 4)

    async def test_workflow_context(self):
        self.runtime.catalog = {"prompts": ["review_pr"]}
        self.session.get_prompt.return_value.messages = [SimpleNamespace(content=SimpleNamespace(text="Review"))]
        await route(self.runtime, "Switch to a/demo")
        self.assertEqual(await workflow(self.runtime, "Review PR #42"), "Review")
        self.session.get_prompt.assert_awaited_once_with("review_pr", dict(number="42", owner="a", repo="demo"))
        self.assertIsNone(await route(self.runtime, "How many files are in the docs folder?"))
        self.assertEqual(self.runtime.repo, "a/demo")

    async def test_persistent_repo(self):
        with TemporaryDirectory() as tmp, patch("client.chat.DATABASE", Path(tmp)/"db"):
            for command, expected in [("/repo a/demo", "a/demo"), ("/repo", "a/demo"),
                                      ("/clear", None), ("/repo", None)]:
                runtime = Runtime(self.session, lambda _: None)
                with patch("builtins.input", side_effect=[command, "/exit"]), patch("builtins.print"):
                    await chat(runtime, [], None, runtime.log, "ollama", "thread")
                self.assertEqual(runtime.repo, expected)

    async def test_get_retry_but_no_post_retry(self):
        with patch.object(httpx.AsyncClient, "get", side_effect=[
                httpx.Response(503), httpx.Response(200, json={"ok": True})]) as get:
            self.assertEqual(await github("/test"), {"ok": True})
            self.assertEqual(get.await_count, 2)
        with patch.object(httpx.AsyncClient, "post", side_effect=httpx.ConnectError("offline")) as post:
            with self.assertRaisesRegex(ValueError, "status unknown"):
                await github("/test", payload={"title": "test"})
            post.assert_awaited_once()

    async def test_stats(self):
        self.runtime.stats = True
        self.runtime.record_model({"input_tokens": 12, "output_tokens": 3})
        with redirect_stderr(StringIO()) as output:
            self.runtime.report()
        self.assertIn("12 in, 3 out", output.getvalue())

    async def test_cli_discovery_and_http_guard(self):
        result, failed = await run(catalog=True)
        self.assertFalse(failed)
        self.assertIn("review_pr", result["prompts"])
        self.assertIn("devpilot://guide", result["resources"])
        self.assertIn("repository_brief", result["tools"])
        self.assertTrue((await run(http=True, authenticated=True))[1])

    async def test_agent_records_actual_usage_and_active_repo(self):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_ollama import ChatOllama
        from client.agent import ask

        self.runtime.repo = "example/demo"
        message = AIMessage(content="Done", usage_metadata={
            "input_tokens": 13, "output_tokens": 5, "total_tokens": 18})
        with patch.object(ChatOllama, "_agenerate", return_value=ChatResult(
                generations=[ChatGeneration(message=message)])) as generate:
            answer, failed = await ask(self.runtime, [], "Explain it", None, self.runtime.log, provider="ollama")
        self.assertFalse(failed)
        self.assertEqual(answer, "Done")
        self.assertIn("example/demo", generate.call_args.args[0][0].content)
        self.assertEqual((self.runtime.models, self.runtime.input_tokens, self.runtime.output_tokens), (1, 13, 5))

    async def test_discovery_pagination(self):
        from client.connection import collect
        pages = AsyncMock(side_effect=[SimpleNamespace(tools=["a"], next_cursor="next"),
                                      SimpleNamespace(tools=["b"], next_cursor=None)])
        self.assertEqual(await collect(pages, "tools"), ["a", "b"])
        self.assertEqual(pages.await_args.kwargs["params"].cursor, "next")

    async def test_cli_prompt_and_resource(self):
        data, failed = await run(read="devpilot://guide")
        self.assertFalse(failed)
        self.assertIn("review_pr", data[0])
        data, failed = await run(prompt="review_pr", arguments={"owner": "a", "repo": "b", "number": 4})
        self.assertFalse(failed)
        self.assertIn("#4 in a/b", data[0])

    async def test_brief_elicitation_and_progress(self):
        self.runtime.repo = "a/b"
        with patch("sys.stdin.isatty", return_value=True):
            await route(self.runtime, "/brief")
        call = self.session.call_tool.await_args
        self.assertTrue(call.args[1]["interactive"])
        self.assertTrue(callable(call.kwargs["progress_callback"]))
