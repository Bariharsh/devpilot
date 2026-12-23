from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import groq
import httpx
from langchain_groq import ChatGroq

from client.cli import run
from client.orchestrator import choose


class RoutingTests(IsolatedAsyncioTestCase):
    async def test_workspace_commits(self):
        from client.runtime import Runtime, route
        from unittest.mock import AsyncMock
        remote = AsyncMock()
        remote.call_tool.return_value.is_error = False
        remote.call_tool.return_value.structured_content = {"commits": [{"sha": "12345678", "title": "Demo"}]}
        client = Runtime(remote, lambda _: None)
        client.repo = "user/demo-2.O"
        self.assertEqual(choose("/commits", "local")[0], "github")
        self.assertEqual(await route(client, "/commits"), ("user/demo-2.O\n1234567 Demo", False))
        await route(client, "show recent commits in other/repo")
        self.assertEqual(client.repo, "other/repo")

    async def test_mixed_request_prompts_before_github(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        question = ("use github mcp and give me the latest commit and "
                    "use the local mcp and give me the issue in navbar")
        turns = []
        async def capture(runtime, tools, task, *args, **kwargs):
            turns.append((runtime.repo, runtime.workspace, task))
            return "ok", False
        with patch("builtins.input", side_effect=[question, "user/project", "/exit"]) as prompt, \
                patch("client.chat.ask", side_effect=capture), patch("builtins.print"):
            await run(workspace=root, interactive=True, auto_rag=False)
        self.assertIn("OWNER/REPO", prompt.call_args_list[1].args[0])
        self.assertEqual(turns, [("user/project", None, "give me the latest commit"),
                                 (None, root, "give me the issue in navbar")])

    def test_routing(self):
        for text, expected in [
            ("use GitHub MCP", ("github", "")),
            ("switch to local MCP", ("local", "")),
            ("/github /repo owner/name", ("github", "/repo owner/name")),
            ("use GitHub MCP to list my repositories", ("github", "list my repositories")),
            ("show recent commits in foo/bar", ("github", "show recent commits in foo/bar")),
            ("/read github.py", ("local", "/read github.py")),
            ("what does src/github.py do?", ("local", "what does src/github.py do?")),
        ]:
            self.assertEqual(choose(text, "local"), expected)
        self.assertEqual(choose("what about yesterday?", "github")[0], "github")
        self.assertEqual(choose("explain my local project", "github")[0], "local")

    async def test_session_isolation(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        turns = []
        async def capture(runtime, tools, question, *args, **kwargs):
            turns.append((runtime.workspace, {t.name for t in tools}, kwargs["thread_id"],
                          kwargs["issue_handler"], runtime.auto_rag))
            return "ok", False
        inputs = ["explain this project", "use github MCP", "show recent commits in a/b",
                  "what changed?", "/local inspect it", "/exit"]
        with patch("builtins.input", side_effect=inputs), patch("client.chat.ask", side_effect=capture), \
                patch("client.cli.github_token", return_value="test"), patch("builtins.print"):
            await run(workspace=root, interactive=True, authenticated=True, auto_rag=False)
        self.assertEqual([t[0] for t in turns], [root, None, None, root])
        self.assertIn("edit_file", turns[0][1])
        self.assertNotIn("edit_file", turns[1][1])
        self.assertIn("get_commit_history", turns[1][1])
        self.assertNotIn("get_commit_history", turns[0][1])
        self.assertEqual(turns[0][2], turns[3][2])
        self.assertNotEqual(turns[0][2], turns[1][2])
        self.assertIsNone(turns[0][3])
        self.assertIsNotNone(turns[1][3])

    async def test_groq_error_redaction(self):
        response = httpx.Response(400, request=httpx.Request("POST", "https://example.org"))
        error = groq.BadRequestError("private", response=response, body={
            "error": {"code": "tool_use_failed", "failed_generation": "private"}})
        with TemporaryDirectory() as root, patch("client.agent.groq_key", return_value="fake"), \
                patch.object(ChatGroq, "_agenerate", side_effect=error):
            answer, failed = await run(workspace=root, question="explain", provider="groq", auto_rag=False)
        self.assertTrue(failed)
        self.assertIn("400 (tool_use_failed)", answer)
        self.assertNotIn("private", answer)
