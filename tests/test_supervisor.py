import asyncio
import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from client.connection import connect
from client.discovery import Discovery
from client.runtime import Runtime
from client.supervisor import plan_for, requested, run_team
from servers.github_server import server

A = "a"*40
B = "b"*40


def client(files, partial=False):
    responses = {
        "file_manifest": {"files": files, "partial": partial},
        "list_issues": {"issues": [{"title": "bug"}]},
        "list_pull_requests": {"pull_requests": [{"title": "update"}]},
        "get_commit_history": {"commits": [{"title": "commit"}]},
        "locate_code": {"matches": [{"path": "demo.py", "line": 7, "preview": "hello"}]},
    }

    async def call(name, args):
        return SimpleNamespace(is_error=False, structured_content=responses[name])

    return SimpleNamespace(catalog={"tools": list(responses)}, log=lambda _: None,
                           call_tool=AsyncMock(side_effect=call), auto_rag=None)


class SupervisorTests(IsolatedAsyncioTestCase):
    def test_planning(self):
        self.assertTrue(requested("Compare my local portfolio with user/project on GitHub"))
        self.assertFalse(requested("/local compare this to GitHub"))
        self.assertFalse(requested("Show recent commits in user/project"))
        self.assertFalse(requested("Inspect local src/pages"))
        self.assertFalse(plan_for("/team a/b list open issues").publish)
        self.assertTrue(plan_for("/team a/b open an issue").publish)
        with self.assertRaises(ValueError):
            plan_for("/team compare local and github")
        with self.assertRaises(ValueError):
            plan_for("/team owner/project and another/repo", "other/active")
        plan = plan_for("/team compare and do not create an issue", "a/b")
        self.assertFalse(plan.publish)
        self.assertEqual(plan.repo, "a/b")

    async def test_parallel_plan_approval_once(self):
        local = client({"same": A, "file": A, "new": A})
        remote = client({"same": A, "file": B, "old": B})
        barrier = asyncio.Barrier(2)

        def synchronize(original):
            async def call(name, args):
                if name == "file_manifest":
                    await asyncio.wait_for(barrier.wait(), 3)
                return await original(name, args)
            return call

        for runtime in (local, remote):
            runtime.call_tool.side_effect = synchronize(runtime.call_tool.side_effect)
        approval = AsyncMock(return_value=({"url": "https://example.org/1"}, False))
        plan = plan_for("/team a/b compare, find login, show commits and PRs and create an issue")
        report, failed = await run_team(plan, local, remote, lambda _: None, approval)
        self.assertFalse(failed)
        for expected in ["Different content (1)", "1 identical", '"new"', '"old"',
                         "demo.py:7", "commit", "update", "bug", "Issue created"]:
            self.assertIn(expected, report)
        approval.assert_awaited_once()
        draft = approval.await_args.args[0]
        self.assertEqual((draft["owner"], draft["repo"]), ("a", "b"))
        self.assertNotIn("hello", draft["body"])
        for call in remote.call_tool.await_args_list:
            self.assertEqual(call.args[1], {"owner": "a", "repo": "b"})

    async def test_incomplete_or_equal_blocks_issue(self):
        approval = AsyncMock()
        for local in (client({"x": A}, True), client({"x": B})):
            text, _ = await run_team(plan_for("/team a/b create an issue"),
                                     local, client({"x": B}), lambda _: None, approval)
            self.assertIn("No issue proposed", text)
        approval.assert_not_awaited()

    async def test_recover_and_cancel(self):
        plan = plan_for("/team a/b create an issue")
        local = client({"x": A})
        approval = AsyncMock(return_value=("Cancelled", True))
        text, failed = await run_team(plan, local, client({}), lambda _: None, approval)
        self.assertTrue(failed)
        self.assertIn("Cancelled", text)
        approval.assert_awaited_once()
        local.catalog["tools"] = ["list_directory"]
        local.call_tool.side_effect = None
        local.call_tool.return_value = SimpleNamespace(is_error=False, structured_content={"paths": ["x"]})
        text, _ = await run_team(plan, local, client({}), lambda _: None, approval)
        self.assertIn("Partial scan", text)
        approval.assert_awaited_once()

    async def test_mcp_manifest_matches_git(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "empty").write_text("")
        (root / ".env").write_text("private")
        async with connect(workspace=root) as (session, _):
            result = await session.call_tool("file_manifest", {})
            self.assertEqual(result.structured_content["files"],
                             {"empty": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"})
            runtime = Runtime(session, lambda _: None)
            runtime.catalog["tools"] = ["file_manifest"]
            text, failed = await run_team(plan_for("/compare a/b"), runtime, client({"empty": A}), lambda _: None)
            self.assertFalse(failed)
            self.assertIn("Different content (1)", text)

    async def test_github_manifest(self):
        tree = {"sha": B, "truncated": True, "tree": [
            {"path": "a", "type": "blob", "mode": "100644", "sha": A},
            {"path": "link", "type": "blob", "mode": "120000", "sha": B}]}
        with patch.object(server, "github", return_value=tree):
            result = await server.file_manifest("a", "b")
        self.assertEqual(result["files"], {"a": A})
        self.assertTrue(result["partial"])

    async def test_dynamic_discovery(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        script = folder / "fixture.py"
        script.write_text('from mcp.server import MCPServer\nm = MCPServer("demo")\n'
                          '@m.tool()\ndef echo(word: str) -> str:\n    return word\nm.run()\n')
        config = folder / "config.json"
        config.write_text(json.dumps({"servers": {"demo": {"command": sys.executable,
                                     "args": [str(script)], "tools": ["echo"]}}}))
        async with AsyncExitStack() as stack:
            extra = Discovery(stack, config)
            self.assertIn("configured", await extra.command("/servers", {}))
            self.assertIn("allowlist", await extra.command("/mcp demo edit_file {}", {}))
            self.assertIn("hello", await extra.command('/mcp demo echo {"word":"hello"}', {}))

    async def test_model_synthesis_filters_fake_quotes(self):
        from langchain_ollama import ChatOllama
        local, remote = client({"app.py": A}), client({"app.py": B})

        def add_read(runtime, data):
            default = runtime.call_tool.side_effect
            async def call(name, args):
                if name == "read_file":
                    return SimpleNamespace(is_error=False, structured_content=data)
                return await default(name, args)
            runtime.catalog["tools"].append("read_file")
            runtime.call_tool.side_effect = call
            runtime.record_model = lambda _: None

        add_read(local, {"text": "1: color = 'blue'"})
        add_read(remote, {"sha": B, "text": "color = 'green'"})
        reply = SimpleNamespace(text=json.dumps({"claims": [
            {"answer": "Local color is blue", "source": 1, "quote": "color = 'blue'"},
            {"answer": "Remote color is green", "source": 2, "quote": "color = 'green'"},
            {"answer": "Remote color is red", "source": 2, "quote": "red"},
        ]}), usage_metadata={})
        with patch.object(ChatOllama, "ainvoke", return_value=reply):
            text, failed = await run_team(plan_for("/team a/b explain changes"), local, remote, lambda _: None)
        self.assertFalse(failed)
        self.assertIn("local/app.py:1-1", text)
        self.assertIn("github/app.py:1-1", text)
        self.assertNotIn("Remote color is red", text)

    async def test_cli_team_routes(self):
        from contextlib import asynccontextmanager
        from client.cli import run
        from unittest.mock import Mock
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "demo.py").write_text("pass")
        remote = client({"demo.py": A})
        remote.repo = None
        remote.report = remote.reset_metrics = Mock()

        @asynccontextmanager
        async def session(*args):
            yield remote, []

        with patch("client.supervisor.github_session", session):
            text, failed = await run(workspace=root, auto_rag=False, question="/compare a/b")
            self.assertFalse(failed)
            self.assertIn("Different content (1)", text)
            with patch("builtins.input", side_effect=["Compare my local project with a/b", "/exit"]), \
                    patch("builtins.print") as output:
                await run(workspace=root, auto_rag=False, interactive=True)
            self.assertIn("Different content (1)", str(output.call_args_list))
