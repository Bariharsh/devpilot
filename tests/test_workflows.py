import asyncio
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, Mock, patch

from client import jobs, models, project, workflows
from client.cli import run
from client.connection import connect
from client.runtime import Runtime
from servers.codebase_server import edits, relationships
from servers.codebase_server.workspace import Workspace
from tests.test_groq_limits import rejected


class Workflows(IsolatedAsyncioTestCase):
    def setUp(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = temp / "project"
        self.root.mkdir()
        self.workspace = Workspace(self.root)
        self.local = Runtime(AsyncMock(), lambda _: None)
        self.local.workspace = self.root
        self.enterContext(patch.object(project, "STORE", temp / "notes.db"))
        self.enterContext(patch.object(edits, "BACKUPS", temp / "backups"))
        self.enterContext(patch.object(models, "cooldowns", {}))

    def test_batch_and_rollback(self):
        path = self.root / "one.py"
        path.write_text("original")
        changes = edits.changeset(
            self.workspace,
            [
                dict(path="one.py", old_text="original", new_text="changed"),
                dict(path="two.ts", create=True, new_text="new"),
            ],
        )
        identifier = edits.commit(self.workspace, changes)
        self.assertEqual(path.read_text(), "changed")
        path.write_text("external edit")
        with self.assertRaises(ValueError):
            edits.rollback_plan(self.workspace, identifier)
        path.write_text("changed")
        edits.commit(self.workspace, edits.rollback_plan(self.workspace, identifier))
        self.assertFalse((self.root / "two.ts").exists())
        self.assertEqual(path.read_text(), "original")
        with self.assertRaises(ValueError):
            edits.rollback_plan(self.workspace, "../x")

    def test_partial_failure_undo(self):
        path = self.root / "one.py"
        path.write_text("old")
        original = edits.write_change

        def fail(workspace, change):
            if change.path == "two.py":
                raise ValueError("simulated")
            original(workspace, change)

        with (
            patch.object(edits, "write_change", side_effect=fail),
            self.assertRaises(ValueError),
        ):
            edits.commit(
                self.workspace,
                [
                    edits.Change("one.py", "old", "new"),
                    edits.Change("two.py", None, "created"),
                ],
            )
        self.assertEqual(path.read_text(), "old")

    def test_project_isolation(self):
        project.notes(self.local, "remember", "Use type hints")
        self.assertIn("type hints", project.context(self.local))
        self.assertEqual(
            project.context(SimpleNamespace(workspace=self.root.parent)), ""
        )
        project.notes(self.local, "forget", "all")
        self.assertFalse(project.context(self.local))

    def test_relationships(self):
        (self.root / "a.py").write_text(
            "from other import login\ndef main(): login()\n"
        )
        (self.root / "app.ts").write_text("export const login = () => verify();")
        edges = relationships.impact(self.workspace, "main")["edges"]
        self.assertIn(("login", "verify"), [(e["source"], e["target"]) for e in edges])
        self.assertEqual(
            relationships.enrich(self.workspace, "What calls login?", [], 2)[0]["line"],
            1,
        )

    async def test_rate_cooldown(self):
        policy = models.Policy("groq", "auto", lambda _: None)
        cloud = AsyncMock(side_effect=rejected("60"))
        fallback = AsyncMock()
        fallback.ainvoke.return_value = SimpleNamespace(content="ok", usage_metadata={})
        with patch.object(models, "local_model", return_value=fallback):
            for _ in range(2):
                await policy.invoke(cloud, [("human", "hello")])
        self.assertEqual(fallback.ainvoke.await_count, 2)
        cloud.assert_awaited_once()
        policy.remaining = 0
        with self.assertRaises(models.BudgetExceeded):
            await policy.invoke(cloud, [])

    async def test_background(self):
        queue = jobs.Jobs()
        seen = []

        async def answer(client, tools, text, *args, **kwargs):
            seen.extend(t.name for t in tools)
            if text == "slow":
                await asyncio.Event().wait()
            return "done", False

        async def command(text):
            return await queue.command(
                text,
                self.local,
                [
                    SimpleNamespace(name=t)
                    for t in ("edit_file", "edit_files", "rollback", "read_file")
                ],
                None,
                Mock(),
                "ollama",
            )

        with patch.object(jobs, "ask", answer):
            await command("/background review")
            await command("/background slow")
            await asyncio.sleep(0)
            self.assertEqual(await command("/results 1"), "done")
            self.assertEqual(await command("/cancel 2"), "cancelled")
            self.assertEqual(seen, ["read_file", "read_file"])
            await queue.close()

    async def test_planner_refuses_unlisted_tools(self):
        flow = workflows.Workflow(self.local, [], "ollama", None, Mock())
        flow.profile, flow.repo = {}, None
        flow.generate = AsyncMock(
            return_value=workflows.Choices(
                steps=[workflows.Choice(tool="shell", value="")]
            )
        )
        with self.assertRaises(ValueError):
            await flow.plan("execute")
        self.assertEqual(flow.generate.await_count, 2)

    @skipUnless(shutil.which("bwrap"), "Bubblewrap required")
    async def test_repair_and_rollback_via_mcp(self):
        file = self.root / "test_bug.py"
        file.write_text(
            "import unittest\nclass Tests(unittest.TestCase):\n"
            " def test_answer(self): self.assertEqual(answer(), 42)\n"
            "def answer(): return 41\n"
        )
        proposal = workflows.Patch(
            changes=[
                workflows.Draft(
                    path="test_bug.py", old_text="return 41", new_text="return 42"
                )
            ]
        )
        with (
            patch.object(workflows.Workflow, "generate", return_value=proposal),
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=["RUN", "APPLY", "RUN", "APPLY"]),
        ):
            text, failed = await run(workspace=self.root, question="/fix wrong answer")
            self.assertFalse(failed, text)
            self.assertIn("return 42", file.read_text())
            command = text.splitlines()[-1]
            self.assertTrue(command.startswith("/rollback "))
            text, failed = await run(workspace=self.root, question=command)
            self.assertFalse(failed, text)
            self.assertIn("return 41", file.read_text())
            self.assertFalse((self.root / "__pycache__").exists())

    async def test_terminal_cancel(self):
        async with connect(workspace=self.root, terminal=True) as (session, _):
            with (
                patch("sys.stdin.isatty", return_value=True),
                patch("builtins.input", return_value="no"),
            ):
                res = await session.call_tool("git_status", {})
            self.assertEqual(res.structured_content["status"], "cancelled")

    async def test_planned_reads_and_model_switch(self):
        from client.chat import chat

        plans = workflows.Choices(
            steps=[
                workflows.Choice(tool="read_file", value="wrong.py"),
                workflows.Choice(tool="run_tests", value=""),
            ]
        )
        steps = workflows.expand_choices(plans, "read demo.py and test")
        self.assertEqual(steps[0].arguments, {"path": "demo.py"})
        with (
            patch(
                "builtins.input",
                side_effect=[
                    "/provider groq",
                    "Hello",
                    "/provider ollama",
                    "Again",
                    "/exit",
                ],
            ),
            patch("builtins.print"),
            patch("client.chat.ask", return_value=("ok", False)) as ask,
        ):
            await chat(self.local, [], None, Mock(), "ollama", None)
        self.assertEqual(
            [c.kwargs["provider"] for c in ask.await_args_list], ["groq", "ollama"]
        )
        self.assertNotEqual(
            ask.await_args_list[0].kwargs["thread_id"],
            ask.await_args_list[1].kwargs["thread_id"],
        )

    async def test_stalled_fallback(self):
        from client.agent import ask
        from langchain_groq import ChatGroq
        from langchain_ollama import ChatOllama

        async def stall(*args, **kwargs):
            await asyncio.sleep(60)

        with (
            patch("client.agent.groq_key", return_value="test"),
            patch.object(models, "FALLBACK_SECONDS", 0.05),
            patch.object(ChatGroq, "_agenerate", side_effect=rejected("60")),
            patch.object(ChatOllama, "_agenerate", side_effect=stall),
        ):
            answer, failed = await asyncio.wait_for(
                ask(self.local, [], "Explain this project", "auto", Mock(), provider="groq"), 5
            )
        self.assertTrue(failed)
        self.assertIn("Ollama llama3.2 did not answer", answer)

    async def test_fallback_on_agent_rate_limit(self):
        from client.agent import ask
        from langchain_groq import ChatGroq
        from langchain_ollama import ChatOllama
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        model_result = ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="answer"))]
        )
        with (
            patch("client.agent.groq_key", return_value="test"),
            patch.object(ChatGroq, "_agenerate", side_effect=rejected("60")),
            patch.object(ChatOllama, "_agenerate", return_value=model_result),
        ):
            result = await ask(None, [], "Hello", "auto", Mock(), provider="groq")
        self.assertEqual(result, ("answer", False))

    @skipUnless(shutil.which("bwrap"), "Bubblewrap required")
    async def test_python_commands(self):
        from servers.terminal_server.server import execute, project as detect

        path = self.root / "sample.py"
        path.write_text("def func():\n    return 1\n")
        for name in ("run_build", "run_linter"):
            result = await execute(
                self.workspace, detect(self.workspace)["tasks"][name]
            )
            self.assertEqual(result["exit_code"], 0, result)
        self.assertFalse((self.root / "__pycache__").exists())

    async def test_repair_stops_after_two_proposals(self):
        flow = workflows.Workflow(self.local, [], "ollama", None, Mock())
        flow.terminal = Mock()
        flow.propose = AsyncMock()
        flow.repairs = 0
        with patch(
            "client.workflows.invoke", return_value={"exit_code": 1, "output": "failed"}
        ):
            with self.assertRaises(ValueError):
                await flow.check("run_tests", "fix", True)
        self.assertEqual(flow.propose.await_count, 2)

    def test_planner_action_boundary(self):
        discovered = {
            tool: Mock()
            for tool in ("read_file", "edit_files", "run_tests", "git_status")
        }
        self.assertEqual(
            set(workflows.permitted("Read main.py then run tests", discovered)),
            {"read_file", "run_tests"},
        )
        self.assertNotIn(
            "edit_files", workflows.permitted("Do not edit main.py", discovered)
        )

    async def test_real_batch_approval(self):
        (self.root / "a.py").write_text("before")
        drafts = [
            {"path": "a.py", "old_text": "before", "new_text": "after"},
            {"path": "b.py", "new_text": "created", "create": True},
        ]
        async with connect(workspace=self.root) as (session, _):
            with (
                patch("sys.stdin.isatty", return_value=True),
                patch("builtins.input", return_value="APPLY") as user,
            ):
                res = await session.call_tool("edit_files", {"changes": drafts})
                user.assert_called_once()
                self.assertFalse(res.is_error, res.content)
                self.assertEqual((self.root / "b.py").read_text(), "created")
                undo = await session.call_tool(
                    "rollback", {"backup": res.structured_content["backup"]}
                )
                self.assertFalse(undo.is_error)
                self.assertFalse((self.root / "b.py").exists())
                self.assertEqual((self.root / "a.py").read_text(), "before")
