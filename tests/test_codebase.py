import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from client.cli import run
from client.connection import connect, discover
from servers.codebase_server.workspace import MAX_BYTES, Workspace


class CodebaseTests(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp) / "demo"
        self.root.mkdir()
        (self.root / "src").mkdir()
        (self.root / "src/app.py").write_text(
            "# def greet():\nclass Service:\n    async def greet(self):\n        return 'hello'\n")
        (self.root / ".env").write_text("TOKEN=hidden")
        (self.root / "secrets.json").write_text("hidden")
        self.outside = Path(tmp) / "outside.py"
        self.outside.write_text("hidden")
        (self.root / "link.py").symlink_to(self.outside)
        (self.root / "escape").symlink_to(tmp)
        os.link(self.outside, self.root / "alias.py")
        self.workspace = Workspace(self.root)

    def test_boundary(self):
        for path in ("/etc/hosts", "../outside.py", "src/../src/app.py", "escape/outside.py",
                     "alias.py", "link.py", "secrets.json", ".env", "src//app.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.workspace.read(path)
        self.assertEqual(self.workspace.walk()[0], ["src/", "src/app.py"])
        with self.assertRaises(ValueError):
            self.workspace.walk("escape")

    def test_size_binary_and_special(self):
        path = self.root / "bad.py"
        for data in (b"a" * (MAX_BYTES + 1), b"x\0y", b"\xff"):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                self.workspace.read("bad.py")
        os.mkfifo(self.root / "pipe.py")
        with self.assertRaises(ValueError):
            self.workspace.read("pipe.py")

    async def test_workspace_rejects_github_modes(self):
        for kwargs in ({"http": True}, {"authenticated": True}, {"tool": "create_issue"}):
            self.assertTrue((await run(workspace=self.root, **kwargs))[1])

    async def test_local_stdio(self):
        (self.root / "pyproject.toml").write_text('[project]\ndependencies=["mcp>=2"]')
        (self.root / "requirements.txt").write_text("# comment\nhttpx\n")
        (self.root / "package.json").write_text('{"dependencies":{"react":"19"}}')
        (self.root / "broken.py").write_text("def broken(:")
        async with connect(workspace=self.root) as (session, info):
            async def call(name, /, **args):
                result = await session.call_tool(name, args)
                self.assertFalse(result.is_error, str(result))
                return result.structured_content

            catalog = await discover(session, info)
            self.assertIn("codebase://tree", catalog["resources"])
            tools = {t.name for t in (await session.list_tools()).tools}
            self.assertEqual(len(tools), 14)
            self.assertNotIn("create_issue", tools)
            self.assertEqual((await call("list_directory", path="src/"))["paths"], ["src/app.py"])
            self.assertIn("src/app.py", (await call("get_project_structure"))["paths"])
            self.assertEqual((await call("read_file", path="src/app.py", lines=1))["next_line"], 2)
            self.assertTrue((await session.call_tool("read_file", {"path": ".env"})).is_error)
            self.assertEqual((await call("search_code", query="hidden"))["matches"], [])
            self.assertEqual((await call("search_code", query="Hello"))["matches"][0]["line"], 4)
            functions = await call("find_function", function_name="greet")
            self.assertEqual(functions["skipped"], 1)
            self.assertEqual([m["line"] for m in functions["matches"]], [3])
            self.assertTrue(functions["matches"][0]["async"])
            deps = (await call("get_dependencies"))["manifests"]
            self.assertEqual(deps["pyproject.toml"]["dependencies"], ["mcp>=2"])
            self.assertEqual(deps["package.json"]["dependencies"]["react"], "19")
            self.assertEqual(deps["requirements.txt"], ["httpx"])
            module = await session.read_resource("codebase://modules/src.app")
            self.assertIn("async def greet", module.contents[0].text)
            tree = await session.read_resource("codebase://tree")
            self.assertIn("src/app.py", json.loads(tree.contents[0].text)["paths"])
            (self.root / "src/app.py").write_text("changed")
            self.assertIn("changed", (await call("read_file", path="src/app.py"))["text"])

    async def test_local_agent_uses_real_server_and_mock_ollama(self):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_ollama import ChatOllama

        request = AIMessage(content="", tool_calls=[
            {"name": "find_function", "args": {"name": "greet"}, "id": "lookup"}])
        answer = AIMessage(content="src/app.py:3")
        responses = [ChatResult(generations=[ChatGeneration(message=m)]) for m in (request, answer)]
        with patch.object(ChatOllama, "_agenerate", side_effect=responses) as model:
            result, failed = await run(workspace=self.root, question="Where is greet defined?")
        self.assertFalse(failed)
        self.assertEqual(result, "src/app.py:3")
        self.assertIn("src/app.py", model.await_args.args[0][-1].content)
        self.assertNotIn("create_issue", str(model.await_args.kwargs["tools"]))

    async def test_review_changes(self):
        path = self.root / "src/app.py"
        original = path.read_text()
        path.chmod(0o750)
        async with connect(workspace=self.root) as (session, info):
            args = {"path": str(path), "old_text": "'hello'", "new_text": "'hi'"}
            with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value=""):
                cancelled = await session.call_tool("edit_file", args)
            self.assertEqual(cancelled.structured_content["status"], "cancelled")
            self.assertEqual(path.read_text(), original)
            with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="APPLY"):
                changed = await session.call_tool("edit_file", args)
                self.assertFalse(changed.is_error, str(changed))
                self.assertEqual(path.read_text(), original.replace("'hello'", "'hi'"))
                self.assertEqual(path.stat().st_mode & 0o777, 0o750)
                created = await session.call_tool("edit_file", {
                    "path": "new.md", "new_text": "Documentation", "create": True})
                self.assertFalse(created.is_error, str(created))
                self.assertEqual((self.root/"new.md").read_text(), "Documentation")
                for denied in ("../outside.py", "escape/outside.py", "link.py", ".env", "new.md"):
                    result = await session.call_tool("edit_file", {
                        "path": denied, "new_text": "wrong", "create": True})
                    self.assertTrue(result.is_error, str(result))
                self.assertEqual(self.outside.read_text(), "hidden")
                self.assertEqual((self.root/"new.md").read_text(), "Documentation")

    def test_conflicts(self):
        from servers.codebase_server.edits import plan, apply
        path = self.root / "src/app.py"
        with self.assertRaises(ValueError):
            plan(self.workspace, "src/app.py", "greet", "say", False)
        change = plan(self.workspace, "src/app.py", "hello", "hey", False)
        path.write_text("User edit")
        with self.assertRaisesRegex(ValueError, "changed"):
            apply(self.workspace, change)
        self.assertEqual(path.read_text(), "User edit")

    async def test_fake_call_fallback(self):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_ollama import ChatOllama

        (self.root / "connection.py").write_text("from mcp import ClientSession\n# GitHub server")
        fake = AIMessage(content='find_function("github mcp server session") No results found.')
        with patch.object(ChatOllama, "_agenerate", return_value=ChatResult(
                generations=[ChatGeneration(message=fake)])):
            result, failed = await run(workspace=self.root, question="github mcp server session")
        self.assertFalse(failed)
        self.assertIn("connection.py", result)
        self.assertNotIn("No results found", result)

    def test_model_boolean_repair(self):
        from client.arguments import prepare
        schema = {"properties": {"create": {"type": "boolean"}, "new_text": {"type": "string"}}}
        args, error = prepare({"create": "false", "new_text": "true"}, schema)
        self.assertIsNone(error)
        self.assertIs(args["create"], False)
        self.assertEqual(args["new_text"], "true")
        self.assertIsNotNone(prepare({"create": "yes"}, schema)[1])

    async def test_portfolio_overview_recovers_from_missing_file(self):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_groq import ChatGroq

        (self.root / "README.md").write_text("Portfolio")
        (self.root / "src/index.astro").write_text("<h1>My projects</h1>")
        calls = [("get_project_structure", {}), ("read_file", {"path": "README.md"}),
                 ("read_file", {"path": "src/index.js"}), ("read_file", {"path": "src/index.astro"})]
        messages = [AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": str(i)}])
                    for i, (name, args) in enumerate(calls)]
        messages.append(AIMessage(content="An Astro portfolio."))
        responses = [ChatResult(generations=[ChatGeneration(message=m)]) for m in messages]
        with patch("client.agent.groq_key", return_value="test"), patch.object(
                ChatGroq, "_agenerate", side_effect=responses) as model:
            result, failed = await run(workspace=self.root, provider="groq",
                                       question="Can you tell me what the project is about?")
        self.assertFalse(failed, result)
        self.assertIn("src/index.astro", model.await_args_list[1].args[0][-1].content)
        self.assertIn("unavailable", model.await_args_list[3].args[0][-1].content)
        self.assertIn("My projects", model.await_args.args[0][-1].content)
        self.assertFalse(model.await_args.kwargs.get("tools"))
        self.assertEqual([m.type for m in model.await_args.args[0]], ["system", "human"])

    def test_language_independent_files(self):
        from servers.codebase_server import edits, rag

        for name in ("Main.hs", "start", "app.futurelang", "page.astro", "lib.nim"):
            (self.root / name).write_text("x" * 4095 + "λ")
            self.assertTrue(self.workspace.read(name).endswith("λ"))
            self.assertIn(name, self.workspace.walk()[0])
            self.assertEqual(edits.plan(self.workspace, name, "λ", "π", False).after[-1], "π")
        draft = edits.plan(self.workspace, "example.newlang", "", "hello", True)
        self.assertEqual(draft.after, "hello")
        for name, raw in (("bundle.dat", b"\x00"), ("bad.bin", b"\xff"), ("doc.pdf", b"%PDF-1.4"),
                          ("identity.key", b"private"), ("backup", b"-----BEGIN OPENSSH PRIVATE KEY-----"),
                          ("late", b"x" * 5000 + b"\x00")):
            (self.root / name).write_bytes(raw)
            with self.assertRaises(ValueError):
                self.workspace.read(name)
        paths = self.workspace.walk()[0]
        self.assertNotIn("identity.key", paths)
        self.assertNotIn("bundle.dat", paths)
        indexed, _ = rag.sources(self.workspace)
        self.assertIn("start", indexed)
        self.assertIn("app.futurelang", indexed)
        self.assertNotIn("late", indexed)
        with self.assertRaises(ValueError):
            edits.plan(self.workspace, "new.data", "", "bad\x01", True)

    async def test_mixed_language_tools(self):
        files = {"utils.zig": "pub fn greet() void {}",
                 "page.astro": "export const greet = () => 'Hi'",
                 "start": "function greet() { echo hello; }"}
        for name, code in files.items():
            (self.root / name).write_text(code)
        async with connect(workspace=self.root) as (session, _):
            for tool, args in [("find_function", {"function_name": "greet"}),
                               ("search_code", {"query": "greet"})]:
                result = await session.call_tool(tool, args)
                self.assertFalse(result.is_error)
                paths = {hit["path"] for hit in result.structured_content["matches"]}
                self.assertEqual(paths, set(files) | {"src/app.py"})
            (self.root / "demo.custom").write_text("define: customGreeting")
            result = await session.call_tool("find_function", {"function_name": "customGreeting"})
            self.assertEqual(result.structured_content["fallback"], "literal")
            self.assertEqual(result.structured_content["matches"][0]["path"], "demo.custom")
