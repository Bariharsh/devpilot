import json
from importlib.util import find_spec
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import Mock, patch

from client import telemetry


class RequestTests(IsolatedAsyncioTestCase):
    async def test_disabled_and_failed_tracing_do_not_replay(self):
        calls = []

        @telemetry.request("agent")
        async def execute():
            calls.append(1)
            return "answer", False

        with telemetry.tracing(False, None):
            self.assertEqual(await execute(), ("answer", False))
        client = Mock()
        client.start_as_current_observation.side_effect = RuntimeError()
        token = telemetry._current.set(client)
        self.addCleanup(telemetry._current.reset, token)
        self.assertEqual(await execute(), ("answer", False))
        self.assertEqual(len(calls), 2)

    @skipUnless(find_spec("langfuse"), "install the observability extra")
    async def test_private_text_and_distinct_traces(self):
        from langfuse import Langfuse
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        exporter = InMemorySpanExporter()

        @telemetry.request("agent")
        async def execute(prompt, failed):
            if failed is None:
                raise ValueError("private-exception")
            return "private-answer", failed

        def local(**kwargs):
            return Langfuse(**kwargs, span_exporter=exporter)

        with patch.dict("os.environ", LANGFUSE_PUBLIC_KEY="pk-lf-test",
                        LANGFUSE_SECRET_KEY="sk-lf-test", LANGFUSE_BASE_URL="http://localhost:3000"), \
                patch("langfuse.Langfuse", side_effect=local), telemetry.tracing(True, "/dev/null"):
            for failed in (False, True):
                self.assertEqual(await execute("private-prompt", failed), ("private-answer", failed))
            with self.assertRaises(ValueError):
                await execute("private-prompt", None)
            telemetry._current.get().flush()
            spans = exporter.get_finished_spans()
            self.assertEqual(len({s.context.trace_id for s in spans}), 3)
            self.assertTrue(all(s.name == "devpilot.request" and not s.parent for s in spans))
            self.assertNotIn("private-", "".join(s.to_json() for s in spans))
            self.assertEqual([s.attributes.get("langfuse.observation.status_message") for s in spans],
                             ["success", "error", "error"])

    @skipUnless(find_spec("langfuse"), "install the observability extra")
    async def test_mcp_children_and_cache(self):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from langfuse import Langfuse
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from client.runtime import Runtime

        exporter = InMemorySpanExporter()
        session = AsyncMock()
        session.call_tool.side_effect = [
            SimpleNamespace(is_error=False, content="private-output"),
            SimpleNamespace(is_error=True, content="private-error"),
            RuntimeError("private-exception"), asyncio.CancelledError(),
        ]
        runtime = Runtime(session, lambda _: None)

        @telemetry.request("agent")
        async def execute():
            for _ in range(2):
                await runtime.call_tool("read_file", {"path": "private-file"})
            runtime.workspace = "/private-workspace"
            await runtime.call_tool("search_code", {})
            with self.assertRaises(RuntimeError):
                await runtime.call_tool("private-tool", {})
            with self.assertRaises(asyncio.CancelledError):
                await runtime.call_tool("find_function", {})
            return "private-result", True

        with patch.dict("os.environ", LANGFUSE_PUBLIC_KEY="pk-lf-tools",
                        LANGFUSE_SECRET_KEY="sk-lf-test", LANGFUSE_BASE_URL="http://localhost:3000"), \
                patch("langfuse.Langfuse", side_effect=lambda **kw: Langfuse(**kw, span_exporter=exporter)), \
                telemetry.tracing(True, "/dev/null"):
            await execute()
            telemetry._current.get().flush()
            spans = exporter.get_finished_spans()
        self.assertEqual(session.call_tool.await_count, 4)
        self.assertEqual([s.name for s in spans], ["mcp.read_file", "mcp.read_file", "mcp.search_code",
                         "mcp.unknown", "mcp.find_function", "devpilot.request"])
        self.assertTrue(all(s.parent == spans[-1].context for s in spans[:-1]))
        self.assertEqual([s.attributes.get("langfuse.observation.status_message") for s in spans],
                         ["success", "success", "error", "error", "cancelled", "error"])
        self.assertNotIn("private-", "".join(s.to_json() for s in spans))

    @skipUnless(find_spec("langfuse"), "install the observability extra")
    async def test_generation_fallback(self):
        from langfuse import Langfuse
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_groq import ChatGroq
        from langchain_ollama import ChatOllama
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from client import agent, models
        from tests.test_groq_limits import rejected

        exporter = InMemorySpanExporter()
        reply = AIMessage(content="private-answer", usage_metadata={
            "input_tokens": 17, "output_tokens": 4, "total_tokens": 21})
        with (
            patch.dict("os.environ", LANGFUSE_PUBLIC_KEY="pk-lf-model",
                       LANGFUSE_SECRET_KEY="sk-lf-test", LANGFUSE_BASE_URL="http://localhost:3000"),
            patch("langfuse.Langfuse", side_effect=lambda **kw: Langfuse(**kw, span_exporter=exporter)),
            telemetry.tracing(True, "/dev/null"),
            patch.object(models, "cooldowns", {}),
            patch.object(agent, "groq_key", return_value="private-key"),
            patch.object(ChatGroq, "_agenerate", side_effect=rejected("60")),
            patch.object(ChatOllama, "_agenerate", return_value=ChatResult(
                generations=[ChatGeneration(message=reply)])),
        ):
            result = await agent.ask(None, [], "private-question", "auto", Mock(), provider="groq")
            self.assertEqual(result, ("private-answer", False))
            telemetry._current.get().flush()
            spans = exporter.get_finished_spans()
        self.assertEqual([s.name for s in spans], ["llm.generate", "llm.generate", "devpilot.request"])
        self.assertTrue(all(s.parent == spans[-1].context for s in spans[:-1]))
        self.assertNotIn("private-", "".join(s.to_json() for s in spans))
        self.assertIn("rate_limited", spans[0].attributes.values())
        self.assertIn("llama3.2", spans[1].attributes.values())
        usage = json.loads(spans[1].attributes["langfuse.observation.usage_details"])
        self.assertEqual(usage, {"input": 17, "output": 4, "total": 21})
        self.assertIn("fallback", str(spans[1].attributes))

    @skipUnless(find_spec("langfuse"), "install the observability extra")
    async def test_background_index_without_request(self):
        from unittest.mock import AsyncMock

        client = Mock()
        token = telemetry._current.set(client)
        self.addCleanup(telemetry._current.reset, token)
        index = AsyncMock(return_value="ready")
        result = await telemetry.tool_call(index(), "local", "index_workspace")
        self.assertEqual(result, "ready")
        index.assert_awaited_once()
        callback = telemetry.callbacks("ollama")[0]
        await callback.on_chat_model_start({}, [], run_id="background")
        self.assertEqual(client.mock_calls, [])
