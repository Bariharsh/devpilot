import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import groq
import httpx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_groq import ChatGroq

from client import groq_limits as limits
from client.agent import ask
from client.runtime import Runtime


def rejected(seconds):
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.org"),
                              headers={"retry-after": seconds})
    return groq.RateLimitError("private", response=response, body={})


class RateLimitTests(IsolatedAsyncioTestCase):
    async def test_long_or_missing_wait(self):
        for seconds in ["60", "", "-1", "nan"]:
            call = AsyncMock(side_effect=rejected(seconds))
            with self.assertRaises(groq.RateLimitError):
                await limits.infer(call, "test")
            call.assert_awaited_once()
        self.assertIn("60 seconds", limits.explain(rejected("60"), True))

    async def test_retry_once(self):
        call = AsyncMock(side_effect=rejected("1.2"))
        with patch("client.groq_limits.asyncio.sleep") as sleep:
            with self.assertRaises(groq.RateLimitError):
                await limits.infer(call, "test")
            sleep.assert_awaited_once_with(2)
        self.assertEqual(call.await_count, 2)

    def test_compact(self):
        messages = [HumanMessage(content="old"), AIMessage(content="x"*5000),
                    HumanMessage(content="change color"), ToolMessage(
                        name="read_file", tool_call_id="read", content=json.dumps({
                            "text": "\n".join(f"{i}: " + "x"*100 for i in range(15, 80))}))]
        compact = limits.compact(messages)
        self.assertEqual(len(compact[1].content), 800)
        self.assertEqual(len(messages[1].content), 5000)
        data = json.loads(compact[-1].content)
        self.assertEqual(data["next_line"], 15 + len(data["text"].splitlines()))
        self.assertEqual(compact[-1].tool_call_id, "read")

    async def test_edit_does_not_repeat_tools(self):
        session = AsyncMock()
        client = Runtime(session, lambda _: None)
        client.workspace = "/demo"
        def reply(name, text):
            call = {"name": name, "args": {"path": "x.py"}, "id": text}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])
        tools = [SimpleNamespace(name=name, description="demo",
                                 input_schema={"type": "object", "properties": {"path":{"type":"string"}}})
                 for name in ["read_file", "edit_file", "get_dependencies"]]
        session.call_tool.side_effect = [SimpleNamespace(is_error=False, structured_content=data)
                                         for data in ({"text": "1: pass"}, {"status": "cancelled"})]
        with patch("client.agent.groq_key", return_value="test"), patch.object(
                ChatGroq, "_agenerate", side_effect=[reply("read_file", "a"), rejected("0"),
                                                    reply("edit_file", "b")]) as model:
            answer, failed = await ask(client, tools, "Change x.py", "test", lambda _: None)
        self.assertFalse(failed, answer)
        self.assertIn("cancelled", answer)
        self.assertEqual(len(model.await_args.kwargs["tools"]), 2)
        self.assertEqual(model.await_count, 3)
        self.assertEqual([c.args[0] for c in session.call_tool.await_args_list], ["read_file", "edit_file"])
