from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import httpx
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama

from client.agent import ask, MAX_CALLS


def reply(*names, content=""):
    calls = [{"name": name, "args": {"owner": "octocat"}, "id": str(i)}
             for i, name in enumerate(names)]
    message = AIMessage(content=content, tool_calls=calls)
    return ChatResult(generations=[ChatGeneration(message=message)])


class AgentTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.generate = self.enterContext(patch.object(ChatOllama, "_agenerate"))
        self.session = AsyncMock()
        self.session.call_tool.return_value = SimpleNamespace(
            structured_content={"repositories": []}, is_error=False)
        schema = {"type": "object", "properties": {"owner": {"type": "string"}}}
        self.tools = [SimpleNamespace(name=name, description="test", input_schema=schema)
                      for name in ["list_repositories", "create_issue"]]

    async def run_agent(self):
        return await ask(self.session, self.tools, "List repos", "test", lambda _: None)

    async def test_round_trip(self):
        self.generate.side_effect = [reply("list_repositories"), reply(content="No repositories.")]
        self.assertEqual(await self.run_agent(), ("No repositories.", False))
        self.session.call_tool.assert_awaited_once_with("list_repositories", {"owner": "octocat"})
        self.assertEqual(len(self.generate.call_args.kwargs["tools"]), 1)
        self.assertEqual(self.generate.call_args.args[0][-1].content, '{"repositories": []}')

    async def test_write_rejected_before_batch(self):
        self.generate.return_value = reply("list_repositories", "create_issue")
        self.assertTrue((await self.run_agent())[1])
        self.session.call_tool.assert_not_awaited()

    async def test_loop_limit(self):
        self.generate.side_effect = lambda *a, **kw: reply("list_repositories")
        self.assertTrue((await self.run_agent())[1])
        self.assertEqual(self.session.call_tool.await_count, MAX_CALLS)

    async def test_model_timeout(self):
        self.generate.side_effect = httpx.ReadTimeout("slow model")
        answer, failed = await self.run_agent()
        self.assertTrue(failed)
        self.assertIn("timed out", answer)

    async def test_tool_failure(self):
        self.generate.return_value = reply("list_repositories")
        self.session.call_tool.return_value = SimpleNamespace(
            structured_content={"error": "rate limit"}, is_error=True)
        answer, failed = await self.run_agent()
        self.assertTrue(failed)
        self.assertIn("rate limit", answer)
        self.generate.assert_awaited_once()
