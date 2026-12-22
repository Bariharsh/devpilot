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
        return await ask(self.session, self.tools, "List repos", "test", lambda _: None, provider="ollama")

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

    async def test_repair_duplicated_full_name(self):
        schema = {"type": "object", "required": ["owner", "repo"], "properties": {
            "owner": {"type": "string"}, "repo": {"type": "string"}, "page": {"type": "integer"}}}
        self.tools.append(SimpleNamespace(name="get_commit_history", description="test", input_schema=schema))
        request = reply("get_commit_history")
        request.generations[0].message.tool_calls[0]["args"] = {
            "owner": "fastapi/fastapi", "repo": "fastapi/fastapi", "page": "1"}
        self.generate.side_effect = [request, reply(content="Done")]
        self.assertEqual(await self.run_agent(), ("Done", False))
        self.session.call_tool.assert_awaited_once_with(
            "get_commit_history", {"owner": "fastapi", "repo": "fastapi", "page": 1})

    async def test_wrong_tool_then_file_count(self):
        self.tools[0].input_schema["properties"]["owner"]["pattern"] = "^[A-Za-z]+$"
        self.tools.append(SimpleNamespace(name="count_repository_files", description="count",
            input_schema={"type": "object", "properties": {"owner": {}, "repo": {}}}))
        first = reply("list_repositories")
        first.generations[0].message.tool_calls[0]["args"] = {"owner": "Bariharsh/vetra"}
        second = reply("count_repository_files")
        second.generations[0].message.tool_calls[0]["args"] = {"repo": "Bariharsh/vetra"}
        self.generate.side_effect = [first, second, reply(content="82 files")]
        self.session.call_tool.return_value.structured_content = {"file_count": 82}
        self.assertEqual(await self.run_agent(), ("82 files", False))
        self.session.call_tool.assert_awaited_once_with(
            "count_repository_files", {"owner": "Bariharsh", "repo": "vetra"})

    async def test_conflicting_owner_stops_after_one_retry(self):
        self.tools.append(SimpleNamespace(name="get_repository_details", description="test",
            input_schema={"type": "object", "properties": {"owner": {}, "repo": {}}}))
        request = reply("get_repository_details")
        request.generations[0].message.tool_calls[0]["args"] = {
            "owner": "other", "repo": "fastapi/fastapi"}
        self.generate.side_effect = lambda *a, **kw: request.model_copy(deep=True)
        answer, failed = await self.run_agent()
        self.assertTrue(failed)
        self.assertIn("Correction limit", answer)
        self.assertEqual(self.generate.await_count, 2)
        self.session.call_tool.assert_not_awaited()

    async def run_groq(self):
        return await ask(self.session, self.tools, "List repos", None, lambda _: None)

    @patch("client.agent.groq_key", return_value="")
    async def test_missing_key(self, key):
        answer, failed = await self.run_groq()
        self.assertTrue(failed)
        self.assertIn("GROQ_API_KEY", answer)
        self.session.call_tool.assert_not_awaited()

    @patch("client.agent.groq_key", return_value="fake-test-key")
    async def test_groq_tool_round_trip(self, key):
        import json
        requests = []

        async def send(request, **kwargs):
            requests.append(json.loads(request.content))
            message = {"role": "assistant", "content": "No repositories."}
            if len(requests) == 1:
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "abc", "type": "function", "function": {
                        "name": "list_repositories", "arguments": '{"owner":"octocat"}'}}]}
            return httpx.Response(200, request=request, json={
                "id": "test", "object": "chat.completion", "created": 1,
                "model": "openai/gpt-oss-120b",
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if len(requests) == 1 else "stop"}]})

        with patch.object(httpx.AsyncClient, "send", side_effect=send):
            self.assertEqual(await self.run_groq(), ("No repositories.", False))
        self.assertEqual(requests[0]["model"], "openai/gpt-oss-120b")
        self.assertEqual(requests[1]["messages"][-1]["tool_call_id"], "abc")
        self.session.call_tool.assert_awaited_once_with("list_repositories", {"owner": "octocat"})

    @patch("client.agent.groq_key", return_value="fake-test-key")
    async def test_groq_auth_error(self, key):
        async def reject(request, **kwargs):
            return httpx.Response(401, request=request, json={"error": "fake-test-key"})

        with patch.object(httpx.AsyncClient, "send", side_effect=reject):
            answer, failed = await self.run_groq()
        self.assertTrue(failed)
        self.assertIn("rejected", answer)
        self.assertNotIn("fake-test-key", answer)

    @patch("client.agent.groq_key", return_value="fake-test-key")
    async def test_groq_unavailable_model(self, key):
        async def missing(request, **kwargs):
            return httpx.Response(404, request=request, json={"error": {"code": "model_not_found"}})

        with patch.object(httpx.AsyncClient, "send", side_effect=missing):
            answer, failed = await ask(self.session, self.tools, "List repos", "old-model", lambda _: None)
        self.assertTrue(failed)
        self.assertIn("old-model", answer)
        self.assertIn("--model", answer)

    async def test_chat_issue_uses_approval_handler_once(self):
        draft = {"owner": "example", "repo": "demo", "title": "Improve", "body": "Add docs"}
        self.tools[1].input_schema["properties"] = {k: {"type": "string"} for k in draft}
        request = reply("create_issue")
        request.generations[0].message.tool_calls[0]["args"] = draft
        self.generate.return_value = request
        handler = AsyncMock(return_value=({"url": "https://example.org/issues/1"}, False))
        answer, failed = await ask(self.session, self.tools, "File an issue", "test", lambda _: None,
                                   provider="ollama", issue_handler=handler)
        self.assertFalse(failed)
        self.assertIn("https://example.org/issues/1", answer)
        handler.assert_awaited_once_with(draft)
        self.session.call_tool.assert_not_awaited()
        self.generate.assert_awaited_once()

    async def test_cancelled_issue_stops_agent(self):
        self.generate.return_value = reply("create_issue")
        handler = AsyncMock(return_value=("Issue cancelled.", True))
        answer, failed = await ask(self.session, self.tools, "File an issue", "test", lambda _: None,
                                   provider="ollama", issue_handler=handler)
        self.assertTrue(failed)
        self.assertIn("cancelled", answer)
        handler.assert_awaited_once()
        self.session.call_tool.assert_not_awaited()
