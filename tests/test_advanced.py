import json
import sys
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

import httpx
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from servers.github_server.http_server import create_app

# Exercise the real protocol without requiring network access or an API key.
FIXTURE = """
from mcp.server import MCPServer
from servers.github_server.advanced import register

async def details(owner, repo):
    return {"name": repo}

async def history(owner, repo):
    return {"commits": [{"title": "Improve docs"}]}

server = MCPServer("Fixture")
register(server, details, history)
server.run(transport="stdio")
"""


class AdvancedTests(IsolatedAsyncioTestCase):
    async def test_read_and_render(self):
        server = StdioServerParameters(command=sys.executable, args=["-c", FIXTURE])
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            info = await session.initialize()
            self.assertIsNotNone(info.capabilities.resources)
            guide = await session.read_resource("devpilot://guide")
            self.assertIn("review_pr", guide.contents[0].text)
            result = await session.read_resource("devpilot://repos/example/demo")
            self.assertEqual(json.loads(result.contents[0].text), {"name": "demo"})
            prompt = await session.get_prompt("review_pr", dict(owner="example", repo="demo", number="7"))
            self.assertIn("#7 in example/demo", prompt.messages[0].content.text)
            result = await session.call_tool("repository_brief", dict(owner="a", repo="b", summarize=True))
            self.assertTrue(result.is_error)

    async def test_bidirectional(self):
        server = StdioServerParameters(command=sys.executable, args=["-c", FIXTURE])
        elicit = AsyncMock(return_value=types.ElicitResult(action="accept", content={"focus": "docs"}))
        sample = AsyncMock(return_value=types.CreateMessageResult(
            role="assistant", model="fixture", content=types.TextContent(type="text", text="Summary")))
        progress = AsyncMock()
        async with stdio_client(server) as streams, ClientSession(
                *streams, elicitation_callback=elicit, sampling_callback=sample) as session:
            await session.initialize()
            args = dict(owner="example", repo="demo", interactive=True, summarize=True)
            result = await session.call_tool("repository_brief", args, progress_callback=progress)
            self.assertFalse(result.is_error, str(result))
            self.assertIn("Summary", str(result))
            self.assertIn("docs", sample.await_args.args[1].messages[0].content.text)
            self.assertEqual([c.args[0] for c in progress.await_args_list], [0, 1, 2, 3])
            elicit.return_value = types.ElicitResult(action="cancel")
            result = await session.call_tool("repository_brief", args)
            self.assertIn("cancelled", str(result))
            sample.assert_awaited_once()
            sample.return_value = types.ErrorData(code=-32600, message="Sampling declined.")
            result = await session.call_tool("repository_brief", {**args, "interactive": False})
            self.assertFalse(result.is_error)
            self.assertEqual(result.structured_content["sampling_error"], "Sampling declined.")
            self.assertEqual(result.structured_content["titles"], ["Improve docs"])

    async def test_http_auth(self):
        app = create_app("a" * 64)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                response = await client.get("/mcp", headers=headers)
                self.assertEqual(response.status_code, 401)
