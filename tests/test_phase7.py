import base64
import json
import os
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx

from client import cli
from servers.github_server import server


@patch.dict(os.environ, {"GITHUB_TOKEN": "fake", "DEVPILOT_APPROVED_ISSUE": "null"})
class GitHubToolTests(IsolatedAsyncioTestCase):
    async def test_missing_token(self):
        with patch.object(cli, "github_token", return_value=""):
            output, failed = await cli.run("list_my_repositories", authenticated=True)
        self.assertTrue(failed)
        self.assertIn("GITHUB_TOKEN", output)

    async def test_auth_header(self):
        with patch.object(httpx.AsyncClient, "get", autospec=True,
                          return_value=httpx.Response(200, json=[])) as get:
            await server.list_my_repositories()
            self.assertEqual(get.call_args.args[0].headers["Authorization"], "Bearer fake")
            self.assertEqual(get.call_args.args[1], "/user/repos")

    async def test_cancel_issue(self):
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="no"), \
             patch.object(cli, "stdio_client") as start, patch("builtins.print"):
            _, failed = await cli.run("create_issue", dict(owner="a", repo="b", title="title"),
                                      authenticated=True)
            self.assertTrue(failed)
            start.assert_not_called()

    async def test_issue_approval_once(self):
        args = dict(owner="a", repo="b", title="Add docs")
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="CREATE"), \
             patch("builtins.print"):
            os.environ["DEVPILOT_APPROVED_ISSUE"] = cli.approve_issue(args)
        with patch.object(server, "github", return_value={"number": 1, "html_url": "url"}) as api:
            await server.create_issue(**args)
            with self.assertRaisesRegex(ValueError, "approval"):
                await server.create_issue(**args)
            api.assert_awaited_once_with("/repos/a/b/issues", payload={"title": "Add docs", "body": ""})

    async def test_changed_target(self):
        os.environ["DEVPILOT_APPROVED_ISSUE"] = json.dumps(dict(owner="a", repo="b", title="x", body=""))
        with patch.object(server, "github") as api, self.assertRaisesRegex(ValueError, "approval"):
            await server.create_issue("a", "other", "x")
        api.assert_not_awaited()

    async def test_files(self):
        with self.assertRaises(ValueError):
            server.contents_path("a", "b", "src/../file")
        row = dict(encoding="base64", content=base64.b64encode(b"a"*6001), sha="abc")
        with patch.object(server, "github", return_value=row) as api:
            result = await server.read_file("a", "b", "src/file #1")
            api.assert_awaited_once_with("/repos/a/b/contents/src/file%20%231")
            self.assertEqual(result["next_offset"], 6000)

    async def test_scoped_search(self):
        with patch.object(server, "github", return_value={"items": [], "incomplete_results": False}) as api:
            await server.search_code("a", "b", "agent")
            api.assert_awaited_once_with("/search/code", q="repo:a/b agent", page=1, per_page=10)
            with self.assertRaises(ValueError):
                await server.search_code("a", "b", "repo:another/repo")

    async def test_patch_limit(self):
        row = dict(filename="a", status="modified", additions=2, deletions=1, patch="a"*2100)
        with patch.object(server, "github", return_value=[row]):
            result = await server.get_pull_request_diff("a", "b", 5)
            self.assertTrue(result["files"][0]["truncated_or_missing"])

    async def test_retry_after(self):
        response = httpx.Response(429, headers={"retry-after": "30"})
        with patch.object(httpx.AsyncClient, "get", return_value=response):
            with self.assertRaisesRegex(ValueError, "30 seconds"):
                await server.github("/user/repos")

    async def test_approval_requires_exact_word_ignoring_case_and_spaces(self):
        draft = dict(owner="example", repo="demo", title="Improve")
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.print"):
            for value in ("create", "CREATE", " Create ", "CrEaTe", "", "no", "create now"):
                with self.subTest(value=value), patch("builtins.input", return_value=value):
                    approved = cli.approve_issue(draft)
                    self.assertEqual(bool(approved), value not in ("", "no", "create now"))
