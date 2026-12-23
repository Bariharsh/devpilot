from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx

from servers.github_server import server


class GitHubTests(IsolatedAsyncioTestCase):
    async def test_issues_skip_pull_requests(self):
        issue = dict(number=3, title="Example", state="open", html_url="https://example.org")
        with patch.object(server, "github", return_value=[{"pull_request": {}}, issue]) as get:
            result = await server.list_issues("example", "demo", page=2)
            self.assertEqual(result["issues"], [issue])
            get.assert_awaited_once_with("/repos/example/demo/issues", state="open",
                                         per_page=20, page=2)

    async def test_missing_repo_is_expected_mcp_error(self):
        with patch.object(httpx.AsyncClient, "get", return_value=httpx.Response(404)):
            with self.assertRaisesRegex(server.ToolError, "404 for example/demo.*--authenticated"):
                await server.get_commit_history("example", "demo")

    async def test_denied_access(self):
        with patch.object(httpx.AsyncClient, "get", return_value=httpx.Response(403)):
            with self.assertRaisesRegex(ValueError, "permissions"):
                await server.github("/repos/example/demo")

    async def test_invalid_name(self):
        with self.assertRaisesRegex(ValueError, "Invalid"):
            await server.get_repository_details("example", "..")

    async def test_commit_subject(self):
        commit = {"sha": "abc", "commit": {"message": "Fix bug\nDetails"}, "html_url": "url"}
        with patch.object(server, "github", return_value=[commit]):
            result = await server.get_commit_history("example", "demo")
            self.assertEqual(result["commits"][0]["title"], "Fix bug")

    async def test_count_nested_files_and_symlinks(self):
        tree = {"sha": "abc", "truncated": False, "tree": [
            {"type": "tree"}, {"type": "blob", "path": "src/main.py"},
            {"type": "blob", "mode": "120000"}, {"type": "commit"},
        ]}
        with patch.object(server, "github", return_value=tree) as get:
            result = await server.count_repository_files("Bariharsh", "vetra")
            get.assert_awaited_once_with("/repos/Bariharsh/vetra/git/trees/HEAD", recursive="1")
            self.assertEqual(result["file_count"], 2)

    async def test_count_rejects_partial_tree(self):
        with patch.object(server, "github", return_value={"truncated": True}):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                await server.count_repository_files("example", "large")
