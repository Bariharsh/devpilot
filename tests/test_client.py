from contextlib import chdir, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from client.cli import run


@patch.dict("os.environ", {"GITHUB_TOKEN": ""})
class ClientTests(IsolatedAsyncioTestCase):
    async def test_schema_from_client_directory(self):
        trace = StringIO()
        with chdir(Path(__file__).resolve().parents[1] / "client"), redirect_stderr(trace):
            schema, failed = await run("list_issues", trace=True, schema=True)
        self.assertFalse(failed)
        self.assertEqual(set(schema["required"]), {"owner", "repo"})
        self.assertEqual(schema["properties"]["page"]["minimum"], 1)
        self.assertIn("tools/list", trace.getvalue())
        self.assertNotIn("tools/call", trace.getvalue())

    async def test_missing_arguments_over_stdio(self):
        trace = StringIO()
        with redirect_stderr(trace):
            _, failed = await run("list_issues", {}, trace=True)
        self.assertTrue(failed)
        self.assertIn("tools/call list_issues", trace.getvalue())
