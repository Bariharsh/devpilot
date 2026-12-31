"""Exercise both processes against a loopback-only OTLP collector."""
import gzip
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch

from client import telemetry
from client.connection import connect
from client.runtime import Runtime


@skipUnless(find_spec("langfuse") and os.getenv("DEVPILOT_TEST_RAG") == "1",
            "requires observability extra and PostgreSQL")
class DistributedTraceTests(IsolatedAsyncioTestCase):
    async def test_index_and_repeat_search(self):
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
        from servers.codebase_server import rag

        spans = []

        class Collector(BaseHTTPRequestHandler):
            def do_POST(self):
                data = self.rfile.read(int(self.headers["Content-Length"]))
                if self.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                request = ExportTraceServiceRequest.FromString(data)
                for resource in request.resource_spans:
                    for scope in resource.scope_spans:
                        spans.extend(scope.spans)
                self.send_response(200)
                self.end_headers()

        http = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Collector))
        Thread(target=http.serve_forever, daemon=True).start()
        self.addCleanup(http.shutdown)
        self.enterContext(patch.dict(os.environ, LANGFUSE_BASE_URL=f"http://127.0.0.1:{http.server_port}",
                                     LANGFUSE_PUBLIC_KEY="pk-lf-local-test", LANGFUSE_SECRET_KEY="sk-lf-test"))
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "private_fixture.py").write_text("def private_symbol():\n    return 72\n")

        @telemetry.request("agent")
        async def execute(runtime):
            result = await runtime.call_tool("index_workspace", {})
            self.assertFalse(result.is_error, result.content)
            for hit in (False, True):
                result = await runtime.call_tool("semantic_search", {"query": "what calls private_symbol"})
                self.assertFalse(result.is_error, result.content)
                self.assertEqual(result.structured_content["cache_hit"], hit)
            return "ok", False

        try:
            with telemetry.tracing(True, "/dev/null"):
                async with connect(workspace=root) as (session, _):
                    runtime = Runtime(session, lambda _: None)
                    runtime.workspace = root
                    await execute(runtime)
        finally:
            with rag.database() as db:
                for table in ("code_chunks", "code_revisions"):
                    db.execute(f"DELETE FROM {table} WHERE workspace=%s", (rag.digest(str(root)),))
        names = [span.name for span in spans]
        self.assertEqual(names.count("rag.retrieve"), 2, names)
        for stage in ("query_rewrite", "source_validation", "context_expansion", "graph_retrieval"):
            self.assertEqual(names.count("rag." + stage), 2)
        if rag.ADVANCED:
            self.assertEqual(names.count("rag.reranking"), 2)
        self.assertEqual(names.count("rag.hybrid_search"), 1)
        self.assertEqual(names.count("rag.embedding"), 2)
        self.assertEqual(len({s.trace_id for s in spans}), 1)
        by_id = {s.span_id: s.name for s in spans}
        for span in spans:
            if span.name != "devpilot.request":
                self.assertIn(span.parent_span_id, by_id)
            if span.name in ("rag.index", "rag.retrieve"):
                expected = "mcp.index_workspace" if span.name == "rag.index" else "mcp.semantic_search"
                self.assertEqual(by_id[span.parent_span_id], expected)
        self.assertNotIn("private_", str(spans))
