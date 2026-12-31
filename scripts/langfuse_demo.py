"""Phase 11.9.1 — trace one synthetic request without reading a workspace."""
import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


def record_demo(client):
    with client.start_as_current_observation(name="devpilot.demo", as_type="span"):
        trace_id = client.get_current_trace_id()
        with client.start_as_current_observation(name="demo.route", as_type="span") as step:
            step.update(input={"command": "/tree"}, output={"server": "local"})
    client.flush()
    return trace_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="Send the demo to the configured Langfuse project")
    args = parser.parse_args()
    if args.send:
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        keys = ["LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"]
        missing = [key for key in keys if not os.getenv(key)]
        if missing:
            parser.error("Set these in devpilot/.env first: " + ", ".join(missing))
        client = Langfuse()
    else:
        exporter = InMemorySpanExporter()
        client = Langfuse(public_key="pk-lf-demo", secret_key="sk-lf-demo",
                          base_url="http://127.0.0.1:3000", span_exporter=exporter,
                          sample_rate=1.0)
    try:
        if args.send and not client.auth_check():
            parser.error("Check your Langfuse project keys and base URL.")
        trace_id = record_demo(client)
        if not trace_id:
            parser.error("No trace recorded. Check whether tracing is disabled.")
        print("Trace ID:", trace_id)
        if args.send:
            print("Look for devpilot.demo in Langfuse:", client.get_trace_url(trace_id=trace_id))
        else:
            spans = exporter.get_finished_spans()
            by_name = {span.name: span for span in spans}
            root = by_name.get("devpilot.demo")
            child = by_name.get("demo.route")
            if not (root and child and child.parent == root.context
                    and root.context.trace_id == child.context.trace_id == int(trace_id, 16)):
                parser.error("Expected a parent and child span in one trace.")
            print("Local trace only. Both spans verified.")
            print("devpilot.demo\n  └── demo.route  /tree → local")
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
