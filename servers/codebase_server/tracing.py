"""Continue local MCP trace context. Export only fixed stage names and aggregates."""
import os
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar

_active = ContextVar("rag_tracer", default=None)
_client = None
_STAGES = {"rag.index", "rag.retrieve", "rag.scan", "rag.chunk", "rag.embedding",
           "rag.write", "rag.query_rewrite", "rag.cache_lookup", "rag.hybrid_search",
           "rag.source_validation", "rag.reranking", "rag.context_expansion", "rag.graph_retrieval"}


def _parent(meta):
    global _client
    if not meta or not os.getenv("LANGFUSE_SECRET_KEY"):
        return None
    from opentelemetry.trace import get_current_span
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
    ctx = TraceContextTextMapPropagator().extract({"traceparent": meta.get("devpilot.local/traceparent", "")})
    parent = get_current_span(ctx).get_span_context()
    if not parent.is_remote or not parent.is_valid or not parent.trace_flags.sampled:
        return None
    if _client is None:
        from langfuse import Langfuse
        _client = Langfuse(should_export_span=lambda span: span.name in _STAGES, timeout=5)
    return {"trace_id": format(parent.trace_id, "032x"), "parent_span_id": format(parent.span_id, "016x")}


@contextmanager
def request(meta, name):
    parent = None
    with suppress(Exception):
        parent = _parent(meta)
    token = _active.set(_client if parent else None)
    try:
        with stage(name, parent=parent) as metrics:
            yield metrics
    finally:
        _active.reset(token)


@contextmanager
def stage(name, *, parent=None, **metrics):
    client = _active.get()
    if client is None:
        yield metrics
        return
    stack = ExitStack()
    span = None
    with suppress(Exception):
        span = stack.enter_context(client.start_as_current_observation(
            name=name, as_type="retriever" if name == "rag.retrieve" else "span",
            trace_context=parent))
    success = False
    try:
        yield metrics
        success = True
    finally:
        if span is not None:
            with suppress(Exception):
                span.update(metadata=metrics, level="DEFAULT" if success else "ERROR",
                            status_message="success" if success else "error")
        # Close without passing exception messages or source to the exporter.
        with suppress(Exception):
            stack.close()


def shutdown():
    if _client is not None:
        with suppress(Exception):
            _client.shutdown()
