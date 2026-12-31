"""Opt-in request tracing. Only fixed labels cross the telemetry boundary."""
import asyncio
import os
import re
import sys
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
from functools import wraps

from dotenv import dotenv_values
from langchain_core.callbacks import AsyncCallbackHandler

_counts = ContextVar("mcp_counts", default=None)
_server_env = ContextVar("rag_tracing_env", default=None)
_current = ContextVar("devpilot_tracer", default=None)


# Never use arbitrary server-provided names as telemetry labels.
_TOOL_SPANS = {"mcp." + name for name in """
    list_repositories get_repository_details list_issues get_commit_history
    count_repository_files file_manifest list_my_repositories list_directory
    read_file search_code list_pull_requests get_pull_request_diff create_issue
    repository_brief get_project_structure find_function locate_code edit_file
    edit_files rollback get_dependencies get_impact index_workspace semantic_search
    detect_project run_tests run_build run_linter git_status git_diff git_log unknown
""".split()}


@contextmanager
def tracing(enabled, env_file):
    if not enabled:
        yield
        return
    try:
        from langfuse import Langfuse
    except ImportError:
        raise SystemExit("Run with uv run --extra observability to use --langfuse.") from None
    config = {**dotenv_values(env_file), **os.environ}
    keys = ("LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
    missing = [key for key in keys if not config.get(key)]
    if missing:
        raise SystemExit("Missing Langfuse settings: " + ", ".join(missing))
    client = Langfuse(
        base_url=config[keys[0]], public_key=config[keys[1]], secret_key=config[keys[2]],
        should_export_span=lambda span: span.name in {"devpilot.request", "llm.generate", "rag.citation_verify"} or span.name in _TOOL_SPANS,
        timeout=5,
    )
    env_token = _server_env.set({k: config[k] for k in keys})
    token = _current.set(client)
    try:
        yield
    finally:
        _server_env.reset(env_token)
        _current.reset(token)
        with suppress(Exception):
            client.shutdown()


async def _observe(operation, name, category, metadata):
    client = _current.get()
    if client is None:
        return await operation

    stack = ExitStack()
    try:
        span = stack.enter_context(client.start_as_current_observation(
            name=name, as_type=category, metadata=metadata,
        ))
    except Exception:
        print("Tracing unavailable. Continuing request.", file=sys.stderr)
        return await operation

    details = {}
    token = None
    if category == "span":
        details.update(tool_calls=0, cache_hits=0, shared_calls=0)
        token = _counts.set(details)
    elif counts := _counts.get():
        key = {"hit": "cache_hits", "shared": "shared_calls"}.get(metadata["cache"], "tool_calls")
        counts[key] += 1
    status = "error"
    try:
        result = await operation
        failed = result.is_error if category == "tool" else result[1]
        status = "error" if failed else "success"
        if category == "tool":
            details["success"] = not failed
            if failed:
                details["error_category"] = "tool_error"
                with suppress(Exception):
                    message = result.content[0].text.lower()
                    for marker, category_name in (("github 404", "not_found"), ("rate limit", "rate_limit"),
                                                  ("timed out", "timeout"), ("validation error", "validation"),
                                                  ("database unavailable", "database_unavailable")):
                        if marker in message:
                            details["error_category"] = category_name
                            break
            with suppress(Exception):
                details["response_bytes"] = len(result.model_dump_json(exclude_none=True).encode())
        return result
    except asyncio.CancelledError:
        status = "cancelled"
        raise
    except Exception as exc:
        details["error_category"] = "timeout" if isinstance(exc, TimeoutError) else "exception"
        raise
    finally:
        if token is not None:
            _counts.reset(token)
        # Never pass application exceptions or tracebacks into the SDK.
        with suppress(Exception):
            span.update(metadata={**metadata, **details}, level="ERROR" if status == "error" else "DEFAULT",
                        status_message=status)
        with suppress(Exception):
            stack.close()


def request(kind):
    """Wrap an async DevPilot operation returning (answer, failed)."""
    def decorate(operation):
        @wraps(operation)
        async def wrapped(*args, **kwargs):
            return await _observe(operation(*args, **kwargs), "devpilot.request",
                                  "span", {"kind": kind})
        return wrapped
    return decorate


def _active_client():
    """Background work can run before a request or outlive its parent span."""
    client = _current.get()
    if client is not None:
        from opentelemetry.trace import get_current_span

        if get_current_span().is_recording():
            return client
    return None


def server_env():
    return _server_env.get() or {}


async def dispatch(session, name, args, server, **kwargs):
    # Inject inside the tool span so the remote parent is the MCP call.
    if server == "local" and name in {"semantic_search", "index_workspace"} and _active_client():
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
        carrier = {}
        TraceContextTextMapPropagator().inject(carrier)
        if "traceparent" in carrier:
            # MCP reserves the standard key for its own transport span.
            kwargs["meta"] = {"devpilot.local/traceparent": carrier["traceparent"]}
    return await session.call_tool(name, args, **kwargs)


async def tool_call(operation, server, name, cache="miss"):
    """Measure an actual MCP round trip within a traced request."""
    if _active_client() is None:
        return await operation
    label = "mcp." + name
    if label not in _TOOL_SPANS:
        label = "mcp.unknown"
    return await _observe(operation, label, "tool", {"server": server, "cache": cache, "round_trip": cache == "miss"})


def callbacks(provider, *, fallback=False):
    return [GenerationCallback(provider, fallback)] if _current.get() is not None else None


class GenerationCallback(AsyncCallbackHandler):
    """One generation per LangChain run ID, including separate retry attempts."""
    run_inline = True

    def __init__(self, provider, fallback):
        self.provider = provider
        self.fallback = fallback
        self.pending = {}

    async def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        client = _active_client()
        if client is None:
            return
        with suppress(Exception):
            params = kwargs.get("invocation_params") or {}
            model = (kwargs.get("metadata") or {}).get("ls_model_name") or params.get("model")
            if not isinstance(model, str) or not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?(?::[\w.-]+)?", model):
                model = "unknown"
            self.pending[run_id] = client.start_observation(
                name="llm.generate", as_type="generation", model=model,
                metadata={"provider": self.provider, "fallback": self.fallback},
            )

    def finish(self, run_id, status, usage=None):
        span = self.pending.pop(run_id, None)
        if span is None:
            return
        with suppress(Exception):
            span.update(status_message=status, level="DEFAULT" if status == "success" else "ERROR",
                        usage_details=usage)
        with suppress(Exception):
            span.end()

    async def on_llm_end(self, response, *, run_id, **kwargs):
        usage = {}
        with suppress(Exception):
            tokens = response.generations[0][0].message.usage_metadata or {}
            usage = {key: tokens[key + "_tokens"] for key in ("input", "output", "total")
                     if isinstance(tokens.get(key + "_tokens"), int)}
        self.finish(run_id, "success", usage or None)

    async def on_llm_error(self, error, *, run_id, **kwargs):
        status = "error"
        if getattr(error, "status_code", None) == 429:
            status = "rate_limited"
        elif isinstance(error, asyncio.CancelledError):
            status = "cancelled"
        elif isinstance(error, TimeoutError):
            status = "timeout"
        self.finish(run_id, status)


@contextmanager
def citation_check(attempt):
    """Only aggregate reason labels are exported. Never include raw responses."""
    client = _active_client()
    metrics = {"attempt": attempt}
    span = None
    if client:
        with suppress(Exception):
            span = client.start_observation(name="rag.citation_verify", as_type="span")
    try:
        yield metrics
    finally:
        if span is not None:
            with suppress(Exception):
                span.update(metadata=metrics, status_message="verified" if metrics.get("accepted") else "rejected")
            with suppress(Exception):
                span.end()
