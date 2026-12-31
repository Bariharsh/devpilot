"""Shared session lifetime and optional MCP callbacks for the CLI and lab."""
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

if __package__:
    from . import telemetry
else:
    import telemetry

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def transport(http, env, workspace=None, terminal=False):
    if http:
        headers = {"Authorization": "Bearer " + os.environ["DEVPILOT_MCP_TOKEN"]}
        async with httpx2.AsyncClient(headers=headers, trust_env=False, timeout=90) as client:
            async with streamable_http_client("http://127.0.0.1:8765/mcp", http_client=client) as streams:
                yield streams
    else:
        module = "servers.github_server.server"
        if workspace:
            module = "servers.terminal_server.server" if terminal else "servers.codebase_server.server"
            env = {"DEVPILOT_WORKSPACE": str(workspace),
                   "DEVPILOT_RAG": os.getenv("DEVPILOT_RAG", "auto")}
            if not terminal:
                env.update(telemetry.server_env())
        server = StdioServerParameters(command=sys.executable, cwd=ROOT,
            args=["-m", module], env=env)
        async with stdio_client(server) as streams:
            yield streams


async def progress(current, total, message):
    end = f"{total:g}" if total is not None else "?"
    print(f"[{current:g}/{end}] {message}", file=sys.stderr)


async def elicit(context, params):
    if not sys.stdin.isatty() or getattr(params, "mode", "form") != "form":
        return types.ElicitResult(action="decline")
    schema = params.requested_schema
    if "run_command" in schema.get("properties", {}):
        print(params.message, file=sys.stderr)
        try:
            confirmed = input("Type RUN to execute, or Enter to cancel> ").strip()
        except EOFError:
            confirmed = ""
        if confirmed.casefold() != "run":
            return types.ElicitResult(action="cancel")
        return types.ElicitResult(action="accept", content={"run_command": True})
    if "apply_change" in schema.get("properties", {}):
        # Escape terminal control characters while retaining the diff line layout.
        preview = "".join(c if c == "\n" or c.isprintable() else ascii(c) for c in params.message)
        print(preview, file=sys.stderr)
        try:
            confirmed = input("Type APPLY to write this change, or Enter to cancel> ").strip()
        except EOFError:
            confirmed = ""
        if confirmed.casefold() != "apply":
            return types.ElicitResult(action="cancel")
        return types.ElicitResult(action="accept", content={"apply_change": True})
    print(json.dumps(params.message), file=sys.stderr)
    value = input("Focus (blank cancels)> ").strip()
    if not value:
        return types.ElicitResult(action="cancel")
    return types.ElicitResult(action="accept", content={"focus": value[:200]})


async def sample(context, params):
    from dotenv import dotenv_values
    from groq import AsyncGroq, GroqError

    key = os.getenv("GROQ_API_KEY") or dotenv_values(ROOT / ".env").get("GROQ_API_KEY")
    if not key or not sys.stdin.isatty():
        return types.ErrorData(code=-32600, message="Sampling requires Groq credentials and a terminal.")
    content = params.messages[0].content
    if not isinstance(content, types.TextContent):
        return types.ErrorData(code=-32600, message="Expected text.")
    print(json.dumps(content.text), file=sys.stderr)
    if input("Send this text to Groq? Type yes> ").strip().lower() != "yes":
        return types.ErrorData(code=-32600, message="Sampling declined.")
    model = "openai/gpt-oss-120b"
    try:
        async with AsyncGroq(api_key=key, timeout=60) as client:
            result = await client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": content.text}],
                max_completion_tokens=min(512, params.max_tokens))
    except GroqError:
        return types.ErrorData(code=-32603, message="Groq sampling failed.")
    return types.CreateMessageResult(role="assistant", model=model,
        content=types.TextContent(type="text", text=result.choices[0].message.content or ""))


@asynccontextmanager
async def connect(*, http=False, env=None, sampling=False, elicitation=True, workspace=None, terminal=False):
    async with transport(http, env or {"GITHUB_TOKEN": ""}, workspace, terminal) as streams:
        async with ClientSession(*streams,
                                 sampling_callback=sample if sampling else None,
                                 elicitation_callback=elicit if elicitation else None) as session:
            info = await session.initialize()
            yield session, info


async def collect(method, field):
    items = []
    seen = set()
    params = None
    while True:
        page = await method(params=params)
        items.extend(getattr(page, field))
        cursor = page.next_cursor
        if not cursor:
            return items
        if cursor in seen:
            raise ValueError("MCP server repeated a discovery cursor.")
        seen.add(cursor)
        params = types.PaginatedRequestParams(cursor=cursor)


async def discover(session, info):
    caps = info.capabilities
    resources, templates, prompts = [], [], []
    if caps.resources:
        resources = await collect(session.list_resources, "resources")
        templates = await collect(session.list_resource_templates, "resource_templates")
    if caps.prompts:
        prompts = await collect(session.list_prompts, "prompts")
    return {
        "protocol": info.protocol_version,
        "capabilities": caps.model_dump(exclude_none=True, by_alias=True),
        "resources": [str(r.uri) for r in resources],
        "templates": [t.uri_template for t in templates],
        "prompts": [p.name for p in prompts],
    }
