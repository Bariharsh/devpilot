"""Inspect MCP resources, prompts and bidirectional requests without an agent."""
import argparse
import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def transport(http):
    if http:
        headers = {"Authorization": "Bearer " + os.environ["DEVPILOT_MCP_TOKEN"]}
        async with httpx2.AsyncClient(headers=headers, trust_env=False, timeout=90) as client:
            async with streamable_http_client("http://127.0.0.1:8765/mcp", http_client=client) as streams:
                yield streams
    else:
        server = StdioServerParameters(command=sys.executable, cwd=ROOT,
            args=["-m", "servers.github_server.server"], env={"GITHUB_TOKEN": ""})
        async with stdio_client(server) as streams:
            yield streams


async def progress(current, total, message):
    end = f"{total:g}" if total is not None else "?"
    print(f"[{current:g}/{end}] {message}", file=sys.stderr)



async def elicit(context, params):
    if not sys.stdin.isatty() or getattr(params, "mode", "form") != "form":
        return types.ElicitResult(action="decline")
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


async def run(args):
    async with transport(args.http) as streams:
        async with ClientSession(*streams,
                                 sampling_callback=sample if args.sample else None,
                                 elicitation_callback=elicit if args.elicit else None) as session:
            info = await session.initialize()
            caps = info.capabilities
            if args.read:
                return await session.read_resource(args.read)
            if args.prompt:
                return await session.get_prompt(args.prompt, args.arguments)
            if args.brief:
                owner, repo = args.brief.split("/")
                return await session.call_tool("repository_brief", {
                    "owner": owner, "repo": repo, "interactive": args.elicit,
                    "summarize": args.sample}, progress_callback=progress)
            return {
                "protocol": info.protocol_version,
                "capabilities": caps.model_dump(exclude_none=True, by_alias=True),
                "resources": [str(r.uri) for r in (await session.list_resources()).resources] if caps.resources else [],
                "templates": [t.uri_template for t in (await session.list_resource_templates()).resource_templates]
                             if caps.resources else [],
                "prompts": [p.name for p in (await session.list_prompts()).prompts] if caps.prompts else [],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true", help="Use the local HTTP server on port 8765")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--read", metavar="URI")
    mode.add_argument("--prompt", metavar="NAME")
    mode.add_argument("--brief", metavar="OWNER/REPO")
    parser.add_argument("--arguments", type=json.loads, default={})
    parser.add_argument("--sample", action="store_true", help="Offer to summarize commit titles via Groq")
    parser.add_argument("--elicit", action="store_true", help="Ask for the brief's focus")
    args = parser.parse_args()
    if args.http and not os.getenv("DEVPILOT_MCP_TOKEN"):
        parser.error("Export DEVPILOT_MCP_TOKEN in this terminal.")
    if (args.sample or args.elicit) and not args.brief:
        parser.error("--sample and --elicit require --brief.")
    if args.brief and args.brief.count("/") != 1:
        parser.error("Use --brief OWNER/REPO.")
    if not isinstance(args.arguments, dict) or (args.arguments and not args.prompt):
        parser.error("Use --arguments with a JSON object and --prompt.")
    args.arguments = {k: str(v) for k, v in args.arguments.items()}
    try:
        result = asyncio.run(run(args))
    except Exception as exc:
        while isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        parser.exit(1, f"MCP request failed: {exc}\n")
    if isinstance(result, dict):
        data = result
    elif getattr(result, "structured_content", None) is not None:
        data = result.structured_content
    else:
        data = result.model_dump(exclude_none=True, by_alias=True, mode="json")
    print(json.dumps(data, indent=2, ensure_ascii=False))
    return int(bool(getattr(result, "is_error", False)))


if __name__ == "__main__":
    sys.exit(main())
