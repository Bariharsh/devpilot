"""A minimal MCP host for discovering and calling DevPilot tools."""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


ROOT = Path(__file__).resolve().parents[1]


def github_token():
    return (os.getenv("GITHUB_TOKEN") or dotenv_values(ROOT / ".env").get("GITHUB_TOKEN") or "").strip()


def approve_issue(arguments):
    draft = {"body": "", **arguments}
    if set(draft) != {"owner", "repo", "title", "body"} or not all(
        isinstance(v, str) and (k == "body" or v.strip()) for k, v in draft.items()
    ):
        return None
    print("Review the issue that will be posted on GitHub", file=sys.stderr)
    print(json.dumps(draft, indent=2), file=sys.stderr)
    try:
        if sys.stdin.isatty() and input("Type CREATE to post this issue: ") == "CREATE":
            return json.dumps(draft)
    except EOFError:
        pass
    return None


async def run(tool=None, arguments=None, *, trace=False, schema=False, question=None, model=None, provider="groq",
              interactive=False, thread_id=None, authenticated=False):
    def log(message):
        if trace:
            print(message, file=sys.stderr)

    agent_mode = question is not None or interactive
    token = github_token() if authenticated else ""
    if authenticated and not token:
        return "Set GITHUB_TOKEN in devpilot/.env or the environment.", True
    env = {"GITHUB_TOKEN": token}
    if tool == "create_issue" and not schema and not agent_mode:
        if not token:
            return "Issue creation requires --authenticated.", True
        approval = approve_issue(arguments or {})
        if not approval:
            return "Issue cancelled. Provide owner, repo, title and optional body, then confirm in a terminal.", True
        env["DEVPILOT_APPROVED_ISSUE"] = approval
    if authenticated and agent_mode:
        print(f"Authenticated GitHub data may be sent to {provider}.", file=sys.stderr)

    async def post_issue(draft):
        # Each approved draft gets its own short-lived server and one-use approval.
        return await run("create_issue", draft, trace=trace, authenticated=True)

    issue_handler = post_issue if authenticated and agent_mode else None
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "servers.github_server.server"],
        cwd=ROOT,
        env=env,
    )
    async with stdio_client(server) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            log("→ initialize")
            info = await session.initialize()
            log(f"← {info.server_info.name} (protocol {info.protocol_version})")
            log("→ notifications/initialized (sent by the SDK)")

            # In trace mode, discover tools explicitly before calling one.
            if not tool or trace or schema:
                log("→ tools/list")
                tools = (await session.list_tools()).tools
                available = {t.name: t for t in tools}
                log(f"← {', '.join(available)}")
                if interactive:
                    if __package__:
                        from .chat import chat
                    else:
                        from chat import chat
                    return await chat(session, tools, model, log, provider, thread_id, authenticated=authenticated,
                                      issue_handler=issue_handler)
                if question:
                    if __package__:
                        from .agent import ask
                    else:
                        from agent import ask
                    return await ask(session, tools, question, model, log, provider=provider,
                                     issue_handler=issue_handler)
                if not tool:
                    return {t.name: t.description for t in tools}, False
                if tool not in available:
                    return {"error": "Unknown tool", "available": list(available)}, True
                if schema:
                    return available[tool].input_schema, False

            log(f"→ tools/call {tool}")
            result = await session.call_tool(tool, arguments or {})
            log("← tool error" if result.is_error else "← tool succeeded")
            data = result.structured_content
            if data is None:
                data = [block.text for block in result.content if block.type == "text"]
            return data, result.is_error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authenticated", action="store_true",
                        help="Use GITHUB_TOKEN. In agent mode private results go to the selected model.")
    parser.add_argument("--trace", action="store_true", help="Show MCP steps on stderr")
    parser.add_argument("--schema", action="store_true", help="Show a tool's input schema without running it")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chat", action="store_true", help="Interactive chat, temporary by default")
    parser.add_argument("--thread-id", help="Save or resume a named chat in local SQLite")
    mode.add_argument("--ask", help="Ask about public GitHub data using Groq by default")
    parser.add_argument("--provider", choices=["groq", "ollama"], default="groq",
                        help="Groq sends questions and tool results to the cloud. Ollama runs locally.")
    parser.add_argument("--model", help="Override the selected provider's default model")
    parser.add_argument("tool", nargs="?")
    parser.add_argument("arguments", nargs="?", type=json.loads, default=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.chat and (args.tool or args.schema):
        parser.error("--chat cannot be combined with a tool or --schema.")
    if args.thread_id is not None and (not args.chat or not args.thread_id.strip()):
        parser.error("--thread-id requires --chat and a nonempty name.")
    if args.ask is not None and (args.tool or args.schema or not args.ask.strip()):
        parser.error("Use --ask with a non-empty question and no positional tool or --schema.")
    if args.schema and (not args.tool or hasattr(args, "arguments")):
        parser.error("Use --schema TOOL without arguments.")
    arguments = getattr(args, "arguments", {})
    if not isinstance(arguments, dict):
        parser.error("Arguments must be a JSON object.")
    output, failed = asyncio.run(run(args.tool, arguments, trace=args.trace, schema=args.schema,
                                     question=args.ask, model=args.model, provider=args.provider,
                                     interactive=args.chat, thread_id=args.thread_id,
                                     authenticated=args.authenticated))
    if not args.chat or failed:
        print(output if args.ask or isinstance(output, str) else json.dumps(output, indent=2, ensure_ascii=False))
    sys.exit(int(failed))
