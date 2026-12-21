"""A minimal MCP host for discovering and calling DevPilot tools."""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run(tool=None, arguments=None, *, trace=False, schema=False, question=None, model=None, provider="groq"):
    def log(message):
        if trace:
            print(message, file=sys.stderr)

    server = StdioServerParameters(
        command=sys.executable, args=["-m", "servers.github_server.server"],
        cwd=Path(__file__).resolve().parents[1],
        env={"GITHUB_TOKEN": "" if question else os.getenv("GITHUB_TOKEN", "")},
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
                if question:
                    if __package__:
                        from .agent import ask
                    else:
                        from agent import ask
                    return await ask(session, tools, question, model, log, provider=provider)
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
    parser.add_argument("--trace", action="store_true", help="Show MCP steps on stderr")
    parser.add_argument("--schema", action="store_true", help="Show a tool's input schema without running it")
    parser.add_argument("--ask", help="Ask about public GitHub data using Groq by default")
    parser.add_argument("--provider", choices=["groq", "ollama"], default="groq",
                        help="Groq sends questions and tool results to the cloud. Ollama runs locally.")
    parser.add_argument("--model", help="Override the selected provider's default model")
    parser.add_argument("tool", nargs="?")
    parser.add_argument("arguments", nargs="?", type=json.loads, default=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.ask is not None and (args.tool or args.schema or not args.ask.strip()):
        parser.error("Use --ask with a non-empty question and no positional tool or --schema.")
    if args.schema and (not args.tool or hasattr(args, "arguments")):
        parser.error("Use --schema TOOL without arguments.")
    arguments = getattr(args, "arguments", {})
    if not isinstance(arguments, dict):
        parser.error("Arguments must be a JSON object.")
    output, failed = asyncio.run(run(args.tool, arguments, trace=args.trace, schema=args.schema,
                                     question=args.ask, model=args.model, provider=args.provider))
    print(output if args.ask else json.dumps(output, indent=2, ensure_ascii=False))
    sys.exit(int(failed))
