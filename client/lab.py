"""Inspect MCP resources, prompts and bidirectional requests without an agent."""
import argparse
import asyncio
import json
import os
import sys

if __package__:
    from .connection import connect, discover, progress
else:
    from connection import connect, discover, progress


async def run(args):
    async with connect(http=args.http, sampling=args.sample, elicitation=args.elicit) as (session, info):
        if args.read:
            return await session.read_resource(args.read)
        if args.prompt:
            return await session.get_prompt(args.prompt, args.arguments)
        if args.brief:
            owner, repo = args.brief.split("/")
            return await session.call_tool("repository_brief", {
                "owner": owner, "repo": repo, "interactive": args.elicit,
                "summarize": args.sample}, progress_callback=progress)
        return await discover(session, info)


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
