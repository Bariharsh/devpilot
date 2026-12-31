"""An MCP host for discovering and calling DevPilot tools."""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

if __package__:
    from . import supervisor, workflows, telemetry
    from .auto_rag import automatic
    from .connection import collect, connect, discover
    from .runtime import Runtime, valid_repo
else:
    import supervisor, workflows, telemetry
    from auto_rag import automatic
    from connection import collect, connect, discover
    from runtime import Runtime, valid_repo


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
        if sys.stdin.isatty() and input("Type create to post or press Enter to cancel: ").strip().casefold() == "create":
            return json.dumps(draft)
    except EOFError:
        pass
    return None


async def run(tool=None, arguments=None, *, trace=False, schema=False, question=None, model=None, provider=None,
              interactive=False, thread_id=None, authenticated=False, http=False, stats=False,
              catalog=False, read=None, prompt=None, overview=None, repo=None, workspace=None, auto_rag=True, mcp_config=None):
    def log(message):
        if trace:
            print(message, file=sys.stderr)

    flow = workspace is not None and question and workflows.handles(question)
    team = workspace is not None and question and supervisor.requested(question)
    if workspace is not None:
        if http or (authenticated and not interactive and not team and not flow) or overview or repo or tool in {"create_issue", "repository_brief"}:
            return "Use --workspace --chat for authenticated GitHub switching. Remove HTTP and standalone GitHub options.", True
        workspace = Path(workspace).expanduser().resolve()
        if not workspace.is_dir() or workspace in (Path("/"), Path.home()):
            return "Select an existing project directory, not root or home.", True
        if question or interactive:
            destination = "Groq (cloud)" if provider == "groq" else "Ollama"
            print(f"Local workspace: {workspace}. Matching source may be sent to {destination}.", file=sys.stderr)
    provider = provider or ("ollama" if workspace else "groq")
    if http and authenticated:
        return "Use stdio for authenticated GitHub access.", True
    if http and not os.getenv("DEVPILOT_MCP_TOKEN"):
        return "Export DEVPILOT_MCP_TOKEN and start the local HTTP server.", True
    if (overview and not valid_repo(overview)) or (repo and not valid_repo(repo)):
        return "Expected OWNER/REPO.", True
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
            return "Issue cancelled. Nothing was posted.", True
        env["DEVPILOT_APPROVED_ISSUE"] = approval
    if authenticated and agent_mode:
        print(f"Authenticated GitHub data may be sent to {provider}.", file=sys.stderr)

    async def post_issue(draft):
        # Each approved draft gets its own short-lived server and one-use approval.
        try:
            return await run("create_issue", draft, trace=trace, authenticated=True)
        finally:
            runtime.cache.clear()

    issue_handler = post_issue if authenticated and agent_mode else None
    log("→ initialize")
    sampling = tool == "repository_brief" and bool((arguments or {}).get("summarize"))
    async with connect(http=http, env=env, sampling=sampling, workspace=workspace) as (session, info):
        log(f"← {info.server_info.name} (protocol {info.protocol_version})")
        log("→ notifications/initialized (sent by the SDK)")
        runtime = Runtime(session, log, stats or trace)
        runtime.repo = repo
        runtime.workspace = workspace
        try:
            if read:
                result = await session.read_resource(read)
                return [c.text for c in result.contents], False
            if prompt:
                values = {k: str(v) for k, v in (arguments or {}).items()}
                result = await session.get_prompt(prompt, values)
                return [m.content.text for m in result.messages], False
            if overview:
                runtime.repo = overview
                return await runtime.overview()
            if not tool or trace or schema:
                log("→ tools/list")
                tools = await collect(session.list_tools, "tools") if info.capabilities.tools else []
                available = {t.name: t for t in tools}
                log(f"← {', '.join(available)}")
                if catalog or agent_mode:
                    runtime.catalog = await discover(session, info)
                    runtime.catalog["tools"] = list(available)
                    if catalog:
                        return runtime.catalog, False
                enabled = bool(workspace and auto_rag and agent_mode and
                               {"index_workspace", "semantic_search"} <= available.keys())
                if enabled and interactive:
                    if (ROOT / ".devpilot" / "postgres.uri").exists():
                        print("Auto RAG enabled. Index data persists locally. Use --no-auto-rag to disable.",
                              file=sys.stderr)
                    else:
                        print("Using local tools. Start uv run scripts/postgres.py from DevPilot "
                              "to enable automatic retrieval.", file=sys.stderr)
                async with automatic(runtime, interactive, enabled):
                    if interactive:
                        if __package__:
                            from .chat import chat
                        else:
                            from chat import chat
                        return await chat(runtime, tools, model, log, provider, thread_id,
                                          authenticated=authenticated, issue_handler=issue_handler,
                                          github_env=env if workspace else None, mcp_config=mcp_config)
                    if flow:
                        return await workflows.Workflow(runtime, tools, provider, model, log, env).run(question)
                    if team:
                        try:
                            plan = supervisor.plan_for(question)
                        except ValueError as exc:
                            return str(exc), True
                        async with supervisor.github_session(env, log, stats or trace) as (remote, _):
                            result = await supervisor.run_team(plan, runtime, remote, log, issue_handler,
                                                               provider=provider, model=model)
                            remote.report()
                            return result
                    if question:
                        if __package__:
                            from .agent import ask
                        else:
                            from agent import ask
                        return await ask(runtime, tools, question, model, log, provider=provider,
                                         issue_handler=issue_handler)
                if not tool:
                    return {t.name: t.description for t in tools}, False
                if tool not in available:
                    return {"error": "Unknown tool", "available": list(available)}, True
                if schema:
                    return available[tool].input_schema, False

            result = await runtime.call_tool(tool, arguments or {})
            data = result.structured_content
            if data is None:
                data = [block.text for block in result.content if block.type == "text"]
            return data, result.is_error
        finally:
            if not interactive:
                runtime.report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, metavar="DIR",
                        help="Select the local codebase server. Defaults to Ollama for questions.")
    parser.add_argument("--mcp-config", type=Path, help="Trusted JSON file for additional stdio servers in chat.")
    parser.add_argument("--no-auto-rag", action="store_true",
                        help="Disable automatic local indexing and retrieval. Manual commands remain available.")
    parser.add_argument("--authenticated", action="store_true",
                        help="Use GITHUB_TOKEN. In agent mode private results go to the selected model.")
    parser.add_argument("--langfuse", action="store_true",
                        help="Send request and MCP tool timings, labels and status to Langfuse")
    parser.add_argument("--trace", action="store_true", help="Show MCP steps on stderr")
    parser.add_argument("--schema", action="store_true", help="Show a tool's input schema without running it")
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument("--sample", action="store_true", help="With --brief, preview and approve Groq sampling")
    parser.add_argument("--http", action="store_true", help="Use the local public-read HTTP server")
    parser.add_argument("--stats", action="store_true", help="Show timing, usage and cache hits")
    parser.add_argument("--repo", help="Set active OWNER/REPO for chat or a question")
    mode.add_argument("--catalog", action="store_true", help="Discover capabilities, tools, prompts and resources")
    mode.add_argument("--read", metavar="URI")
    mode.add_argument("--prompt", metavar="NAME")
    parser.add_argument("--arguments", type=json.loads, dest="prompt_args")
    mode.add_argument("--overview", metavar="OWNER/REPO", help="Fetch four GitHub reads in parallel")
    mode.add_argument("--brief", metavar="OWNER/REPO", help="Interactive repository brief")
    mode.add_argument("--chat", action="store_true", help="Interactive chat, temporary by default")
    parser.add_argument("--thread-id", help="Save or resume a named chat in local SQLite")
    mode.add_argument("--ask", help="Ask about GitHub or the selected local workspace")
    parser.add_argument("--provider", choices=["groq", "ollama"],
                        help="Groq sends questions and tool results to the cloud. Ollama runs locally.")
    parser.add_argument("--model", help="Model ID or auto for lightweight Groq queries")
    parser.add_argument("tool", nargs="?")
    parser.add_argument("arguments", nargs="?", type=json.loads, default=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.catalog or args.read or args.prompt or args.overview or args.brief) and (args.tool or args.schema):
        parser.error("Choose a single command.")
    if args.repo and not (args.chat or args.ask):
        parser.error("--repo requires --chat or --ask.")
    if args.prompt_args is not None and (not args.prompt or not isinstance(args.prompt_args, dict)):
        parser.error("Use --arguments with --prompt and a JSON object.")
    if args.mcp_config and not args.chat:
        parser.error("--mcp-config requires --chat.")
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
    if args.sample and (not args.brief or args.provider == "ollama"):
        parser.error("--sample requires --brief and Groq.")
    if args.brief:
        if not valid_repo(args.brief):
            parser.error("Expected --brief OWNER/REPO.")
        owner, repo = args.brief.split("/")
        args.tool = "repository_brief"
        arguments = {"owner": owner, "repo": repo, "interactive": sys.stdin.isatty(), "summarize": args.sample}
    try:
        with telemetry.tracing(args.langfuse, ROOT / ".env"):
            output, failed = asyncio.run(run(
                args.tool, args.prompt_args or arguments, trace=args.trace, schema=args.schema,
                question=args.ask, model=args.model, provider=args.provider, interactive=args.chat,
                thread_id=args.thread_id, authenticated=args.authenticated, http=args.http,
                stats=args.stats, catalog=args.catalog, read=args.read, prompt=args.prompt,
                overview=args.overview, repo=args.repo, workspace=args.workspace, auto_rag=not args.no_auto_rag,
                mcp_config=args.mcp_config))
    except (ExceptionGroup, OSError) as exc:
        while isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        parser.exit(1, f"MCP request failed: {exc}\n")
    if not args.chat or failed:
        print(output if args.ask or isinstance(output, str) else json.dumps(output, indent=2, ensure_ascii=False))
    sys.exit(int(failed))
