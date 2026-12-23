"""Manage MCP sessions and isolated LangGraph history for each chat route."""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

if __package__:
    from . import supervisor, workflows
    from .jobs import Jobs
    from .discovery import Discovery
    from .agent import ask
    from .runtime import mentioned_repo, valid_repo
    from .orchestrator import choose, needs_repository, separate_tasks
else:
    import supervisor, workflows
    from jobs import Jobs
    from discovery import Discovery
    from agent import ask
    from runtime import mentioned_repo, valid_repo
    from orchestrator import choose, needs_repository, separate_tasks

DATABASE = Path(__file__).resolve().parents[1] / ".devpilot" / "chat.sqlite"


@asynccontextmanager
async def memory(persistent):
    if not persistent:
        yield InMemorySaver()
        return
    DATABASE.parent.mkdir(mode=0o700, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(DATABASE)) as saver:
        await saver.setup()
        yield saver


async def chat(session, tools, model, log, provider, thread_id, *, authenticated=False, issue_handler=None, github_env=None, mcp_config=None):
    key = f"{provider}:{thread_id or 'temporary'}"
    local = session is not None and session.workspace is not None
    if local:
        from hashlib import sha256
        workspace_id = sha256(str(session.workspace).encode()).hexdigest()
        key = f"local:{workspace_id}:{key}"
    if authenticated:
        key = "authenticated:" + key
    label = f"saved thread {thread_id}" if thread_id else "temporary chat"
    commands = "/index /semantic QUERY /rag QUESTION /tree /deps /find NAME /locate WORDS /onboard" if local else "/repo /overview /brief /refresh"
    print(f"DevPilot · {provider} · {label} · {commands} /clear /exit")
    active = "local" if local else "github"
    sessions = {active: (session, tools)}
    keys = {active: key}
    if local:
        keys["github"] = "github:" + key
        print("Workflows · /plan /do /fix /test /impact /memory /provider /background /tasks")
        print("Router · /github /local /where · /team OWNER/REPO TASK · /servers")
    async with memory(bool(thread_id)) as saver, AsyncExitStack() as stack:
        jobs = Jobs()
        stack.push_async_callback(jobs.close)
        try:
            discovery = Discovery(stack, mcp_config)
        except (ValueError, OSError):
            return "Invalid --mcp-config. Check the trusted JSON file and server names.", True
        db = saver.conn if thread_id and session is not None else None
        if db:
            await db.execute("CREATE TABLE IF NOT EXISTS active_repos (thread TEXT PRIMARY KEY, repo TEXT)")
            if not local and not session.repo:
                rows = await db.execute_fetchall("SELECT repo FROM active_repos WHERE thread=?", (key,))
                if rows:
                    session.repo = rows[0][0]

        async def open_github():
            client, remote_tools = await stack.enter_async_context(
                supervisor.github_session(github_env, log, session.stats))
            sessions["github"] = (client, remote_tools)

        async def remember_repo(client):
            if db and not local and client.repo:
                await db.execute("INSERT OR REPLACE INTO active_repos VALUES (?, ?)",
                                 (keys["github"], client.repo))
                await db.commit()

        async def approve_remote_issue(draft):
            try:
                return await issue_handler(draft)
            finally:
                sessions["github"][0].cache.clear()

        pending = None
        while True:
            try:
                question = pending or ((await asyncio.to_thread(input, "You> ")).strip() if local or jobs.tasks else input("You> ").strip())
                pending = None
                if local and (parts := separate_tasks(question)):
                    question, pending = parts
            except EOFError:
                break
            if question in {"/exit", "/quit"}:
                await jobs.close()
                break
            if not question:
                continue
            if question.startswith("/provider"):
                parts = question.split()
                if len(parts) == 1:
                    print(f"{provider} · {model or 'default'}")
                elif len(parts) in (2, 3) and parts[1] in ("groq", "ollama"):
                    new = parts[1]
                    model = parts[2] if len(parts) == 3 else "auto"
                    if provider != new:
                        keys = {name: value.replace(provider + ":", new + ":", 1)
                                for name, value in keys.items()}
                    provider = new
                    print(f"Provider switched to {provider} · {model}. Selected excerpts may be sent to this model.")
                else:
                    print("Use /provider groq|ollama [MODEL]")
                continue
            if question == "/clear":
                await jobs.close()
                for thread in keys.values():
                    await saver.adelete_thread(thread)
                for client, _ in sessions.values():
                    if client is not None:
                        client.repo = None
                        client.cache.clear()
                if db:
                    await db.execute("DELETE FROM active_repos WHERE thread=?", (keys["github"],))
                    await db.commit()
                print("Conversation cleared.")
                continue
            if session and question.split()[0] in {"/background", "/tasks", "/status", "/cancel", "/results"}:
                print(await jobs.command(question, *sessions[active], model, log, provider))
                continue
            if local and workflows.handles(question):
                answer, failed = await workflows.Workflow(session, tools, provider, model, log, github_env).run(question)
                print("Error>" if failed else "DevPilot>", answer)
                continue
            if question == "/servers" or question.split()[0] == "/mcp":
                try:
                    print(await discovery.command(question, sessions))
                except Exception as exc:
                    print(f"Additional MCP server request failed ({type(exc).__name__}).")
                continue
            if question == "/where":
                print(f"Active MCP server: {active}")
                continue
            team = local and supervisor.requested(question)
            target, task = choose(question, active) if local else (active, question)
            if (team or target == "github") and "github" not in sessions:
                try:
                    await open_github()
                except Exception as exc:
                    print(f"GitHub MCP unavailable ({type(exc).__name__}). Local chat is still available.")
                    continue
            if team or target == "github":
                github = sessions["github"][0]
                if (github and not github.repo and (team or needs_repository(task))
                        and not mentioned_repo(question if team else task)):
                    try:
                        choice = (await asyncio.to_thread(
                            input, "Missing GitHub owner and repository. Enter OWNER/REPO (blank skips GitHub)> "
                        )).strip()
                    except EOFError:
                        choice = ""
                    if not valid_repo(choice):
                        print("GitHub skipped. Use /repo OWNER/REPO to select a repository.")
                        continue
                    github.repo = choice
            if team:
                remote = sessions["github"][0]
                try:
                    plan = supervisor.plan_for(question, remote.repo)
                except ValueError as exc:
                    print("Error>", exc)
                    continue
                session.reset_metrics()
                remote.reset_metrics()
                answer, failed = await supervisor.run_team(
                    plan, session, remote, log, approve_remote_issue if issue_handler else None,
                    provider=provider, model=model)
                if not failed:
                    remote.repo = plan.repo
                    await remember_repo(remote)
                session.report()
                remote.report()
                print("Error>" if failed else "DevPilot>", answer)
                continue
            if target != active or not task:
                print(f"Active MCP server: {target}")
            active = target
            if not task:
                continue
            current, available = sessions[active]
            log(f"↳ MCP route: {active}")
            if current is not None:
                current.reset_metrics()
            answer, failed = await ask(
                current, available, task, model, log, provider=provider,
                checkpointer=saver, thread_id=keys[active],
                issue_handler=approve_remote_issue if active == "github" and issue_handler else None,
            )
            if active == "github" and current is not None:
                await remember_repo(current)
            if current is not None:
                current.report()
            print("Error>" if failed else "DevPilot>", answer)
    return None, False
