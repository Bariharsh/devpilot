"""Manage MCP sessions and isolated LangGraph history for each chat route."""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

if __package__:
    from .agent import ask
    from .connection import collect, connect, discover
    from .orchestrator import choose
    from .runtime import Runtime
else:
    from agent import ask
    from connection import collect, connect, discover
    from orchestrator import choose
    from runtime import Runtime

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


async def chat(session, tools, model, log, provider, thread_id, *, authenticated=False, issue_handler=None, github_env=None):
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
        print("Router · /github or /local to switch · /where to show the active server")
    async with memory(bool(thread_id)) as saver, AsyncExitStack() as stack:
        db = saver.conn if thread_id and session is not None else None
        if db:
            await db.execute("CREATE TABLE IF NOT EXISTS active_repos (thread TEXT PRIMARY KEY, repo TEXT)")
            if not local and not session.repo:
                rows = await db.execute_fetchall("SELECT repo FROM active_repos WHERE thread=?", (key,))
                if rows:
                    session.repo = rows[0][0]

        async def open_github():
            log("→ initialize GitHub MCP")
            remote, info = await stack.enter_async_context(connect(env=github_env or {"GITHUB_TOKEN": ""}))
            client = Runtime(remote, log, session.stats)
            remote_tools = await collect(remote.list_tools, "tools")
            client.catalog = await discover(remote, info)
            client.catalog["tools"] = [t.name for t in remote_tools]
            if db:
                saved = await db.execute_fetchall("SELECT repo FROM active_repos WHERE thread=?", (keys["github"],))
                if saved:
                    client.repo = saved[0][0]
            log(f"← {info.server_info.name} · {len(remote_tools)} tools")
            sessions["github"] = (client, remote_tools)

        async def approve_remote_issue(draft):
            try:
                return await issue_handler(draft)
            finally:
                sessions["github"][0].cache.clear()

        while True:
            try:
                question = (await asyncio.to_thread(input, "You> ")).strip() if local else input("You> ").strip()
            except EOFError:
                break
            if question in {"/exit", "/quit"}:
                break
            if not question:
                continue
            if question == "/clear":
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
            if question == "/where":
                print(f"Active MCP server: {active}")
                continue
            target, task = choose(question, active) if local else (active, question)
            if target not in sessions:
                try:
                    await open_github()
                except Exception as exc:
                    print(f"GitHub MCP unavailable ({type(exc).__name__}). Local chat is still available.")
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
            if db and active == "github" and current.repo:
                await db.execute("INSERT OR REPLACE INTO active_repos VALUES (?, ?)",
                                 (keys[active], current.repo))
                await db.commit()
            if current is not None:
                current.report()
            print("Error>" if failed else "DevPilot>", answer)
    return None, False
