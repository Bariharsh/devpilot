"""Hold one MCP session open across prompts and select a LangGraph checkpointer."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

if __package__:
    from .agent import ask
else:
    from agent import ask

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


async def chat(session, tools, model, log, provider, thread_id, *, authenticated=False, issue_handler=None):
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
    async with memory(bool(thread_id)) as saver:
        db = saver.conn if thread_id and session is not None and not local else None
        if db:
            await db.execute("CREATE TABLE IF NOT EXISTS active_repos (thread TEXT PRIMARY KEY, repo TEXT)")
            rows = await db.execute_fetchall("SELECT repo FROM active_repos WHERE thread=?", (key,))
            if rows and not session.repo:
                session.repo = rows[0][0]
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
                await saver.adelete_thread(key)
                if session is not None:
                    session.repo = None
                    session.cache.clear()
                if db:
                    await db.execute("DELETE FROM active_repos WHERE thread=?", (key,))
                    await db.commit()
                print("Conversation cleared.")
                continue
            if session is not None:
                session.reset_metrics()
            answer, failed = await ask(
                session, tools, question, model, log, provider=provider,
                checkpointer=saver, thread_id=key, issue_handler=issue_handler,
            )
            if db and session.repo:
                await db.execute("INSERT OR REPLACE INTO active_repos VALUES (?, ?)", (key, session.repo))
                await db.commit()
            if session is not None:
                session.report()
            print("Error>" if failed else "DevPilot>", answer)
    return None, False
