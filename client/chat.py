"""Hold one MCP session open across prompts and select a LangGraph checkpointer."""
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
    if authenticated:
        key = "authenticated:" + key
    label = f"saved thread {thread_id}" if thread_id else "temporary chat"
    print(f"DevPilot · {provider} · {label} · /clear or /exit")
    async with memory(bool(thread_id)) as saver:
        while True:
            try:
                question = input("You> ").strip()
            except EOFError:
                break
            if question in {"/exit", "/quit"}:
                break
            if not question:
                continue
            if question == "/clear":
                await saver.adelete_thread(key)
                print("Conversation cleared.")
                continue
            answer, failed = await ask(
                session, tools, question, model, log, provider=provider,
                checkpointer=saver, thread_id=key, issue_handler=issue_handler,
            )
            print("Error>" if failed else "DevPilot>", answer)
    return None, False
