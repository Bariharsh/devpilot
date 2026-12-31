"""Manage one incremental indexing task per local MCP connection."""
import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path

if __package__:
    from . import telemetry
else:
    import telemetry

URI_FILE = Path(__file__).resolve().parents[1] / ".devpilot" / "postgres.uri"
INTERVAL = 30


def relevant(question):
    """Leave explicit commands, greetings and action requests to the regular agent."""
    text = question.strip().lower()
    return (0 < len(text) <= 2000 and not text.startswith("/")
            and not re.fullmatch(r"(hi|hello|hey|thanks|thank you)[!. ]*", text)
            and not re.match(r"(?:(?:can|could|would) you )?(?:please )?"
                             r"(edit|update|modify|create|change|fix|refactor|write|replace|add|delete|remove|rename)\b",
                             text))


class AutoRag:
    def __init__(self, runtime, interactive):
        self.runtime = runtime
        self.interactive = interactive
        self.job = None
        self.last_chunks = None
        self.dirty = False

    async def _refresh(self):
        try:
            while True:
                self.dirty = False
                if not URI_FILE.exists():
                    self.runtime.log("↳ PostgreSQL offline. Using local MCP tools.")
                    return None
                result = await telemetry.tool_call(
                    telemetry.dispatch(self.runtime.session, "index_workspace", {}, "local"), "local", "index_workspace"
                )
                if result.is_error:
                    self.runtime.log(f"↳ Auto-index unavailable: {result.content[0].text}")
                    return result
                info = result.structured_content
                if info["chunks"] != self.last_chunks or info["updated"] or info["removed"]:
                    self.runtime.log(f"↳ Index ready: {info['chunks']} chunks, "
                                     f"{info['updated']} updated, {info['removed']} removed")
                self.last_chunks = info["chunks"]
                if not self.dirty:
                    return result
        except Exception as exc:
            # Optional retrieval must never bring down the interactive agent.
            self.runtime.log(f"↳ Auto-index unavailable ({type(exc).__name__}). Using MCP tools.")
            return None

    def start(self, changed=False):
        if self.job is None or self.job.done():
            self.job = asyncio.create_task(self._refresh())
        elif changed:
            self.dirty = True
        return self.job

    async def watch(self):
        while True:
            await self.start()
            await asyncio.sleep(INTERVAL)

    async def retrieve(self, question):
        try:
            job = self.start()
            if self.interactive:
                # Give a quick fingerprint check time to finish. Never wait for a full build.
                await asyncio.wait({job}, timeout=0.35)
                if not job.done():
                    self.runtime.log("↳ Indexing in background. Using local MCP tools.")
                    return []
            index = await job
            if index is None or index.is_error:
                return []
            result = await self.runtime.call_tool("semantic_search", {"query": question, "limit": 3})
            if result.is_error:
                self.runtime.log("↳ Semantic search unavailable. Using local MCP tools.")
                return []
            data = result.structured_content
            if data.get("stale_files_skipped"):
                self.start(changed=True)
            matches = data["matches"]
            self.runtime.log(f"↳ Automatic retrieval: {len(matches)} excerpts")
            return matches
        except Exception as exc:
            self.runtime.log(f"↳ Retrieval unavailable ({type(exc).__name__}). Using local MCP tools.")
            return []

    async def close(self):
        if self.job and not self.job.done():
            self.job.cancel()
            await asyncio.gather(self.job, return_exceptions=True)


@asynccontextmanager
async def automatic(runtime, interactive, enabled):
    if not enabled:
        yield
        return
    manager = runtime.auto_rag = AutoRag(runtime, interactive)
    watcher = asyncio.create_task(manager.watch()) if interactive else None
    try:
        yield
    finally:
        if watcher:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        await manager.close()
        runtime.auto_rag = None
