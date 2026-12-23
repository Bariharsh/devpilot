"""Run from the indexed DevPilot root with python -m scripts.evaluate_rag."""
import asyncio
from statistics import median
from time import perf_counter
from pathlib import Path

from servers.codebase_server import rag
from servers.codebase_server.workspace import Workspace

CASES = [
    ("How does the client open a stdio MCP session?", "client/connection.py"),
    ("Where is persistent conversation memory stored?", "client/chat.py"),
    ("How are symlinks blocked when reading files?", "servers/codebase_server/workspace.py"),
    ("How does the model answer from local excerpts?", "client/agent.py"),
    ("How are embeddings ranked by cosine distance?", "servers/codebase_server/rag.py"),
]


async def main():
    workspace = Workspace(Path(__file__).resolve().parents[1])
    uncached, cached = [], []
    hits = reciprocal = 0
    for question, expected in CASES:
        start = perf_counter()
        result = await rag.search(workspace, question)
        uncached.append((perf_counter() - start) * 1000)
        start = perf_counter()
        repeat = await rag.search(workspace, question)
        cached.append((perf_counter() - start) * 1000)
        if not repeat["cache_hit"] or repeat["matches"] != result["matches"]:
            raise RuntimeError("Repeated search failed cache verification")
        rank = next((i for i, m in enumerate(result["matches"], 1)
                     if m["path"] == expected), None)
        if rank:
            hits += 1
            reciprocal += 1 / rank
        print(f"{question}   {expected}   rank {rank or 'miss'}")
    print(f"Median retrieval time {median(uncached):.1f} ms first query, {median(cached):.1f} ms cached")
    print(f"Hit@5 {hits}/{len(CASES)}   MRR@5 {reciprocal / len(CASES):.3f}")


if __name__ == "__main__":
    asyncio.run(main())
