"""Local code retrieval. Store vectors and keyword lexemes, reread source for citations."""
import ast
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path

import httpx
import psycopg
from mcp.server.mcpserver.exceptions import ToolError

URI_FILE = Path(__file__).resolve().parents[2] / ".devpilot" / "postgres.uri"
MODEL = "all-minilm"
VERSION = MODEL + ":chunks-v1"
BATCH = 16
MAX_CHUNKS = 4000


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def chunks(path, text):
    """Begin Python chunks at definitions, splitting long bodies into line windows."""
    lines = text.splitlines()
    starts = {1: ""}
    if path.endswith((".py", ".pyi")):
        try:
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                    starts[first] = node.name
        except (SyntaxError, RecursionError):
            pass
    symbol, block, start = "", [], 1
    for number, line in enumerate(lines, 1):
        if number in starts or len(block) >= 32 or sum(map(len, block)) + len(line) > 900:
            if any(s.strip() for s in block):
                yield start, number - 1, symbol, "\n".join(block)
            symbol = starts.get(number, symbol)
            block, start = [], number
        block.append(line[:900])
    if any(s.strip() for s in block):
        yield start, len(lines), symbol, "\n".join(block)


def keywords(text):
    split = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return " ".join(re.findall(r"[a-zA-Z0-9]+", split)).lower()


async def embed(client, inputs):
    try:
        inputs = [" ".join(keywords(item).split()[:130])[:620] or item[:80] for item in inputs]
        response = await client.post("/api/embed", json={"model": MODEL, "input": inputs})
        if response.status_code == 400 and "context length" in response.text:
            if max(map(len, inputs)) > 80:
                return await embed(client, [item[:len(item)//2] if len(item)>80 else item for item in inputs])
        response.raise_for_status()
        vectors = response.json()["embeddings"]
        if len(vectors) != len(inputs) or any(len(v) != 384 for v in vectors):
            raise ValueError
        return [json.dumps(v, allow_nan=False) for v in vectors]
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise ToolError("Embedding failed. Check Ollama and run ollama pull all-minilm.") from exc


@contextmanager
def database():
    try:
        with psycopg.connect(URI_FILE.read_text().strip(), connect_timeout=4) as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            db.execute("""CREATE TABLE IF NOT EXISTS code_chunks (
                workspace text, path text, fingerprint text NOT NULL, first_line integer,
                last_line integer, symbol text, terms tsvector, embedding vector(384),
                PRIMARY KEY (workspace, path, first_line))""")
            yield db
    except (OSError, psycopg.Error) as exc:
        raise ToolError("Local database unavailable. From devpilot run uv run scripts/postgres.py.") from exc


def sources(workspace):
    files, partial = workspace.walk()
    if partial:
        raise ToolError("Incomplete workspace scan. Choose a smaller project before indexing.")
    result = {}
    skipped = 0
    size = 0
    for path in files:
        if path.endswith("/"):
            continue
        try:
            text = workspace.read(path)
        except ValueError:
            skipped += 1
            continue
        size += len(text.encode())
        if size > 16 * 1024 * 1024:
            raise ToolError("Workspace exceeds 16 MiB of source. Select a smaller directory.")
        if text.strip():
            result[path] = (digest(VERSION + text), text)
    return result, skipped


async def index(workspace, progress):
    key = digest(str(workspace.root))
    with database() as db:
        db.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (key,))
        files, skipped = sources(workspace)
        old = dict(db.execute("SELECT DISTINCT path,fingerprint FROM code_chunks WHERE workspace=%s", (key,)))
        changed = [p for p in files if files[p][0] != old.get(p)]
        deleted = old.keys() - files.keys()
        rows = []
        for path in changed:
            fingerprint, text = files[path]
            for start, end, symbol, body in chunks(path, text):
                rows.append((key, path, fingerprint, start, end, symbol, f"{path} {symbol}\n{body}"))
                if len(rows) > MAX_CHUNKS:
                    raise ToolError("Too many chunks. Index a smaller project.")
        db.execute("DELETE FROM code_chunks WHERE workspace=%s AND path=ANY(%s::text[])",
                   (key, changed + list(deleted)))
        await progress(0, max(1, len(rows)), "Embedding changed source")
        async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", trust_env=False, timeout=180) as client:
            for i in range(0, len(rows), BATCH):
                batch = rows[i:i+BATCH]
                vectors = await embed(client, [r[-1] for r in batch])
                with db.cursor() as cursor:
                    cursor.executemany("""INSERT INTO code_chunks VALUES
                        (%s,%s,%s,%s,%s,%s,to_tsvector('english',%s),%s::vector)""",
                        [(*r[:-1], keywords(r[-1]), v) for r, v in zip(batch, vectors)])
                await progress(i+len(batch), len(rows), "Embedded chunks")
        total = db.execute("SELECT count(*) FROM code_chunks WHERE workspace=%s", (key,)).fetchone()[0]
    await progress(1, 1, "Index committed")
    return {"files": len(files), "updated": len(changed), "removed": len(deleted),
            "skipped": skipped, "embedded": len(rows), "chunks": total, "model": MODEL}


async def search(workspace, query, limit=5):
    if not query.strip():
        raise ToolError("Enter a search question.")
    key = digest(str(workspace.root))
    with database() as db:
        if not db.execute("SELECT 1 FROM code_chunks WHERE workspace=%s LIMIT 1", (key,)).fetchone():
            raise ToolError("No index for this workspace. Run /index first.")
        async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", trust_env=False, timeout=90) as client:
            vector, = await embed(client, [query])
        # Rank lexical and cosine scores separately, then fuse their ranks.
        rows = db.execute("""WITH scores AS (
            SELECT path,fingerprint,first_line,last_line,symbol,
                   embedding <=> %s::vector AS distance,
                   ts_rank(terms, to_tsquery('english', %s)) AS lexical
            FROM code_chunks WHERE workspace=%s
        ), ranked AS (
            SELECT *, 1.0/(20+rank() OVER (ORDER BY distance)) +
                CASE WHEN lexical > 0 THEN 1.0/(20+rank() OVER (ORDER BY lexical DESC)) ELSE 0 END AS score
            FROM scores)
            SELECT path,fingerprint,first_line,last_line,symbol,1-distance FROM ranked
            ORDER BY score DESC,distance,path,first_line LIMIT 40""",
            (vector, " | ".join(keywords(query).split()[:40]), key)).fetchall()
    matches, stale = [], set()
    for path, fingerprint, start, end, symbol, similarity in rows:
        try:
            text = workspace.read(path)
        except ValueError:
            stale.add(path)
            continue
        if digest(VERSION + text) != fingerprint:
            stale.add(path)
            continue
        matches.append({"path": path, "line": start, "end_line": end, "symbol": symbol,
                        "cosine": round(similarity, 4),
                        "text": "\n".join(text.splitlines()[start-1:end])[:1000]})
        if len(matches) == limit:
            break
    return {"matches": matches, "stale_files_skipped": len(stale)}
