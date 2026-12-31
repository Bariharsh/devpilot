"""Local code retrieval. Store vectors and keyword lexemes, reread source for citations."""
import ast
import asyncio
import os
import hashlib
import json
import re
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import httpx
import psycopg
from mcp.server.mcpserver.exceptions import ToolError

from . import neural
from .tracing import stage
from .context import definitions, expand, rewrite, normalize, prioritize, enrich_parent

URI_FILE = Path(__file__).resolve().parents[2] / ".devpilot" / "postgres.uri"
ADVANCED = (os.getenv("DEVPILOT_RAG", "auto") != "basic"
            and neural.installed("code") and neural.installed("rank"))
MODEL = "jina-embeddings-v2-base-code" if ADVANCED else "all-minilm"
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


async def encode(client, inputs):
    with stage("rag.embedding", model=MODEL, inputs=len(inputs)) as stats:
        vectors = await _encode(client, inputs)
        if vectors:
            stats["dimensions"] = vectors[0].count(",") + 1
        return vectors


async def _encode(client, inputs):
    if not ADVANCED:
        return await embed(client, inputs)
    vectors = await asyncio.to_thread(neural.infer, "code", inputs)
    return [json.dumps(v, allow_nan=False) for v in vectors]


@contextmanager
def database():
    try:
        with psycopg.connect(URI_FILE.read_text().strip(), connect_timeout=4) as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            if ADVANCED:
                db.execute("CREATE SCHEMA IF NOT EXISTS jina_v2")
                db.execute("SET LOCAL search_path TO jina_v2, public")
            dimensions = 768 if ADVANCED else 384
            db.execute(f"""CREATE TABLE IF NOT EXISTS code_chunks (
                workspace text, path text, fingerprint text NOT NULL, first_line integer,
                last_line integer, symbol text, terms tsvector, embedding vector({dimensions}),
                PRIMARY KEY (workspace, path, first_line))""")
            db.execute("""CREATE TABLE IF NOT EXISTS code_revisions (
                workspace text PRIMARY KEY, revision bigint NOT NULL)""")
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
        # Keep DevPilot's own answer keys out of its retrieval benchmark.
        if path.startswith("evaluations/datasets/") and workspace.root == URI_FILE.parents[1]:
            continue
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
        locked = db.execute("SELECT pg_try_advisory_xact_lock(hashtext(%s))", (key,)).fetchone()[0]
        if not locked:
            raise ToolError("This workspace is already being indexed in another session.")
        with stage("rag.scan") as stats:
            files, skipped = await asyncio.to_thread(sources, workspace)
            stats.update(files=len(files), skipped=skipped)
        old = dict(db.execute("SELECT DISTINCT path,fingerprint FROM code_chunks WHERE workspace=%s", (key,)))
        changed = [p for p in files if files[p][0] != old.get(p)]
        deleted = old.keys() - files.keys()
        with stage("rag.chunk", changed=len(changed)) as stats:
            rows = []
            for path in changed:
                fingerprint, text = files[path]
                for start, end, symbol, body in chunks(path, text):
                    rows.append((key, path, fingerprint, start, end, symbol, f"{path} {symbol}\n{body}"))
                    if len(rows) > MAX_CHUNKS:
                        raise ToolError("Too many chunks. Index a smaller project.")
            stats["chunks"] = len(rows)
        db.execute("DELETE FROM code_chunks WHERE workspace=%s AND path=ANY(%s::text[])",
                   (key, changed + list(deleted)))
        await progress(0, max(1, len(rows)), "Embedding changed source")
        async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", trust_env=False, timeout=180) as client:
            for i in range(0, len(rows), BATCH):
                batch = rows[i:i+BATCH]
                vectors = await encode(client, [r[-1] for r in batch])
                with stage("rag.write") as stats:
                    with db.cursor() as cursor:
                        cursor.executemany("""INSERT INTO code_chunks VALUES
                            (%s,%s,%s,%s,%s,%s,to_tsvector('english',%s),%s::vector)""",
                            [(*r[:-1], keywords(r[-1]), v) for r, v in zip(batch, vectors)])
                    stats["rows"] = len(batch)
                await progress(i+len(batch), len(rows), "Embedded chunks")
        total = db.execute("SELECT count(*) FROM code_chunks WHERE workspace=%s", (key,)).fetchone()[0]
        # Build after bulk loading. PostgreSQL maintains both indexes on subsequent updates.
        db.execute("""CREATE INDEX IF NOT EXISTS code_cosine_hnsw ON code_chunks
                      USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=128)""")
        db.execute("CREATE INDEX IF NOT EXISTS code_terms_gin ON code_chunks USING gin (terms)")
        if changed or deleted:
            db.execute("""INSERT INTO code_revisions VALUES (%s, txid_current())
                          ON CONFLICT (workspace) DO UPDATE SET revision=excluded.revision""", (key,))
    await progress(1, 1, "Index committed")
    return {"files": len(files), "updated": len(changed), "removed": len(deleted),
            "skipped": skipped, "embedded": len(rows), "chunks": total, "model": MODEL}


# Only vectors and ranked metadata live in memory. Source is always revalidated.
_vectors = OrderedDict()
_rankings = OrderedDict()
_scores = OrderedDict()


def remember(cache, key, value):
    cache[key] = value
    cache.move_to_end(key)
    if len(cache) > 128:
        cache.popitem(last=False)
    return value


def candidates(db, key, vector, query, count, *, exact=False):
    # Keep the bare distance operator in ORDER BY so pgvector can use HNSW.
    db.execute("SET LOCAL hnsw.ef_search = 160")
    args = (vector, key, vector)
    sql = """SELECT path,first_line,embedding <=> %s::vector AS distance
             FROM code_chunks WHERE workspace=%s ORDER BY (embedding <=> %s::vector)"""
    nearest = db.execute(sql + (" + 0 LIMIT 64" if exact else " LIMIT 64"), args).fetchall()
    if not exact and len(nearest) < min(count, 64):
        # pgvector filters by workspace after ANN traversal. Recover missing neighbors.
        nearest = db.execute(sql + " + 0 LIMIT 64", args).fetchall()
    paths = [row[0] for row in nearest]
    lines = [row[1] for row in nearest]
    terms = " | ".join(keywords(query).split()[:40])
    return db.execute("""WITH semantic AS (
        SELECT * FROM unnest(%s::text[],%s::int[]) WITH ORDINALITY AS n(path,first_line,pos)
    ), lexical AS (
        SELECT path,first_line,rank() OVER (ORDER BY relevance DESC) AS pos FROM (
            SELECT path,first_line,ts_rank(terms,q) AS relevance
            FROM code_chunks, to_tsquery('english',%s) q
            WHERE workspace=%s AND terms @@ q
            ORDER BY relevance DESC,path,first_line LIMIT 64
        ) hits
    ), fused AS (
        SELECT path,first_line,lexical.pos AS keyword_rank,
               coalesce(1.0/(20+semantic.pos),0)+coalesce(1.0/(20+lexical.pos),0) AS score
        FROM semantic FULL JOIN lexical USING(path,first_line)
    )
    SELECT path,fingerprint,first_line,last_line,symbol,1-(embedding <=> %s::vector) AS similarity,
           keyword_rank
    FROM fused JOIN code_chunks USING(path,first_line)
    WHERE workspace=%s ORDER BY score DESC,similarity DESC,path,first_line LIMIT 40""",
    (paths, lines, terms, key, vector, key)).fetchall()


async def search(workspace, query, limit=5, *, recovery=False, exact=False, rerank=True, graph=True):
    query = query.strip()
    if not query:
        raise ToolError("Enter a search question.")
    key = digest(str(workspace.root))
    with stage("rag.query_rewrite") as stats:
        original = query
        query = normalize(query)
        expanded = rewrite(query)
        stats["normalized"] = query != original
        stats.update(changed=query != expanded, before=len(query), after=len(expanded))
    query_id = (key, VERSION, digest(expanded))
    with database() as db:
        with stage("rag.cache_lookup", cache="ranking") as stats:
            revision = db.execute("SELECT revision FROM code_revisions WHERE workspace=%s",
                                  (key,)).fetchone()
            cache_key = (query_id, revision, exact)
            cached = cache_key in _rankings
            stats["hit"] = cached
        if cached:
            _rankings.move_to_end(cache_key)
            rows = _rankings[cache_key]
        else:
            count = db.execute("""SELECT count(*) FROM (SELECT 1 FROM code_chunks
                                WHERE workspace=%s LIMIT 64) c""", (key,)).fetchone()[0]
            if not count:
                raise ToolError("No index for this workspace. Run /index first.")
            with stage("rag.cache_lookup", cache="embedding") as stats:
                vector_hit = query_id in _vectors
                stats["hit"] = vector_hit
            if vector_hit:
                _vectors.move_to_end(query_id)
                vector = _vectors[query_id]
            else:
                async with httpx.AsyncClient(base_url="http://127.0.0.1:11434",
                                             trust_env=False, timeout=90) as client:
                    vector, = await encode(client, [expanded])
                remember(_vectors, query_id, vector)
            with stage("rag.hybrid_search", limit=limit, ef_search=160) as stats:
                rows = candidates(db, key, vector, expanded, count, exact=exact)
                stats["candidates"] = len(rows)
                similarities = [float(r[5]) for r in rows if r[5] is not None]
                if similarities:
                    stats.update(min_similarity=min(similarities), max_similarity=max(similarities))
            remember(_rankings, cache_key, rows)
    with stage("rag.source_validation", candidates=len(rows)) as stats:
        matches, stale, verified = [], set(), {}
        for path, fingerprint, start, end, symbol, similarity, keyword_rank in rows:
            if path in stale or (keyword_rank is None and similarity < 0.25):
                continue
            if path not in verified:
                try:
                    text = workspace.read(path)
                except ValueError:
                    stale.add(path)
                    continue
                if digest(VERSION + text) != fingerprint:
                    stale.add(path)
                    continue
                verified[path] = text.splitlines()
            matches.append({"path": path, "line": start, "end_line": end, "symbol": symbol,
                            "cosine": round(similarity, 4),
                            "text": "\n".join(verified[path][start-1:end])[:1000]})
            if len(matches) == max(limit, 24 if recovery else 12):
                break
        stats.update(valid=len(matches), stale_files=len(stale))
    if ADVANCED and matches and rerank:
        with stage("rag.reranking", model="TinyBERT", candidates=len(matches)) as stats:
            identities = tuple((m["path"], m["line"]) for m in matches)
            score_key = (cache_key, digest(query), identities)
            with stage("rag.cache_lookup", cache="reranking") as cache:
                score_hit = score_key in _scores
                cache["hit"] = score_hit
            if not score_hit:
                pairs = [(query, f"{m['path']} {m['symbol']}\n{m['text']}") for m in matches]
                scores = await asyncio.to_thread(neural.infer, "rank", pairs)
                remember(_scores, score_key, scores)
            _scores.move_to_end(score_key)
            scores = _scores[score_key]
            # Fuse cross-encoder rank with hybrid rank to retain identifier matches.
            order = sorted(range(len(matches)), key=scores.__getitem__, reverse=True)
            ranks = {i: rank for rank, i in enumerate(order)}
            order.sort(key=lambda i: 1/(5+i) + 0.75/(5+ranks[i]), reverse=True)
            matches = [{**matches[i], "rerank_logit": round(scores[i], 3)} for i in order]
            stats.update(selected=min(limit, len(matches)), cache_hit=score_hit)
    with stage("rag.context_expansion", before=sum(len(m["text"]) for m in matches)) as stats:
        for definition in reversed(definitions(query, verified)):
            if not any(m["path"] == definition["path"] and m["line"] <= definition["line"] <= m["end_line"]
                       for m in matches):
                matches.insert(0, definition)
        matches = prioritize(matches, query)[:limit]
        from .relationships import enrich
        excerpts = []
        for match in matches:
            lines = verified[match["path"]]
            excerpts.append(enrich_parent(expand(match, lines), lines, recovery))
        stats["definitions"] = sum(len(m.get("definitions", [])) for m in excerpts)
        stats.update(after=sum(len(m["text"]) for m in excerpts), chunks=len(excerpts))
    if graph:
        with stage("rag.graph_retrieval") as stats:
            excerpts = await asyncio.to_thread(enrich, workspace, query, excerpts, limit, stats)
            stats["added"] = sum("relationship" in m for m in excerpts)
    return {"matches": excerpts,
            "stale_files_skipped": len(stale), "cache_hit": cached, "model": MODEL,
            "reranker": "TinyBERT" if ADVANCED and rerank else None, "query_used": expanded, "normalized_query": query}
