"""Bounded LangGraph workflow for cross-server development tasks."""
import asyncio
import json
import re
from contextlib import asynccontextmanager
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

if __package__:
    from . import telemetry
    from .runtime import Runtime, mentioned_repo, valid_repo
    from .connection import collect, connect, discover
else:
    import telemetry
    from runtime import Runtime, mentioned_repo, valid_repo
    from connection import collect, connect, discover


@asynccontextmanager
async def github_session(env, log, stats):
    log("→ initialize GitHub MCP")
    async with connect(env=env or {"GITHUB_TOKEN": ""}) as (remote, info):
        client = Runtime(remote, log, stats)
        tools = await collect(remote.list_tools, "tools")
        client.catalog = await discover(remote, info)
        client.catalog["tools"] = [t.name for t in tools]
        log(f"← {info.server_info.name} · {len(tools)} tools")
        yield client, tools


Worker = Literal["code", "github", "commits", "issues", "pulls", "retrieval"]


class Plan(BaseModel):
    repo: str
    question: str
    agents: list[Worker] = Field(default_factory=lambda: ["code", "github"])
    analyze: bool = False
    publish: bool = False


def requested(text):
    if not text.strip():
        return False
    if text.startswith("/"):
        return text.split()[0] in {"/team", "/compare"}
    local = re.search(r"\b(local|workspace|working tree)\b", text, re.I)
    remote = re.search(r"\b(github|remote|pull requests?|commits?)\b", text, re.I)
    comparison = re.search(r"\b(compare|diff|differences?|against|versus|vs)\b", text, re.I)
    activity = re.search(r"\b(commits?|issues?|pull requests?)\b", text, re.I)
    return bool(local and ((comparison and (remote or mentioned_repo(text)))
                           or (activity and (remote or mentioned_repo(text)))))


def plan_for(text, active_repo=None):
    question = re.sub(r"^/(team|compare)\s*", "", text).strip()
    first = question.split(maxsplit=1)[0] if question else ""
    repo = mentioned_repo(question)
    if text.startswith(("/team ", "/compare ")) and valid_repo(first):
        if mentioned_repo(question[len(first):]):
            raise ValueError("Specify a single repository for each comparison.")
        repo = first
    if not repo and "/" in question:
        raise ValueError("Specify one unambiguous GitHub repository with /team OWNER/REPO TASK.")
    repo = repo or active_repo
    if not repo or not valid_repo(repo):
        raise ValueError("Choose a GitHub target with /repo OWNER/REPO or /team OWNER/REPO TASK.")
    plan = Plan(repo=repo, question=question)
    if re.search(r"\b(issues?|bugs?)\b", question, re.I):
        plan.agents.append("issues")
    if re.search(r"\b(commits?|history)\b", question, re.I):
        plan.agents.append("commits")
    if re.search(r"\b(prs?|pull requests?)\b", question, re.I):
        plan.agents.append("pulls")
    plan.analyze = bool(re.search(r"\b(explain|suggest|recommend|analy[sz]e|features?|improvements?|review|why)\b",
                                  question, re.I))
    if plan.analyze or re.search(r"\b(rag|search|find|where|locate)\b", question, re.I):
        plan.agents.append("retrieval")
    plan.publish = bool(re.search(r"\b(?:(?:create|file|post) (?:a |an |one )?|open (?:an |a |one ))(?:github )?issues?\b",
                                  question, re.I)
                        and not re.search(r"\b(no|not|never|without|avoid|don't|draft)\b", question, re.I))
    return plan


class State(TypedDict, total=False):
    plan: Plan
    code: dict
    github: dict
    retrieval: dict
    commits: dict
    issues: dict
    pulls: dict
    report: str
    complete: bool
    draft: dict
    failed: bool


async def read(client, name, args):
    """Use discovered capabilities. No model-selected tool names or write retries."""
    if name not in client.catalog["tools"]:
        return None
    try:
        result = await asyncio.wait_for(client.call_tool(name, args), 35)
        if not result.is_error and isinstance(result.structured_content, dict):
            return result.structured_content
    except Exception as exc:
        client.log(f"↳ {name} unavailable ({type(exc).__name__})")
    return None


def manifest(data):
    return (isinstance(data, dict) and isinstance(data.get("files"), dict)
            and isinstance(data.get("partial"), bool)
            and all(isinstance(k, str) and k.isprintable() and isinstance(v, str)
                    and re.fullmatch("[0-9a-f]{40}", v) for k, v in data["files"].items()))


async def inventory(client, args):
    result = await read(client, "file_manifest", args)
    if manifest(result):
        return result
    client.log("↳ Manifest unavailable. Trying a directory listing.")
    listing = await read(client, "list_directory", args)
    if listing is None:
        return {"unavailable": True}
    paths = ([row["path"] for row in listing.get("entries", []) if row["type"] == "file"]
             if args else [p for p in listing.get("paths", []) if not p.endswith("/")])
    return {"partial": True, "files": dict.fromkeys(paths)}


def verify(state):
    plan = state["plan"]
    left, right = state["code"], state["github"]
    lines = [f"Workspace comparison with {plan.repo} (GitHub default branch)"]
    if right.get("tree_sha"):
        lines.append(f"GitHub tree {right['tree_sha'][:12]}")
    complete = manifest(left) and manifest(right) and not (left["partial"] or right["partial"])
    changes = []
    if left.get("unavailable") or right.get("unavailable"):
        complete = False
        lines.append("Comparison unavailable. Check the repository name, access and MCP connections.")
    else:
        a, b = left["files"], right["files"]
        common = a.keys() & b.keys()
        changed = sorted(p for p in common if a[p] and b[p] and a[p] != b[p])
        equal = sum(bool(a[p]) and a[p] == b[p] for p in common)
        lines.append(f"Compared {len(a)} local text files and {len(b)} GitHub paths. "
                     f"{equal} identical by Git blob ID.")
        groups = [("Different content", changed)]
        if complete:
            groups.extend([("Only in local scan", sorted(a.keys()-b.keys())),
                           ("GitHub paths outside local text scan", sorted(b.keys()-a.keys()))])
        else:
            lines.append("Partial scan. Unseen paths cannot be classified as missing.")
        for label, paths in groups:
            line = f"{label} ({len(paths)})"
            if paths:
                line += "  " + ", ".join(json.dumps(p) for p in paths[:10])
                if len(paths) > 10:
                    line += " …"
                changes.append(line)
            lines.append(line)
    for key in ("issues", "commits", "pulls", "retrieval"):
        if key in plan.agents:
            data = state.get(key, {})
            lines.append(f"{key.title()}  " + data.get("summary", "unavailable"))
    if plan.publish and (not complete or not changes):
        lines.append("No issue proposed. A complete scan with observed differences is required.")
    draft = {}
    if plan.publish and complete and changes:
        owner, repo = plan.repo.split("/")
        draft = dict(owner=owner, repo=repo, title="Review differences between workspace and default branch",
                     body="Review these observed differences. Local filters can exclude files.\n\n"
                          + "\n".join(changes)[:3500])
    return {"report": "\n".join(lines), "complete": complete, "draft": draft,
            "failed": bool(left.get("unavailable") or right.get("unavailable"))}


@telemetry.request("team")
async def run_team(plan, local, remote, log, issue_handler=None, provider="ollama", model=None):
    """One invocation owns all intermediate evidence. Persist no cross-server history."""
    owner, repo = plan.repo.split("/")
    target = {"owner": owner, "repo": repo}

    async def supervisor(state):
        log("↳ Plan: " + " + ".join(plan.agents) + " → verify → report")
        return {"plan": plan}

    async def code(state):
        return {"code": await inventory(local, {})}

    async def github(state):
        return {"github": await inventory(remote, target)}

    async def retrieval(state):
        matches = await local.auto_rag.retrieve(plan.question) if local.auto_rag else []
        if not matches:
            log("↳ Trying local keyword search")
            result = await read(local, "locate_code", {"query": plan.question[:500]})
            matches = (result or {}).get("matches", [])
        items = [{"path": m["path"], "line": m["line"],
                  "text": (m.get("text") or m.get("preview", ""))[:650]} for m in matches[:3]]
        return {"retrieval": {"excerpts": items, "summary": ", ".join(
            f"{m['path']}:{m['line']}" for m in items) or "no local evidence"}}

    def activity(key, tool, field):
        async def worker(state):
            data = await read(remote, tool, target)
            if data is None or field not in data:
                return {key: {}}
            rows = data[field][:5]
            titles = [json.dumps(str(r.get("title", ""))[:120]) for r in rows]
            return {key: {"summary": ", ".join(titles) or "no results on first page"}}
        return worker

    async def report(state):
        log("↳ Verified scan coverage and file identities")
        text = state["report"]
        if plan.analyze and not state["failed"]:
            log("↳ Analyzing bounded source excerpts")
            text += "\n" + await analyze_sources(plan, state, local, remote, provider, model)
        return {"report": text}

    async def approval(state):
        text = state["report"]
        if issue_handler is None:
            return {"report": text + "\nDraft only. Use --authenticated to post after review.\n"
                    + state["draft"]["body"]}
        result, failed = await issue_handler(state["draft"])
        return {"report": text + "\n" + (str(result) if failed else f"Issue created: {result['url']}"),
                "failed": failed}

    graph = StateGraph(State)
    graph.add_node("supervisor", supervisor)
    workers = {"code": code, "github": github, "retrieval": retrieval,
               "issues": activity("issues", "list_issues", "issues"),
               "commits": activity("commits", "get_commit_history", "commits"),
               "pulls": activity("pulls", "list_pull_requests", "pull_requests")}
    graph.add_edge(START, "supervisor")
    for name, worker in workers.items():
        graph.add_node(name, worker)
        graph.add_edge(name, "verify")
    graph.add_conditional_edges("supervisor", lambda state: state["plan"].agents, list(workers))
    graph.add_node("verify", verify)
    graph.add_node("report", report)
    graph.add_node("approval", approval)
    graph.add_edge("verify", "report")
    graph.add_conditional_edges("report", lambda state: "approval" if state["draft"] else END)
    graph.add_edge("approval", END)
    result = await graph.compile().ainvoke({"plan": plan})
    return result["report"], result["failed"]


async def analyze_sources(plan, state, local, remote, provider, model):
    """A single read-only synthesis call, with quote verification and quota fallback."""
    from langchain_groq import ChatGroq
    from langchain_ollama import ChatOllama
    import groq
    if __package__:
        from . import citations, groq_limits, models
        from .agent import groq_key
    else:
        import citations, groq_limits, models
        from agent import groq_key

    a, b = state["code"]["files"], state["github"]["files"]
    shared = [p for p in a.keys() & b.keys() if a[p] and b[p]]
    shared.sort(key=lambda p: (a[p] == b[p], p.lower() != "readme.md", p))
    evidence = []
    owner, repo = plan.repo.split("/")
    for path in shared[:2]:
        left, right = await asyncio.gather(
            read(local, "read_file", {"path": path, "lines": 60}),
            read(remote, "read_file", {"owner": owner, "repo": repo, "path": path}))
        if not left or not right or right.get("sha") != b[path]:
            continue
        rows = [line.partition(": ")[2] for line in left["text"].splitlines()]
        other = right["text"].splitlines()
        diff = next((i for i, pair in enumerate(zip(rows, other)) if pair[0] != pair[1]), 0)
        start = max(0, diff-2)
        for label, lines in [("local", rows), ("github", other)]:
            evidence.append({"path": f"{label}/{path}", "line": start+1,
                             "text": "\n".join(lines[start:start+16])[:900]})
    for match in state["retrieval"]["excerpts"]:
        if len(evidence) < 5:
            evidence.append({**match, "path": "local/" + match["path"]})
    if not evidence:
        return "No source excerpts available for analysis."
    messages = [("system", citations.PROMPT + " Compare only the supplied excerpts. "
                 "Label recommendations as suggestions. Never infer missing features from missing paths."),
                ("human", json.dumps({"question": plan.question, "excerpts": citations.excerpts(evidence)}))]
    try:
        routing = models.Policy(provider, model, local.log)
        reply = None
        if provider == "groq" and groq_key():
            cloud = ChatGroq(callbacks=telemetry.callbacks("groq"), model="openai/gpt-oss-120b" if model in (None, "auto") else model,
                             api_key=groq_key(), max_retries=0, temperature=0, timeout=60)
            try:
                reply = await routing.invoke(cloud.ainvoke, messages, schema=citations.SCHEMA, limit=320)
            except groq.RateLimitError as exc:
                if model != "auto":
                    return groq_limits.explain(exc, True)
                local.log("↳ Groq busy. Trying local Ollama for analysis.")
        elif provider == "groq" and model != "auto":
            return "Source analysis needs GROQ_API_KEY or --provider ollama."
        if reply is None:
            llm = ChatOllama(callbacks=telemetry.callbacks("ollama"), model="llama3.2" if model in (None, "auto") else model,
                             base_url="http://127.0.0.1:11434", format=citations.SCHEMA,
                             temperature=0, num_predict=320, reasoning=False,
                             client_kwargs={"timeout": 300, "trust_env": False})
            reply = await routing.invoke(llm.ainvoke, messages, schema=citations.SCHEMA, limit=320)
        local.record_model(reply.usage_metadata)
        verified = citations.verify(reply.text, evidence, plan.question)
        return "\n".join(verified) or "No additional claims passed source verification."
    except Exception as exc:
        return f"Source analysis unavailable ({type(exc).__name__}). File comparison retained."
