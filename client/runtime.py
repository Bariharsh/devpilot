"""Per-connection read cache, repository context, and request measurements."""
import asyncio
import json
import re
import sys
from collections import OrderedDict
from time import monotonic

if __package__:
    from . import telemetry
    from .connection import progress
else:
    import telemetry
    from connection import progress

READS = {
    "count_repository_files", "get_repository_details", "list_repositories", "list_issues",
    "get_commit_history", "list_my_repositories", "list_directory", "read_file",
    "search_code", "list_pull_requests", "get_pull_request_diff",
}
REPO = r"[a-zA-Z0-9][a-zA-Z0-9-]{0,38}/[a-zA-Z0-9_.-]{1,100}"


def valid_repo(value):
    return bool(re.fullmatch(REPO, value)) and value.split("/")[1] not in {".", ".."}


def mentioned_repo(text):
    # Avoid treating arbitrary paths, URLs and comparisons as repository switches.
    if re.search(r"\b(?:file|path|directory|branch|folder|read|checkout)\s+[^\s]+/", text, re.I):
        return None
    matches = re.findall(rf"(?:^|\s)(?:https://github.com/)?({REPO})(?=[,?!\s]|$)", text)
    if len(matches) == 1 and not re.search(r"\.(py|js|ts|md|json|txt|yaml|toml)$", matches[0], re.I):
        name = matches[0].rstrip(".")
        if valid_repo(name):
            return name


class Runtime:
    def __init__(self, session, log, stats=False, *, terminal=False):
        self.terminal = terminal
        self.session = session
        self.log = log
        self.stats = stats
        self.repo = None
        self.workspace = None
        self.auto_rag = None
        self.background = False
        self.catalog = {"prompts": []}
        self.cache = OrderedDict()
        self.pending = {}
        self.reset_metrics()

    def reset_metrics(self):
        self.start = monotonic()
        self.calls = self.hits = self.models = self.measured = 0
        self.input_tokens = self.output_tokens = 0

    def record_model(self, usage):
        self.models += 1
        if usage:
            self.measured += 1
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)

    def report(self):
        if self.stats:
            tokens = (f"{self.input_tokens} in, {self.output_tokens} out"
                      if self.measured == self.models else "unavailable")
            print(f"[stats] {monotonic()-self.start:.3f}s | MCP tools {self.calls} | "
                  f"cache hits {self.hits} | model calls {self.models} | tokens {tokens}", file=sys.stderr)

    async def call_tool(self, name, arguments):
        # Only cache known reads. The runtime never crosses a connection or token boundary.
        if self.workspace or name not in READS:
            return await self._call(name, arguments)
        key = (name, json.dumps(arguments, sort_keys=True))
        cached = self.cache.get(key)
        if cached and monotonic() < cached[0]:
            self.hits += 1
            self.log(f"↳ cache hit {name}")
            return await telemetry.tool_call(asyncio.sleep(0, result=cached[1]), "github", name, "hit")
        if key in self.pending:
            self.hits += 1
            return await telemetry.tool_call(self.pending[key], "github", name, "shared")
        task = asyncio.create_task(self._call(name, arguments))
        self.pending[key] = task
        try:
            result = await task
            if not result.is_error:
                self.cache[key] = (monotonic() + 60, result)
                self.cache.move_to_end(key)
                if len(self.cache) > 64:
                    self.cache.popitem(last=False)
            return result
        finally:
            self.pending.pop(key, None)

    async def _call(self, name, args):
        self.calls += 1
        start = monotonic()
        path = ""
        if self.workspace and name in {"read_file", "list_directory"}:
            path = " " + json.dumps(args.get("path", ""))
        self.log(f"→ tools/call {name}{path}")
        server = "terminal" if self.terminal else "local" if self.workspace else "github"
        result = await telemetry.tool_call(
            telemetry.dispatch(self.session, name, args, server, progress_callback=progress), server, name
        )
        if (self.auto_rag and name in {"edit_file", "edit_files", "rollback"} and not result.is_error
                and result.structured_content.get("status") in {"created", "updated", "reverted"}):
            self.auto_rag.start(changed=True)
        self.log(f"← {name} {'failed' if result.is_error else 'succeeded'} ({monotonic()-start:.3f}s)")
        return result

    async def overview(self):
        owner, repo = self.repo.split("/")
        names = ["get_repository_details", "list_directory", "get_commit_history", "list_issues"]
        results = await asyncio.gather(*(self.call_tool(n, {"owner": owner, "repo": repo}) for n in names))
        data = {}
        for name, result in zip(names, results):
            if result.is_error:
                data[name] = {"error": result.content[0].text}
                continue
            row = result.structured_content
            if name == "list_directory":
                row = [entry["path"] for entry in row["entries"]]
            if name == "get_commit_history":
                row = [entry["title"] for entry in row["commits"][:5]]
            if name == "list_issues":
                row = [entry["title"] for entry in row["issues"][:5]]
            data[name] = row
        return data, all(result.is_error for result in results)


async def route(runtime, question):
    """Return (answer, failed) for deterministic commands or None for the agent."""
    text = question.strip()
    if text == "/repo":
        return runtime.repo or "No active repository. Use /repo OWNER/REPO.", False
    if text == "/refresh":
        runtime.cache.clear()
        return "Read cache cleared.", False
    if text == "/catalog":
        return json.dumps(runtime.catalog, indent=2), False
    select = re.fullmatch(r"(?:/repo|open|switch to|use)\s+(?:repo(?:sitory)? )?(.+)", text, re.I)
    if select and valid_repo(select[1]) and (text.startswith("/repo ") or mentioned_repo(text)):
        runtime.repo = select[1]
        return f"Active repository: {runtime.repo}", False
    if text.startswith("/repo "):
        return "Use /repo OWNER/REPO.", True
    if text.startswith("/") and text.split()[0] not in {"/commits", "/review", "/onboard", "/metadata", "/brief", "/overview"}:
        return "Commands: /repo /commits /overview /metadata /brief /onboard /review NUMBER /catalog /refresh /clear /exit", False
    name = mentioned_repo(text)
    if name:
        runtime.repo = name
    target = rf"(?:{REPO}|it|this repo|this repository|the repository)"
    count = re.fullmatch(rf"how many files (?:are (?:there )?in {target}|does {target} (?:have|contain))\??", text, re.I)
    overview = re.fullmatch(rf"(?:/overview|(?:show (?:me )?)?(?:an? )?(?:repository )?overview)(?: (?:of )?{target})?[?]?", text, re.I)
    brief = re.fullmatch(rf"(?:/brief|(?:give me a )?(?:repository )?brief)(?: (?:on |for )?{target})?", text, re.I)
    latest = re.fullmatch(
        rf"(?:(?:give me|show me|show|get) )?(?:the )?(?:latest|last|most recent) commit"
        rf"(?: (?:in |for |of |on |from )?{target})?[?]?", text, re.I)
    commits = latest or re.fullmatch(
        rf"(?:/commits|(?:(?:show(?: me)?|list|get) )?(?:(?:the )?(?:recent|latest) )?commits)"
        rf"(?: (?:in |for |of |on )?{target})?[?]?", text, re.I)
    if not (commits or overview or text == "/metadata" or brief or count):
        return None
    # Explicit repository targets take precedence even for names like owner/project.js.
    explicit = re.search(rf" ({REPO})[?]?$", text)
    if explicit and valid_repo(explicit[1]):
        runtime.repo = explicit[1]
    if not runtime.repo and not runtime.background and sys.stdin.isatty():
        choice = input("Repository (OWNER/REPO, blank cancels)> ").strip()
        if valid_repo(choice):
            runtime.repo = choice
    if not runtime.repo:
        return "Choose a repository with /repo OWNER/REPO first.", True
    owner, repo = runtime.repo.split("/")
    if text == "/metadata":
        if "devpilot://repos/{owner}/{repo}" not in runtime.catalog.get("templates", []):
            return "This server does not advertise repository metadata.", True
        data = await runtime.session.read_resource(f"devpilot://repos/{runtime.repo}")
        return data.contents[0].text, False
    if overview:
        data, failed = await runtime.overview()
        return json.dumps(data, indent=2, ensure_ascii=False), failed
    args = {"owner": owner, "repo": repo}
    if commits:
        result = await runtime.call_tool("get_commit_history", args)
        if result.is_error:
            return result.content[0].text, True
        rows = result.structured_content["commits"]
        if latest:
            rows = rows[:1]
        lines = [f"{row['sha'][:7]} {row['title']}" for row in rows]
        return runtime.repo + "\n" + ("\n".join(lines) or "No commits found."), False
    if not count:
        args["interactive"] = not runtime.background and sys.stdin.isatty()
    result = await runtime.call_tool("count_repository_files" if count else "repository_brief", args)
    if result.is_error:
        return result.content[0].text, True
    if count:
        return f"{runtime.repo} contains {result.structured_content['file_count']} tracked files.", False
    return json.dumps(result.structured_content, indent=2, ensure_ascii=False), False


async def workflow(runtime, text):
    """Render a discovered prompt only for matching workflow requests."""
    name = None
    args = {}
    if re.fullmatch(r"(?:/onboard|onboard(?: me)?(?: (?:to )?\S+)?)", text, re.I):
        name = "onboard"
    review = re.fullmatch(r"(?:/review|review (?:pr|pull request)) #?(\d+)(?: (?:in )?\S+)?", text, re.I)
    if review:
        name = "review_pr"
        args["number"] = review[1]
    if name and runtime.repo and name in runtime.catalog["prompts"]:
        args["owner"], args["repo"] = runtime.repo.split("/")
        runtime.log(f"→ prompts/get {name}")
        prompt = await runtime.session.get_prompt(name, args)
        return prompt.messages[0].content.text
    return text
