"""Choose one MCP server per chat turn before exposing any model tools."""
import re

LOCAL = {"/edits", "/rollback", "/impact", "/memory", "/remember", "/forget", "/rag", "/semantic", "/index", "/read", "/tree", "/ls", "/find",
         "/locate", "/deps", "/edit", "/search"}
GITHUB = {"/commits", "/repo", "/overview", "/metadata", "/review", "/brief", "/refresh"}
SWITCH = re.compile(
    r"^(?:/|(?:please )?(?:use|switch to|connect to) (?:the )?)"
    r"(github|local)(?: mcp)?(?: server)?(?=$|[\s,:.!])", re.I)
REMOTE_TASK = re.compile(
    r"\b(?:github\.com/[\w.-]+/|on github\b|github (?:mcp|repository|repo|issues?|pull requests?)\b|"
    r"(?:list|show|review|create|open|get|find|recent|latest)\b.{0,40}\b"
    r"(?:commits?|issues?|pull requests?|prs?|repositories)\b|"
    r"(?:repo(?:sitory)?|commits? (?:in|for)|issues? (?:in|for)) [\w.-]+/[\w.-]+)", re.I)


def choose(text, active):
    switch = SWITCH.match(text)
    if switch:
        task = text[switch.end():].lstrip(" ,:.!")
        return switch[1].lower(), re.sub(r"^(?:and |to )", "", task, flags=re.I)
    command = text.split()[0]
    if command in LOCAL:
        return "local", text
    if command in GITHUB:
        return "github", text
    if command.startswith("/"):
        return active, text
    if re.search(r"\b(?:local (?:workspace|project|files?|code)|this workspace|my local)\b", text, re.I):
        return "local", text
    if REMOTE_TASK.search(text):
        return "github", text
    return active, text


def separate_tasks(text):
    """Split explicit server switches while keeping comparisons together."""
    if not SWITCH.match(text) or re.search(r"\b(compare|diff|against|versus|vs)\b", text, re.I):
        return None
    parts = re.split(r"\s+and\s+(?=(?:use|switch to) (?:the )?(?:github|local) mcp\b)",
                     text, maxsplit=1, flags=re.I)
    if len(parts) == 2 and SWITCH.match(parts[0])[1].lower() != SWITCH.match(parts[1])[1].lower():
        return parts


def needs_repository(task):
    if task.split()[:1] in (["/repo"], ["/refresh"], ["/catalog"]):
        return False
    return bool(re.search(
        r"\b(commits?|issues?|pull requests?|prs?|files?|branches|branch|repo|repository|"
        r"overview|metadata|brief|review|history|contents|code)\b", task, re.I))
