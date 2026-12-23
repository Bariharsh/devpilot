"""Bounded code context and deterministic developer vocabulary expansion."""
import re

ALIASES = {
    "auth": "authentication login", "db": "database", "deps": "dependencies imports",
    "pr": "pull request", "llm": "language model", "cli": "command line",
    "persist": "save storage", "conversation": "chat", "init": "initialize",
    "embeddings": "vectors", "repo": "repository", "symlinks": "symbolic links",
}


def rewrite(query):
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    expansion = [v for k, v in ALIASES.items() if k in words]
    return " ".join([query, *expansion])


def expand(match, lines):
    # Extend both sides only by whole lines. Keep offsets aligned with the source.
    start, end = match["line"] - 1, match["end_line"]
    if len("\n".join(lines[start:end])) > 1200:
        return match
    for _ in range(4):
        if start and len("\n".join(lines[start-1:end])) <= 1200:
            start -= 1
        if end < len(lines) and len("\n".join(lines[start:end+1])) <= 1200:
            end += 1
    text = "\n".join(lines[start:end])
    imports = []
    for number, line in enumerate(lines[:100], 1):
        if start < number <= end or len(line) > 160:
            continue
        found = re.match(r"^\s*(?:from [\w.]+ import |import )([\w.]+)(?: as (\w+))?\s*$", line)
        if found and re.search(r"\b" + re.escape(found[2] or found[1].split(".")[0]) + r"\b", text):
            imports.append({"line": number, "text": line})
            if len(imports) == 2:
                break
    return {**match, "line": start+1, "end_line": end, "text": text, "imports": imports}


def definitions(query, verified):
    """Recover explicit identifiers defined outside the retrieved windows."""
    names = re.findall(r"\b(?:[A-Za-z]\w*_\w+|[A-Z]{3,}|[a-z]+[A-Z]\w+)\b", query)[:4]
    if not names:
        return []
    pattern = re.compile(r"^\s*(?:(?:async )?(?:def|class) )?(" +
                         "|".join(map(re.escape, names)) + r")\s*(?:=(?!=)|:|\()")
    results = []
    for path, lines in verified.items():
        for number, line in enumerate(lines, 1):
            match = pattern.match(line)
            if not match or ("(" in match[0] and "def " not in line and "class " not in line):
                continue
            results.append({"path": path, "line": number, "end_line": number,
                            "symbol": match[1], "text": line[:1000], "exact_definition": True})
            if len(results) == 3:
                return results
    return results
