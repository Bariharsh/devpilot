"""Rank local source lines by keyword coverage in the line, path and file."""
import re

STOP = set("where how do does is are the in a an of and please this that explain find for my to what which me show code project implemented can you about".split())


def locate(workspace, query, path=""):
    terms = list(dict.fromkeys(t for t in re.findall(r"[a-z0-9]+", query.lower())
                               if t not in STOP and len(t) > 1))[:12]
    if not terms:
        raise ValueError("Supply a few keywords to search for.")
    paths, truncated = workspace.walk(path)
    budget = 8 * 1024 * 1024
    hits = []
    skipped = 0
    for filename in paths:
        if filename.endswith("/"):
            continue
        try:
            text = workspace.read(filename)
        except ValueError:
            skipped += 1
            continue
        budget -= len(text.encode())
        if budget < 0:
            truncated = True
            break
        full = (filename + "\n" + text).lower()
        found = [term for term in terms if term in full]
        if not found:
            continue
        best = []
        for number, line in enumerate(text.splitlines(), 1):
            lower = line.lower()
            words = [term for term in found if term in lower]
            if not words:
                continue
            score = 5 * len(found) + 3 * len(words) + sum(term in filename.lower() for term in found)
            if filename.lower().endswith((".md", ".txt", ".rst")) or "tests/" in filename:
                score -= 4
            start = max(0, lower.index(words[0]) - 60)
            best.append((score, number, line[start:start+200]))
            best.sort(key=lambda row: -row[0])
            del best[2:]
        for score, number, preview in best:
            hits.append((score, {"path": filename, "line": number, "preview": preview}))
    hits.sort(key=lambda hit: -hit[0])
    return {"terms": terms, "matches": [row for _, row in hits[:10]],
            "truncated": truncated or len(hits) > 10, "skipped": skipped}
