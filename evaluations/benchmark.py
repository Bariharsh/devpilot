"""Compare generators on fixed evidence and retrieval variants on the DevPilot index."""

import argparse
import asyncio
import hashlib
import json
import math
from datetime import UTC, datetime
from html import escape
from statistics import mean, median
from time import perf_counter

from evaluations.dataset import ROOT, load

VARIANTS = {
    "default": {},
    "exact": {"exact": True},
    "no-rerank": {"rerank": False},
    "no-graph": {"graph": False},
}


def quality(matches, evidence):
    """A hit requires the actual cited line in the returned text or attached evidence."""
    ranks = []
    for item in evidence:
        for rank, match in enumerate(matches[:5], 1):
            if match["path"] != item.path:
                continue
            for part in (
                match,
                *match.get("definitions", []),
                *match.get("imports", []),
            ):
                offset = item.line - part["line"]
                lines = part["text"].splitlines()
                if 0 <= offset < len(lines) and lines[offset].strip() == item.quote:
                    ranks.append(rank)
                    break
            else:
                continue
            break
    return {
        "hit_at_5": int(bool(ranks)),
        "mrr_at_5": 1 / min(ranks) if ranks else 0,
        "evidence_recall": len(ranks) / len(evidence),
    }


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["configuration"], []).append(row)
    result = {}
    for name, group in groups.items():
        valid = [r for r in group if "error" not in r]
        info = {"attempts": len(group), "errors": len(group) - len(valid)}
        for key in ("ms", "cached_ms"):
            times = sorted(r[key] for r in valid if key in r)
            if times:
                info["median_" + key] = round(median(times), 2)
                info["p95_" + key] = round(times[math.ceil(0.95 * len(times)) - 1], 2)
        for key in (
            "hit_at_5",
            "mrr_at_5",
            "evidence_recall",
            "cache_hit",
            "consistent",
        ):
            if valid and key in valid[0]:
                info[key] = round(mean(r[key] for r in valid), 4)
        if valid and "cached_ms" in valid[0]:
            info["median_speedup"] = round(
                median(r["ms"] / max(r["cached_ms"], 0.001) for r in valid), 2
            )
        if name.startswith(("ollama:", "groq:")):
            info["accuracy"] = round(
                sum(r.get("correct", False) for r in group) / len(group), 4
            )
            info["generation_calls"] = sum(r["calls"] for r in valid)
            measured = [
                r
                for r in valid
                if r.get("input_tokens") is not None
                and r.get("output_tokens") is not None
            ]
            info["measured_cases"] = len(measured)
            for key in ("input_tokens", "output_tokens"):
                info[key] = sum(r[key] for r in measured) if measured else None
        result[name] = info
    return result


def generator(name, timeout):
    from client import citations

    provider, _, model = name.partition(":")
    if not model:
        raise ValueError("Use ollama:MODEL or groq:MODEL")
    if provider == "groq":
        from langchain_groq import ChatGroq

        from client.agent import groq_key

        if not groq_key():
            raise ValueError("Set GROQ_API_KEY for Groq benchmarks")
        return ChatGroq(
            model=model,
            api_key=groq_key(),
            temperature=0,
            max_retries=0,
            max_tokens=320,
            timeout=timeout,
        )
    if provider != "ollama":
        raise ValueError("Unknown model provider")
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model,
        base_url="http://127.0.0.1:11434",
        temperature=0,
        reasoning=False,
        format=citations.SCHEMA,
        num_predict=320,
        client_kwargs={"timeout": timeout, "trust_env": False},
    )


async def model_trial(case, llm):
    from client.agent import grounded_answer
    from scripts.evaluate_answers import Fixture, grade

    fixture = Fixture(case)
    usage = []
    fixture.record_model = usage.append
    events = []
    start = perf_counter()
    answer, failed = await grounded_answer(
        fixture,
        llm,
        case.user_input,
        events.append,
        semantic=True,
        force_generation=True,
    )
    elapsed = (perf_counter() - start) * 1000
    if not usage:
        raise ValueError("No generation recorded")
    row = {
        "ms": elapsed,
        "calls": len(usage),
        "verified": not failed,
        "correct": grade(
            answer,
            failed,
            case.reference,
            case.evidence[0].line if case.evidence else None,
            case.fixture,
        ),
    }
    if case.abstain:
        row["correct"] = (
            failed
            and bool(events)
            and events[-1].endswith("verification: empty_claims")
        )
    for key in ("input_tokens", "output_tokens"):
        row[key] = (
            sum(u[key] for u in usage) if all(u and key in u for u in usage) else None
        )
    return row


async def retrieval_trial(case, workspace, variant):
    from servers.codebase_server import rag

    for cache in (rag._vectors, rag._rankings, rag._scores):
        cache.clear()
    start = perf_counter()
    result = await rag.search(workspace, case.user_input, **VARIANTS[variant])
    middle = perf_counter()
    repeat = await rag.search(workspace, case.user_input, **VARIANTS[variant])
    end = perf_counter()
    if result["stale_files_skipped"] or repeat["stale_files_skipped"]:
        raise ValueError("StaleIndex")
    return {
        "ms": (middle - start) * 1000,
        "cached_ms": (end - middle) * 1000,
        "cache_hit": repeat["cache_hit"],
        "consistent": repeat["matches"] == result["matches"],
        **quality(result["matches"], case.evidence),
    }


def dashboard(report):
    def table(rows):
        columns = list(dict.fromkeys(key for row in rows for key in row))
        header = "".join(f"<th>{escape(key.replace('_', ' '))}</th>" for key in columns)
        body = []
        for row in rows:
            cells = []
            for key in columns:
                value = row.get(key)
                if isinstance(value, float):
                    value = round(value, 4)
                cells.append(
                    "<td>"
                    + (escape(str(value)) if value is not None else "—")
                    + "</td>"
                )
            body.append("<tr>" + "".join(cells) + "</tr>")
        return f"<div><table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"

    overview = [
        {"configuration": name, **metrics}
        for name, metrics in report["summary"].items()
    ]
    return (
        """<!doctype html><meta charset=utf-8><title>DevPilot benchmarks</title>
<style>body{background:#101a29;color:#eaf4fc;font:16px system-ui;margin:4%}
h1,th{color:#73e2c8}div{overflow:auto}table{border-collapse:collapse;width:100%}
td,th{padding:12px;border-bottom:1px solid #354259;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}tr:hover{background:#203049}</style>
<h1>DevPilot benchmarks</h1>"""
        + f"""
<p>{escape(report["suite"])} · {len(report["cases"])} trials · Durations in milliseconds.
Rates range from 0 to 1. Missing measurements appear as —.</p>
<h2>Summary</h2>{table(overview)}<h2>Individual trials</h2>{table(report["cases"])}"""
    )


async def run(args):
    retrieval = args.suite == "retrieval"
    cases = load("retrieval" if retrieval else "answers")
    if args.case:
        cases = [c for c in cases if c.id == args.case]
    if not cases:
        raise SystemExit("Unknown case in this suite")
    cases = cases[: args.limit]
    configs = list(dict.fromkeys(args.variants if retrieval else args.models))
    folder = ROOT / ".devpilot/benchmarks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f") + ".json")
    fingerprint = hashlib.sha256(
        json.dumps([c.model_dump() for c in cases], sort_keys=True).encode()
    ).hexdigest()
    report = {
        "suite": args.suite,
        "dataset_sha256": fingerprint,
        "repeat": args.repeat,
        "configurations": configs,
        "cases": [],
    }
    if retrieval:
        from servers.codebase_server import rag
        from servers.codebase_server.workspace import Workspace

        workspace = Workspace(ROOT)
        report["embedding_model"] = rag.MODEL
        if not rag.ADVANCED and "no-rerank" in configs:
            configs.remove("no-rerank")
            print("Skipping no-rerank: advanced reranker unavailable")
        if not configs:
            raise SystemExit("No available retrieval variant")
        if not args.skip_index:

            async def progress(n, total, msg):
                print(f"{n}/{total} {msg}", flush=True)

            await rag.index(workspace, progress)
    else:
        if any(c.startswith("groq:") for c in configs):
            print("Groq receives synthetic fixture excerpts and questions.", flush=True)
        models = {name: generator(name, args.timeout) for name in configs}
    print("Report", path, flush=True)
    failed = False
    for rep in range(args.repeat):
        for i, case in enumerate(cases):
            offset = (rep + i) % len(configs)
            for name in configs[offset:] + configs[:offset]:
                row = {"id": case.id, "configuration": name, "round": rep + 1}
                try:
                    async with asyncio.timeout(args.timeout):
                        if retrieval:
                            row.update(await retrieval_trial(case, workspace, name))
                            failed |= not (row["consistent"] and row["cache_hit"])
                        else:
                            row.update(await model_trial(case, models[name]))
                except Exception as exc:  # noqa: BLE001 - retain other trials without provider payloads
                    row["error"] = type(exc).__name__
                    failed = True
                report["cases"].append(row)
                print(json.dumps(row), flush=True)
                report["summary"] = summarize(report["cases"])
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, indent=2))
                tmp.replace(path)
    path.with_suffix(".html").write_text(dashboard(report), encoding="utf8")
    print(json.dumps(report["summary"], indent=2))
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["models", "retrieval"], required=True)
    parser.add_argument(
        "--models", nargs="+", default=["ollama:llama3.2", "ollama:qwen3:8b"]
    )
    parser.add_argument(
        "--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS)
    )
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=180)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case")
    group.add_argument("--limit", type=int)
    args = parser.parse_args()
    if min(args.repeat, args.timeout, args.limit if args.limit is not None else 1) < 1:
        parser.error("Repeat, timeout and limit must be positive")
    try:
        raise SystemExit(asyncio.run(run(args)))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
