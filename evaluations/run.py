"""Run DevPilot against controlled cases and score its responses with RAGAS."""

import argparse
import asyncio
import json
import math
import os
import re
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from statistics import mean

from dotenv import dotenv_values

from evaluations.dataset import ROOT, load

FIELDS = {
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "answer_relevancy": ("user_input", "response"),
    "context_precision": ("user_input", "reference", "retrieved_contexts"),
    "context_recall": ("user_input", "reference", "retrieved_contexts"),
    "answer_correctness": ("user_input", "response", "reference"),
    "semantic_similarity": ("response", "reference"),
}


def metrics(local, judge, model, sync_local):
    import instructor
    from ragas.embeddings.openai_provider import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
        SemanticSimilarity,
    )

    embeddings = OpenAIEmbeddings(client=local, model="all-minilm")
    llm = llm_factory(
        model,
        client=judge,
        adapter="instructor",
        mode=instructor.Mode.JSON_SCHEMA if judge is local else instructor.Mode.JSON,
        temperature=0,
    )
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
        "semantic_similarity": SemanticSimilarity(
            embeddings=OpenAIEmbeddings(client=sync_local, model="all-minilm")
        ),
    }


class Capture:
    """Keep the last retrieval used by grounded_answer, including citation repair."""

    def __init__(self, client):
        self.client = client
        self.contexts = []

    async def call_tool(self, name, args):
        result = await self.client.call_tool(name, args)
        if not result.is_error:
            self.contexts = [
                "\n".join(
                    part["text"]
                    for part in [
                        match,
                        *match.get("imports", []),
                        *match.get("definitions", []),
                    ]
                )
                for match in result.structured_content["matches"][:5]
            ]
        return result

    def record_model(self, usage):
        self.client.record_model(usage)


async def score(sample, selected, timeout):
    scores, errors = {}, {}
    for name, metric in selected.items():
        inputs = {field: sample[field] for field in FIELDS[name]}
        print(f"Scoring {name}", flush=True)
        try:
            async with asyncio.timeout(timeout):
                value = float((await metric.ascore(**inputs)).value)
            if not math.isfinite(value):
                raise ValueError("Non-finite metric")
            scores[name] = value
        except Exception as exc:  # noqa: BLE001 - isolate provider failures without exporting messages
            errors[name] = type(exc).__name__
    return scores, errors


def summary(rows):
    names = sorted({key for row in rows for key in row["scores"]})
    result = {}
    for name in names:
        values = [r["scores"][name] for r in rows if name in r["scores"]]
        result[name] = {"mean": mean(values), "count": len(values)}
    return result


async def run(args, cases):
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from langchain_ollama import ChatOllama
    from openai import AsyncOpenAI, OpenAI

    from client import citations, telemetry
    from client.agent import grounded_answer
    from client.connection import connect
    from client.runtime import Runtime
    from scripts.evaluate_answers import Fixture

    model = args.judge_model or (
        "llama3.2" if args.judge == "ollama" else "openai/gpt-oss-120b"
    )
    rows = []
    folder = ROOT / ".devpilot/evaluations"
    folder.mkdir(parents=True, exist_ok=True)
    report = folder / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f") + ".json")
    async with AsyncExitStack() as stack:
        local = await stack.enter_async_context(
            AsyncOpenAI(
                base_url="http://127.0.0.1:11434/v1", api_key="ollama", max_retries=0
            )
        )
        # RAGAS 0.4 uses synchronous embed_text for similarity and async for the other metrics.
        sync_local = stack.enter_context(
            OpenAI(
                base_url="http://127.0.0.1:11434/v1",
                api_key="ollama",
                timeout=args.timeout,
                max_retries=0,
            )
        )
        judge = local
        if args.judge == "groq":
            key = os.getenv("GROQ_API_KEY") or dotenv_values(ROOT / ".env").get(
                "GROQ_API_KEY"
            )
            if not key:
                raise SystemExit("Set GROQ_API_KEY to use the Groq judge.")
            print(
                "Groq will receive questions, references, responses and retrieved source.",
                flush=True,
            )
            judge = await stack.enter_async_context(
                AsyncOpenAI(
                    base_url="https://api.groq.com/openai/v1",
                    api_key=key,
                    max_retries=0,
                )
            )
        available = metrics(local, judge, model, sync_local)
        selected = {name: available[name] for name in args.metrics}
        stack.enter_context(telemetry.tracing(args.langfuse, ROOT / ".env"))
        runtime = None
        if args.suite == "retrieval":
            session, _ = await stack.enter_async_context(connect(workspace=ROOT))
            runtime = Runtime(session, lambda _: None)
            runtime.workspace = ROOT
            indexed = await runtime.call_tool("index_workspace", {})
            if indexed.is_error:
                raise SystemExit(
                    "Index failed. Check DevPilot PostgreSQL and local embedding models."
                )
        generator = ChatOllama(
            model=args.model,
            temperature=0,
            format=citations.SCHEMA,
            reasoning=False,
            num_predict=320,
            base_url="http://127.0.0.1:11434",
            client_kwargs={"trust_env": False, "timeout": args.timeout},
            callbacks=telemetry.callbacks("ollama"),
        )

        @telemetry.request("evaluation")
        async def evaluate(case, row):
            source = Capture(runtime or Fixture(case))
            answer, failed = await grounded_answer(
                source, generator, case.user_input, lambda _: None, semantic=True
            )
            if case.abstain:
                if failed and not answer.startswith("No claims verified"):
                    raise RuntimeError("Generation failed")
                row["scores"]["abstention"] = float(failed)
            elif failed:
                row["errors"]["answer"] = "UnverifiedOrUnavailable"
            else:
                response = re.sub(r" \[[^\n]+?:\d+-\d+\]", "", answer)
                sample = {
                    "user_input": case.user_input,
                    "response": response,
                    "retrieved_contexts": source.contexts,
                    "reference": case.reference,
                }
                row["scores"], row["errors"] = await score(
                    sample, selected, args.timeout
                )
            if args.langfuse:
                client = telemetry._active_client()
                if client:
                    row["trace_id"] = client.get_current_trace_id()
                    for name, value in row["scores"].items():
                        client.score_current_trace(name="devpilot." + name, value=value)
            return None, bool(row["errors"])

        for case in cases:
            row = {"id": case.id, "scores": {}, "errors": {}}
            try:
                await evaluate(case, row)
            except Exception as exc:  # noqa: BLE001 - isolate provider failures without exporting messages
                row["errors"]["case"] = type(exc).__name__
            rows.append(row)
            print(json.dumps(row), flush=True)
            report.write_text(
                json.dumps(
                    {
                        "suite": args.suite,
                        "generator": args.model,
                        "judge": args.judge,
                        "judge_model": model,
                        "metrics": args.metrics,
                        "cases": rows,
                        "summary": summary(rows),
                    },
                    indent=2,
                )
            )
    print("Report", report)
    print(json.dumps(summary(rows), indent=2))
    return int(any(row["errors"] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    behavior = ("agent", "routing", "github", "code_editing", "safety")
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--suite")
    if selector.parse_known_args()[0].suite in behavior:
        from evaluations.agents import main as agent_main

        return agent_main()
    parser.add_argument("--suite", choices=["answers", "retrieval", *behavior], default="answers")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case")
    group.add_argument("--limit", type=int)
    parser.add_argument("--model", default="llama3.2")
    parser.add_argument("--judge", choices=["ollama", "groq"], default="ollama")
    parser.add_argument("--judge-model")
    parser.add_argument(
        "--metrics", nargs="+", choices=list(FIELDS), default=list(FIELDS)
    )
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--langfuse", action="store_true")
    args = parser.parse_args()
    if args.timeout < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive timeout and limit values")
    cases = [c for c in load(args.suite) if not args.case or c.id == args.case][
        : args.limit
    ]
    if not cases:
        parser.error("Unknown case in selected suite")
    raise SystemExit(asyncio.run(run(args, cases)))


if __name__ == "__main__":
    main()
