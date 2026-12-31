"""Exercise generation and citation verification on fixed source snippets."""
import argparse
import asyncio
import re
from types import SimpleNamespace

from langchain_ollama import ChatOllama

from client import citations
from client.agent import grounded_answer
from evaluations.dataset import ROOT, load

CASES = load("answers")


class Fixture:
    def __init__(self, case):
        self.path = case.fixture
        self.source = (ROOT / "evaluations/fixtures" / case.fixture).read_text(encoding="utf-8")

    async def call_tool(self, name, args):
        return SimpleNamespace(is_error=False, structured_content={"matches": [
            {"path": self.path, "text": self.source, "line": 1, "end_line": len(self.source.splitlines())}]})

    def record_model(self, usage):
        pass


def grade(answer, failed, value, line, path="settings.py"):
    if value is None:
        return failed and answer.startswith(("Could not verify", "No claims verified"))
    return not failed and any(
        f"[{path}:{line}-{line}]" in claim
        and re.search(rf"\b{value}\b", claim.partition("[")[0], re.IGNORECASE)
        for claim in answer.splitlines()
    )


async def main(limit):
    model = ChatOllama(model="llama3.2", base_url="http://127.0.0.1:11434", temperature=0,
                       format=citations.SCHEMA, reasoning=False, num_predict=320,
                       client_kwargs={"trust_env": False, "timeout": 300})
    passed = 0
    for case in CASES[:limit]:
        question, value = case.user_input, case.reference
        line = case.evidence[0].line if case.evidence else None
        answer, failed = await grounded_answer(Fixture(case), model, question, lambda _: None, semantic=True)
        ok = grade(answer, failed, value, line, case.fixture)
        passed += ok
        print("PASS" if ok else "FAIL", question, answer, flush=True)
    print(f"Value and citation checks including abstention: {passed}/{limit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, choices=range(1, len(CASES)+1), default=len(CASES))
    asyncio.run(main(parser.parse_args().limit))
