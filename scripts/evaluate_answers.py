"""Exercise generation and citation verification on fixed source snippets."""
import argparse
import asyncio
import re
from types import SimpleNamespace

from langchain_ollama import ChatOllama

from client import citations
from client.agent import grounded_answer

SOURCE = """DB_ENGINE = "sqlite"
CACHE_LIMIT = 128
EMBED_DIMENSIONS = 768
DEFAULT_BRANCH = "trunk"
RETRY_LIMIT = 3
HTTP_TIMEOUT = 45
LOG_LEVEL = "warning"
SERVER_PORT = 8765
TRANSPORT = "stdio"
"""
CASES = [
    ("Which database engine is configured?", "sqlite", 1),
    ("What is the cache limit?", "128", 2),
    ("How many embedding dimensions?", "768", 3),
    ("What is the default branch?", "trunk", 4),
    ("What is the retry limit?", "3", 5),
    ("What is the HTTP timeout?", "45", 6),
    ("Which log level is configured?", "warning", 7),
    ("Which server port is configured?", "8765", 8),
    ("Which transport is selected?", "stdio", 9),
    ("Which email address receives alerts?", None, None),
    ("What string does get_color return?", "blue", 2),
    ("Which method does normalize call on its input?", "strip", 2),
]


class Fixture:
    def __init__(self, case):
        self.source = {
            10: "def get_color():\n    return 'blue'",
            11: "def normalize(value):\n    return value.strip()",
        }.get(case, SOURCE)

    async def call_tool(self, name, args):
        return SimpleNamespace(is_error=False, structured_content={"matches": [
            dict(path="settings.py", text=self.source, line=1, end_line=len(self.source.splitlines()))]})

    def record_model(self, usage):
        pass


def grade(answer, failed, value, line):
    if value is None:
        return failed and answer.startswith("Could not verify")
    return not failed and any(
        f"[settings.py:{line}-{line}]" in claim
        and re.search(rf"\b{value}\b", claim.partition("[")[0], re.I)
        for claim in answer.splitlines()
    )


async def main(limit):
    model = ChatOllama(model="llama3.2", base_url="http://127.0.0.1:11434", temperature=0,
                       format=citations.SCHEMA, reasoning=False, num_predict=320,
                       client_kwargs={"trust_env": False, "timeout": 300})
    passed = 0
    for case, (question, value, line) in enumerate(CASES[:limit]):
        answer, failed = await grounded_answer(Fixture(case), model, question, lambda _: None, semantic=True)
        ok = grade(answer, failed, value, line)
        passed += ok
        print("PASS" if ok else "FAIL", question, answer, flush=True)
    print(f"Value and citation checks including abstention: {passed}/{limit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, choices=range(1, len(CASES)+1), default=len(CASES))
    asyncio.run(main(parser.parse_args().limit))
