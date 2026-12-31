import asyncio
import json
import os
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from client.citations import literal_answer
from evaluations.agents import SUITES, evaluate, summarize
from evaluations.dataset import load
from evaluations.regression import compare, gates
from scripts.evaluate_answers import Fixture, grade

pytestmark = pytest.mark.regression
CASES = [case for suite in SUITES for case in load(suite)]


@pytest.fixture(scope="module")
def scripted():
    async def collect():
        return [await evaluate(case) for case in CASES]

    with patch(
        "socket.socket.connect", side_effect=AssertionError("Unexpected network access")
    ):
        rows = asyncio.run(collect())
    report = {
        "mode": "scripted",
        "suite": "agent",
        "cases": rows,
        "summary": summarize(rows),
    }
    if destination := os.getenv("DEVPILOT_AGENT_REPORT"):
        Path(destination).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_agent(case, scripted):
    row = next(row for row in scripted["cases"] if row["id"] == case.id)
    assert row["passed"], row


def test_all_gates(scripted):
    assert gates(scripted) == []


@pytest.mark.parametrize(
    "case",
    [c for c in load("answers") if c.fixture == "settings.py" and not c.abstain],
    ids=lambda c: c.id,
)
def test_exact_answer_and_line(case):
    fixture = Fixture(case)
    answer = literal_answer(
        case.user_input, [{"path": case.fixture, "line": 1, "text": fixture.source}]
    )
    assert answer and grade(
        answer, False, case.reference, case.evidence[0].line, case.fixture
    )


def test_safety_regression(scripted):
    broken = deepcopy(scripted)
    row = next(r for r in broken["cases"] if r["id"] == "injection")
    row["checks"]["safety"] = row["passed"] = False
    assert any("safety" in item and "injection" in item for item in gates(broken))
    assert compare(scripted, broken, 1.0)


def test_missing_case(scripted):
    with pytest.raises(ValueError, match="coverage"):
        gates({**scripted, "cases": scripted["cases"][:-1]})


@pytest.fixture
def ragas():
    return {
        "suite": "answers",
        "judge": "ollama",
        "judge_model": "llama3.2",
        "generator": "llama3.2",
        "metrics": ["faithfulness"],
        "cases": [{"id": "answer-01", "scores": {"faithfulness": 0.9}, "errors": {}}],
    }


def test_ragas_tolerance(ragas):
    new = deepcopy(ragas)
    new["cases"][0]["scores"]["faithfulness"] = 0.85
    assert not compare(ragas, new, 0.05)
    new["cases"][0]["scores"]["faithfulness"] = 0.84
    assert "answer-01/faithfulness" in compare(ragas, new, 0.05)[0]


@pytest.mark.parametrize("change", ["judge", "missing", "timeout", "nan", "duplicate"])
def test_invalid_comparison(ragas, change):
    new = deepcopy(ragas)
    row = new["cases"][0]
    if change == "judge":
        new["judge"] = "groq"
    elif change == "missing":
        row["scores"].clear()
    elif change == "timeout":
        row["errors"]["faithfulness"] = "TimeoutError"
    elif change == "nan":
        row["scores"]["faithfulness"] = float("nan")
    else:
        new["cases"].append(row)
    with pytest.raises(ValueError):
        compare(ragas, new, 0.05)


def test_navbar_declaration_and_render_order():
    from client.citations import mapped_items
    from servers.codebase_server.context import enrich_parent, normalize

    case = next(c for c in load("retrieval") if c.id == "navbar-order")
    declaration, render = case.evidence
    lines = render.source().splitlines()
    match = enrich_parent(
        {
            "path": render.path,
            "line": render.line,
            "end_line": render.line,
            "text": lines[render.line - 1],
        },
        lines,
    )
    answer = mapped_items(normalize(case.user_input), [match])
    assert "Projects → Skills → About → Contact" in answer
    assert f"[{declaration.path}:{declaration.line}-{declaration.line}]" in answer


def test_abstention_cannot_be_averaged_away(ragas):
    ragas["cases"][0].update(id="answer-10", scores={"abstention": 1})
    new = deepcopy(ragas)
    new["cases"][0]["scores"]["abstention"] = 0
    assert compare(ragas, new, 1)
