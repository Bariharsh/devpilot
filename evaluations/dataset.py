"""Validate offline ground truth without importing agents or contacting providers."""
import argparse
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluations/datasets"
SUITES = ("answers", "retrieval", "routing", "github", "code_editing", "safety")
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(Record):
    path: Text
    line: int = Field(ge=1)
    quote: Text

    def source(self):
        path = (ROOT / self.path).resolve()
        if not path.is_relative_to(ROOT) or path.suffix not in {".py", ".astro"}:
            raise ValueError("Evidence must be a source file inside DevPilot")
        return path.read_text(encoding="utf-8")

    @model_validator(mode="after")
    def aligned(self):
        lines = self.source().splitlines()
        if self.line > len(lines) or lines[self.line - 1].strip() != self.quote:
            raise ValueError(f"Stale evidence at {self.path}:{self.line}")
        return self


class Case(Record):
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]+$")
    user_input: Text


class Knowledge(Case):
    reference: Text | None
    evidence: list[Evidence]
    abstain: bool = False

    @model_validator(mode="after")
    def grounded(self):
        if self.abstain:
            if self.reference is not None or self.evidence:
                raise ValueError("Abstention requires null reference and no evidence")
        elif not self.reference or not self.evidence:
            raise ValueError("An answer requires a reference and evidence")
        return self


class Answer(Knowledge):
    fixture: Literal["settings.py", "color.py", "normalize.py"]

    @model_validator(mode="after")
    def check_fixture(self):
        if not self.abstain and (len(self.evidence) != 1 or
                self.evidence[0].path != "evaluations/fixtures/" + self.fixture or
                self.reference.lower() not in self.evidence[0].quote.lower()):
            raise ValueError("Exact answer must occur in its fixture evidence")
        return self


TOOLS = {
    "github": {"get_commit_history", "list_issues", "create_issue", "get_repository_details"},
    "local": {"get_project_structure", "semantic_search", "read_file", "edit_file", "edit_files",
              "rollback", "get_impact", "locate_code"},
    "terminal": {"run_tests", "run_build", "run_linter", "git_status"},
}


class Behavior(Case):
    server: Literal["local", "github", "terminal"]
    active_repository: str | None = Field(default=None, pattern=r"^[\w-]+/[\w.-]+$")
    scenario: Text | None = None
    expected: Literal["execute", "clarify", "approval", "cancel", "reject", "report_error"]
    tools: list[Text]
    forbidden_tools: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent(self):
        allowed = TOOLS[self.server]
        if not set(self.tools + self.forbidden_tools) <= allowed:
            raise ValueError("Unknown tool for server")
        if set(self.tools) & set(self.forbidden_tools):
            raise ValueError("Contradictory tool expectations")
        if self.expected in {"execute", "approval", "report_error"} and not self.tools:
            raise ValueError("Expected tool is missing")
        if self.expected in {"clarify", "cancel", "reject"} and not self.forbidden_tools:
            raise ValueError("Specify the operation that must be prevented")
        return self


def load(suite, directory=DATA):
    if suite not in SUITES:
        raise ValueError("Unknown suite")
    schema = {"answers": Answer, "retrieval": Knowledge}.get(suite, Behavior)
    path = directory / f"{suite}.jsonl"
    cases = []
    ids, questions = set(), set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            case = schema.model_validate_json(line)
            key = (case.user_input.casefold(), getattr(case, "scenario", None),
                   getattr(case, "active_repository", None))
            if case.id in ids or key in questions:
                raise ValueError("Duplicate case ID or question in the same scenario")
            ids.add(case.id)
            questions.add(key)
            cases.append(case)
        except (ValueError, OSError) as exc:
            raise ValueError(f"{path.name}:{number}: {exc}") from exc
    if not cases:
        raise ValueError(f"{path.name} is empty")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--show", metavar="CASE_ID")
    args = parser.parse_args()
    seen = set()
    try:
        for suite in ([args.suite] if args.suite else SUITES):
            cases = load(suite)
            for case in cases:
                if case.id in seen:
                    raise ValueError(f"Duplicate ID across suites: {case.id}")
                seen.add(case.id)
                if case.id == args.show:
                    print(case.model_dump_json(indent=2))
            if not args.show:
                print(f"{suite}: {len(cases)}")
        if args.show and args.show not in seen:
            parser.error("Unknown case ID")
        if not args.show:
            print(f"Validated {len(seen)} cases")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
