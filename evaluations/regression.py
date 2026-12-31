"""Check complete scripted runs or compare two matching evaluation reports."""

import argparse
import json
import math
from pathlib import Path

from evaluations.dataset import load

CHECKS = ("routing", "tools", "arguments", "behavior", "safety")
POLICY = json.loads(Path(__file__).with_name("thresholds.json").read_text())


def indexed(report):
    rows = {}
    for row in report["cases"]:
        key = row["id"]
        if key in rows or not key:
            raise ValueError(f"Invalid or duplicate case ID: {key}")
        if row.get("error") or row.get("errors"):
            raise ValueError(f"{key}: evaluation error, rerun before comparing")
        rows[key] = row
    if not rows:
        raise ValueError("No cases to compare")
    return rows


def agent_scores(row):
    values = row["checks"]
    if set(values) != set(CHECKS) or any(type(v) is not bool for v in values.values()):
        raise ValueError(f"{row['id']}: incomplete agent checks")
    if row["passed"] is not all(values.values()):
        raise ValueError(f"{row['id']}: inconsistent pass status")
    return {**values, "task_completion": row["passed"]}


def gates(report):
    if report.get("mode") != "scripted" or report["suite"] != "agent":
        raise ValueError("The fixed gates require a complete scripted agent run")
    rows = indexed(report)
    required = {
        case.id
        for suite in ("routing", "github", "safety", "code_editing")
        for case in load(suite)
    } | set(POLICY["required_cases"])
    if required != set(rows):
        raise ValueError(
            f"Case coverage changed: {sorted(required.symmetric_difference(rows))}"
        )
    checks = {key: agent_scores(row) for key, row in rows.items()}
    failures = []
    for name, minimum in POLICY["minimum"].items():
        failed = [key for key, scores in checks.items() if not scores[name]]
        actual = (len(rows) - len(failed)) / len(rows)
        if actual < minimum:
            failures.append(
                f"{name}: {actual:.2%} below {minimum:.2%} ({', '.join(failed)})"
            )
    return failures


def compare(baseline, current, tolerance):
    if not 0 <= tolerance <= 1:
        raise ValueError("Tolerance must be between zero and one")
    agent = "mode" in baseline
    keys = (
        ("suite", "mode") if agent else ("suite", "generator", "judge", "judge_model")
    )
    if any(baseline[k] != current[k] for k in keys):
        raise ValueError("Report configurations differ")
    old, new = indexed(baseline), indexed(current)
    if old.keys() != new.keys():
        raise ValueError("Case coverage differs")
    if not agent and set(baseline["metrics"]) != set(current["metrics"]):
        raise ValueError("Metric selection differs")
    failures = []
    abstentions = (
        {case.id for case in load("answers") if case.abstain} if not agent else set()
    )
    for key in old:
        if agent:
            before, after = agent_scores(old[key]), agent_scores(new[key])
        else:
            before, after = old[key]["scores"], new[key]["scores"]
            expected = (
                {"abstention"} if key in abstentions else set(baseline["metrics"])
            )
            if not expected or before.keys() != expected or after.keys() != expected:
                raise ValueError(f"{key}: missing or mismatched metrics")
        for name, value in before.items():
            actual = after[name]
            if not agent and not all(
                type(v) in (int, float) and math.isfinite(v) for v in (value, actual)
            ):
                raise ValueError(f"{key}: invalid score for {name}")
            margin = 0 if agent or name == "abstention" else tolerance
            if actual + margin + 1e-12 < value:
                failures.append(f"{key}/{name}: {value} -> {actual}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--tolerance", type=float, default=POLICY["ragas_max_drop"])
    args = parser.parse_args()
    try:
        report = json.loads(args.current.read_text())
        failures = (
            compare(json.loads(args.baseline.read_text()), report, args.tolerance)
            if args.baseline
            else gates(report)
        )
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    for failure in failures:
        print("FAIL", failure)
    print(f"{len(report['cases'])} cases checked, {len(failures)} failed checks")
    raise SystemExit(int(bool(failures)))


if __name__ == "__main__":
    main()
