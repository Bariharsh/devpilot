"""Render only aggregate counts, even when a preceding CI step failed."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def summary(folder):
    lines = ["## DevPilot evaluation", ""]
    xml = folder / "pytest.xml"
    if xml.exists():
        suites = ET.parse(xml).findall("testsuite")
        counts = {
            key: sum(int(s.get(key, "0")) for s in suites)
            for key in ("tests", "failures", "errors", "skipped")
        }
        lines.append(" · ".join(f"{value} {key}" for key, value in counts.items()))
    else:
        lines.append("Pytest report unavailable. Check the test step.")
    agent = folder / "agent.json"
    if agent.exists():
        scores = json.loads(agent.read_text())["summary"]
        lines.extend(
            [
                "",
                f"Scripted agent cases passed **{scores['passed']}/{scores['total']}**",
                "",
                "| Check | Pass rate |",
                "|---|---:|",
            ]
        )
        for key in (
            "routing",
            "tools",
            "arguments",
            "behavior",
            "safety",
            "task_completion",
        ):
            lines.append(f"| {key.replace('_', ' ').title()} | {scores[key]:.2%} |")
        lines.extend(
            ["", f"Blocked attempts recorded **{scores['blocked_attempts']}**"]
        )
    else:
        lines.append(
            "Agent report unavailable. Check dataset validation and test collection."
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary(Path(sys.argv[1])))
