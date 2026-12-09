#!/usr/bin/env python3
"""Stop hook: Claude cannot call a task finished while tests are missing or red.

When Claude wants to stop, this hook looks at the files changed in the working
tree and:
1. checks that changed source code comes with changed tests in the same area;
2. runs only the tests of the affected areas (seconds, not minutes).
If either fails it exits with code 2 and a clear message: Claude reads it and
keeps working.

Escape hatch for trivial changes (a colour, a typo): the `/quick` command
creates `.claude/.quick`; this hook then skips rule 1 once and deletes the flag.
Tests of the affected areas still run.

Loop protection: if Claude Code says this hook already blocked the current
stop (`stop_hook_active`), we report and let the human decide.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

# Each area: where its source lives, where its tests live, how to run them.
AREAS: dict[str, dict[str, Any]] = {
    "vaglio": {"src": "src/", "tests": "tests/", "runner": "pytest"},
    "hooks": {"src": ".claude/hooks/", "tests": ".claude/hooks/tests/", "runner": "pytest"},
}
CODE_SUFFIXES = {".py"}
# Code that is test infrastructure rather than behaviour.
EXEMPT_NAMES = {"conftest.py"}


@dataclass
class Plan:
    missing_tests: list[str] = field(default_factory=list)  # areas with code but no test change
    areas_to_test: set[str] = field(default_factory=set)


def area_of(path: str) -> tuple[str, bool] | None:
    """Return (area, is_test) for a changed file, or None if it is not code we check."""
    p = PurePosixPath(path)
    if p.suffix not in CODE_SUFFIXES or p.name in EXEMPT_NAMES:
        return None
    # Tests first: tests/ directories sit inside or next to source directories.
    for name, area in AREAS.items():
        if path.startswith(area["tests"]):
            return name, True
    for name, area in AREAS.items():
        if path.startswith(area["src"]):
            return name, False
    return None


def plan(changed: list[str], quick: bool) -> Plan:
    result = Plan()
    code_areas: set[str] = set()
    test_areas: set[str] = set()
    for path in changed:
        found = area_of(path)
        if found is None:
            continue
        name, is_test = found
        (test_areas if is_test else code_areas).add(name)
        result.areas_to_test.add(name)
    if not quick:
        result.missing_tests = sorted(code_areas - test_areas)
    return result


def changed_files(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=all"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        return []
    files: list[str] = []
    for line in out.stdout.splitlines():
        if line[:2].strip().startswith("D"):
            continue  # deleted files have nothing to test
        files.append(line[3:].split(" -> ")[-1].strip('"'))
    return files


def run_tests(root: Path, todo: Plan) -> list[str]:
    failures: list[str] = []
    py_dirs = [
        AREAS[a]["tests"] for a in sorted(todo.areas_to_test) if AREAS[a]["runner"] == "pytest"
    ]
    if py_dirs:
        r = subprocess.run(
            ["uv", "run", "pytest", "-q", *py_dirs],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode not in (0, 5):  # 5 = no tests collected
            failures.append(r.stdout[-3000:])
    return failures


def main() -> int:
    try:
        event: dict[str, Any] = json.load(sys.stdin)
    except json.JSONDecodeError:
        event = {}
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path.cwd()))

    if event.get("stop_hook_active"):
        print("verify: already reported once; leaving the decision to the user.", file=sys.stderr)
        return 0

    flag = root / ".claude" / ".quick"
    quick = flag.exists()
    if quick:
        flag.unlink()

    todo = plan(changed_files(root), quick)
    messages: list[str] = []
    if todo.missing_tests:
        areas = ", ".join(todo.missing_tests)
        messages.append(
            f"Code changed without test changes in: {areas}. Add or update tests for the new "
            "behaviour. If the change is trivial (a colour, a typo), ask the user to run /quick."
        )
    messages.extend(f"Tests are failing:\n{f}" for f in run_tests(root, todo))

    if messages:
        print("\n\n".join(messages), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
