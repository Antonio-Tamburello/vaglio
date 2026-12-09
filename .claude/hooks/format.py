#!/usr/bin/env python3
"""PostToolUse hook: format and lint the file Claude just edited.

Only the touched file, so it takes a moment instead of a full-repo run.
Formatting problems are fixed silently. Lint errors that cannot be fixed
automatically are reported with exit code 2: Claude sees them right away and
fixes them in the same turn, instead of discovering them in CI.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def commands_for(path: Path, root: Path) -> list[tuple[list[str], Path]]:
    """Commands to run for this file, each with its working directory. Python only."""
    rel = path.relative_to(root) if path.is_absolute() else path
    if rel.suffix != ".py":
        return []
    return [
        (["uv", "run", "ruff", "format", str(rel)], root),
        (["uv", "run", "ruff", "check", "--fix", str(rel)], root),
    ]


def main() -> int:
    try:
        event: dict[str, Any] = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    file_path = str((event.get("tool_input") or {}).get("file_path", ""))
    if not file_path:
        return 0

    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path.cwd()))
    path = Path(file_path)
    if path.is_absolute() and root not in path.parents:
        return 0  # outside the repository

    problems: list[str] = []
    for command, cwd in commands_for(path, root):
        if shutil.which(command[0]) is None:
            continue  # tool not installed yet: CI will catch it
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            problems.append(f"$ {' '.join(command)}\n{result.stdout}{result.stderr}".strip())

    if problems:
        print(
            "Lint errors in the file you just edited:\n\n" + "\n\n".join(problems), file=sys.stderr
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
