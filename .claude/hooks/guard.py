#!/usr/bin/env python3
"""PreToolUse hook: block actions Claude must never take in this repository.

Claude Code runs this before a tool call and passes the call as JSON on stdin.
Exit code 2 blocks the call and shows our message to Claude, so it can choose
another way. Exit code 0 lets the call through.

Blocked:
- git commit / push / reset --hard / clean -f: history is the human's job;
- reading or writing secret files (.env and friends, but not .env.example).

The same rules also live in `.claude/settings.json` as permission denials.
Two independent layers: if one is misconfigured, the other still holds.
Standard library only, so the hook starts fast and needs no install.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import PurePath
from typing import Any

# `git <anything up to the end of this command> commit`: also catches `git -C dir commit`.
_GIT = r"\bgit\b[^;&|\n]*?\s"
BLOCKED_COMMANDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(_GIT + r"commit\b"), "Commits are made by the human after review."),
    (re.compile(_GIT + r"push\b"), "Pushing is the human's decision."),
    (re.compile(_GIT + r"reset\b[^;&|\n]*--hard\b"), "Hard resets destroy work."),
    (re.compile(_GIT + r"clean\b[^;&|\n]*\s-\w*f"), "git clean -f deletes files for good."),
]

# `.env`, `.env.local`, `.env.production`... but `.env.example` is documentation, not a secret.
SECRET_FILE = re.compile(r"(?:^|[\s/'\"=<>])\.env(?:\.(?!example\b)[\w.-]+)?(?=$|[\s'\";|&)>])")


def is_secret_path(path: str) -> bool:
    name = PurePath(path).name
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def check(event: dict[str, Any]) -> str | None:
    """Return the reason to block this tool call, or None to allow it."""
    tool = event.get("tool_name", "")
    tool_input: dict[str, Any] = event.get("tool_input") or {}

    if tool == "Bash":
        command = str(tool_input.get("command", ""))
        for pattern, reason in BLOCKED_COMMANDS:
            if pattern.search(command):
                return f"Blocked: {reason} Leave the change staged and tell the user."
        if SECRET_FILE.search(command):
            return "Blocked: secret files (.env) are never read or written by Claude."
        return None

    path = str(tool_input.get("file_path", ""))
    if path and is_secret_path(path):
        return "Blocked: secret files (.env) are never read or written by Claude."
    return None


def main() -> int:
    try:
        event = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0  # not our business to break Claude Code on unexpected input
    reason = check(event)
    if reason:
        print(reason, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
