"""Tests for the Claude Code hooks.

A broken hook is worse than no hook: it either blocks good work or lets bad
work through without anyone noticing. So the hooks are tested like product code.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

HOOKS = Path(__file__).resolve().parent.parent


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"hook_{name}", HOOKS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


guard = _load("guard")
fmt = _load("format")
verify = _load("verify")


def _bash(command: str) -> dict[str, object]:
    return {"tool_name": "Bash", "tool_input": {"command": command}}


# ------------------------------------------------------------------ guard ----


@pytest.mark.parametrize(
    "command",
    [
        "git commit -m 'wip'",
        "git -C repo commit --amend",
        "git push origin main",
        "git reset --hard HEAD~1",
        "git clean -fd",
        "cat .env",
        "source .env.local",
        "echo KEY=1 >> .env",
    ],
)
def test_guard_blocks_dangerous_commands(command: str) -> None:
    assert guard.check(_bash(command)) is not None


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        "git diff --staged",
        "git add -p",
        "cp .env.example .env.example.bak",
        "cat .env.example",
        "uv run pytest",
        "grep -r environment docs/",
    ],
)
def test_guard_allows_normal_work(command: str) -> None:
    assert guard.check(_bash(command)) is None


@pytest.mark.parametrize("path", [".env", "/repo/.env", "config/.env.production"])
def test_guard_blocks_file_tools_on_secret_files(path: str) -> None:
    event = {"tool_name": "Read", "tool_input": {"file_path": path}}
    assert guard.check(event) is not None


def test_guard_allows_the_example_file() -> None:
    event = {"tool_name": "Edit", "tool_input": {"file_path": "/repo/.env.example"}}
    assert guard.check(event) is None


def test_guard_exit_codes_follow_the_claude_code_protocol() -> None:
    blocked = subprocess.run(
        [sys.executable, str(HOOKS / "guard.py")],
        input=json.dumps(_bash("git push")),
        capture_output=True,
        text=True,
        check=False,
    )
    allowed = subprocess.run(
        [sys.executable, str(HOOKS / "guard.py")],
        input=json.dumps(_bash("git status")),
        capture_output=True,
        text=True,
        check=False,
    )

    assert blocked.returncode == 2
    assert "Blocked" in blocked.stderr
    assert allowed.returncode == 0


# ----------------------------------------------------------------- format ----


def test_format_runs_ruff_on_python_files() -> None:
    commands = fmt.commands_for(Path("src/vaglio/x.py"), Path("/repo"))
    assert [c[0][:3] for c in commands] == [["uv", "run", "ruff"], ["uv", "run", "ruff"]]


def test_format_ignores_files_it_does_not_know() -> None:
    assert fmt.commands_for(Path("LICENSE"), Path("/repo")) == []
    assert fmt.commands_for(Path("README.md"), Path("/repo")) == []


# ----------------------------------------------------------------- verify ----


def test_verify_requires_tests_when_code_changes() -> None:
    todo = verify.plan(["src/vaglio/settings.py"], quick=False)
    assert todo.missing_tests == ["vaglio"]
    assert todo.areas_to_test == {"vaglio"}


def test_verify_is_satisfied_by_tests_in_the_same_area() -> None:
    todo = verify.plan(["src/vaglio/retrieval.py", "tests/test_retrieval.py"], quick=False)
    assert todo.missing_tests == []


def test_verify_does_not_accept_tests_from_another_area() -> None:
    todo = verify.plan([".claude/hooks/guard.py", "tests/test_retrieval.py"], quick=False)
    assert todo.missing_tests == ["hooks"]


def test_verify_ignores_docs_prompts_and_config() -> None:
    todo = verify.plan(
        ["README.md", "prompts/answer-v1.md", "pyproject.toml", "docs/percorso/01.md"],
        quick=False,
    )
    assert todo.missing_tests == []
    assert todo.areas_to_test == set()


def test_verify_quick_skips_the_rule_but_still_tests_the_area() -> None:
    todo = verify.plan(["src/vaglio/cli.py"], quick=True)
    assert todo.missing_tests == []
    assert todo.areas_to_test == {"vaglio"}


def test_verify_stops_insisting_after_one_block(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(HOOKS / "verify.py")],
        input=json.dumps({"stop_hook_active": True}),
        capture_output=True,
        text=True,
        check=False,
        env={"CLAUDE_PROJECT_DIR": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0
