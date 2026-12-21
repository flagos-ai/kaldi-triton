"""Discover official Kaldi unit tests from module Makefiles."""

from __future__ import annotations

import os
import re
from pathlib import Path


_ASSIGN_RE = re.compile(r"^TESTFILES\s*(\+?=)\s*(.*)$")


def discover_modules(src_root: Path, module_names: list[str] | None = None) -> list[dict]:
    requested = set(module_names or [])
    discovered: list[dict] = []

    for makefile in sorted(src_root.glob("*/Makefile")):
        module_name = makefile.parent.name
        if requested and module_name not in requested:
            continue
        tests = parse_testfiles(makefile)
        discovered.append(
            {
                "module": module_name,
                "path": makefile.parent.resolve(),
                "makefile": makefile.resolve(),
                "tests": tests,
            }
        )

    return discovered


def parse_testfiles(makefile_path: Path) -> list[str]:
    logical_lines: list[str] = []
    buffer = ""

    for raw_line in makefile_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if line.endswith("\\"):
            buffer += line[:-1] + " "
            continue
        logical_lines.append(buffer + line)
        buffer = ""

    if buffer:
        logical_lines.append(buffer)

    tests: list[str] = []
    active_stack: list[bool] = [True]
    for line in logical_lines:
        stripped = _strip_comment(line).strip()
        if not stripped:
            continue
        conditional = _parse_conditional(stripped)
        if conditional is not None:
            kind, symbol = conditional
            if kind == "ifdef":
                active_stack.append(active_stack[-1] and _is_defined(symbol))
            elif kind == "ifndef":
                active_stack.append(active_stack[-1] and not _is_defined(symbol))
            elif kind == "else":
                if len(active_stack) > 1:
                    parent_active = active_stack[-2]
                    current_active = active_stack[-1]
                    active_stack[-1] = parent_active and not current_active
            elif kind == "endif":
                if len(active_stack) > 1:
                    active_stack.pop()
            continue
        if not active_stack[-1]:
            continue
        match = _ASSIGN_RE.match(stripped)
        if match is None:
            continue
        operator, payload = match.groups()
        names = payload.split()
        if operator == "=":
            tests = names
        else:
            tests.extend(names)

    return _dedupe_preserve_order(tests)


def _strip_comment(line: str) -> str:
    if "#" not in line:
        return line
    return line.split("#", 1)[0]


def _parse_conditional(line: str) -> tuple[str, str] | None:
    if line == "else":
        return ("else", "")
    if line == "endif":
        return ("endif", "")
    if line.startswith("ifdef "):
        return ("ifdef", line.split(None, 1)[1].strip())
    if line.startswith("ifndef "):
        return ("ifndef", line.split(None, 1)[1].strip())
    return None


def _is_defined(symbol: str) -> bool:
    value = os.environ.get(symbol)
    return bool(value)


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result
