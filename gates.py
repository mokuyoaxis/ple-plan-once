"""Deterministic delivery checks for the plan-once harness.

These checks do not call a model. A clean list means "nothing obvious is wrong",
not "the engineering answer is correct".
"""

from __future__ import annotations

import os
import re

SCRATCH_EXTS = {".tmp", ".temp", ".pyc", ".pyo", ".bak", ".swp"}
SCRATCH_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def normalize_relpath(path: str, workdir: str = "/app") -> str:
    """Normalize a deliverable path to a clean relative path under workdir."""
    p = path.strip().strip("`'\"()[]<>.,;:")
    if not p:
        return ""
    wd = workdir.rstrip("/")
    if wd and p.startswith(wd + "/"):
        p = p[len(wd) + 1 :]
    elif p.startswith("/app/"):
        p = p[len("/app/") :]
    p = p.lstrip("./")
    return os.path.normpath(p) if p else ""


def is_scratch_path(path: str) -> bool:
    """Return True if path looks like an obvious temporary/cache artifact."""
    norm = path.strip().lstrip("./")
    if not norm:
        return True
    parts = norm.split("/")
    if any(part in SCRATCH_PARTS for part in parts):
        return True
    _, ext = os.path.splitext(parts[-1].lower())
    return ext in SCRATCH_EXTS


def parse_find_sizes(output: str) -> dict[str, int]:
    """Parse `find -printf '%P\\t%s'` lines into {relative path: size}."""
    found: dict[str, int] = {}
    for line in output.splitlines():
        if "\t" not in line:
            continue
        path, _, size = line.rpartition("\t")
        path = path.strip().lstrip("./")
        if not path:
            continue
        try:
            found[path] = int(size.strip())
        except ValueError:
            continue
    return found


def parse_paths(output: str) -> set[str]:
    return {line.strip().lstrip("./") for line in output.splitlines() if line.strip()}


def _is_deliverables_heading(stripped: str) -> bool:
    heading = stripped.strip("*").strip()
    return bool(re.match(r"^(?:#+\s*)?deliverables\s*:?\s*$", heading, re.IGNORECASE))


def extract_planned_deliverables(plan_text: str, workdir: str = "/app") -> list[str]:
    """Extract explicit file paths from a DELIVERABLES: section in the plan.

    Only returns paths that look like concrete files (contain a file extension)
    and have no wildcards or spaces, to avoid false positives.
    """
    if not plan_text:
        return []
    lines = plan_text.splitlines()
    in_section = False
    raw_items: list[str] = []
    for line in lines:
        stripped = line.strip()
        if _is_deliverables_heading(stripped):
            in_section = True
            continue
        if in_section:
            if not stripped:
                if raw_items:
                    break
                continue
            if re.match(r"^(?:#+\s*|[A-Z][A-Z _-]+:\s*)$", stripped):
                break
            item = re.sub(r"^(?:[-*]|\d+[.)])\s*", "", stripped)
            bt = re.search(r"`([^`]+)`", item)
            candidate = bt.group(1) if bt else item.split()[0]
            raw_items.append(candidate)

    result: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        norm = normalize_relpath(raw, workdir=workdir)
        if not norm or norm.startswith("..") or " " in norm or "*" in norm or "?" in norm:
            continue
        _, ext = os.path.splitext(norm)
        if not ext or len(ext) > 10:
            continue
        if norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def diff_issues(
    before: dict[str, int],
    after: dict[str, int],
    new_symlinks: list[str],
    tool_writes: list[str],
    listing_truncated: bool,
    expected_paths: list[str] | None = None,
    workdir: str = "/app",
) -> list[str]:
    """Return human-readable issues. Empty means no blocking structural issue."""
    issues: list[str] = []
    if new_symlinks:
        shown = ", ".join(new_symlinks[:8])
        issues.append(f"new symlinks (do not submit links): {shown}")

    changed = [
        (path, size)
        for path, size in after.items()
        if path not in before or before[path] != size
    ]
    meaningful_changed = [(p, s) for p, s in changed if not is_scratch_path(p)]
    meaningful_writes = [
        normalize_relpath(p, workdir=workdir)
        for p in tool_writes
        if not is_scratch_path(normalize_relpath(p, workdir=workdir))
    ]

    wrote = bool(meaningful_changed or meaningful_writes)
    if not wrote and not listing_truncated:
        if changed:
            issues.append("only temporary/log files were modified; no real deliverable was written")
        else:
            issues.append("no regular file was created or modified")

    empty = [path for path, size in meaningful_changed if size == 0]
    if empty:
        issues.append("empty deliverable files: " + ", ".join(empty[:8]))

    if expected_paths and not listing_truncated:
        missing_expected: list[str] = []
        empty_expected: list[str] = []
        for raw_exp in expected_paths:
            exp = normalize_relpath(raw_exp, workdir=workdir)
            if not exp:
                continue
            if exp not in after:
                missing_expected.append(exp)
            elif after[exp] == 0:
                empty_expected.append(exp)
        if missing_expected:
            issues.append("missing planned deliverables: " + ", ".join(missing_expected[:8]))
        if empty_expected:
            issues.append("empty planned deliverables: " + ", ".join(empty_expected[:8]))

    return issues


def _self_check() -> None:
    assert parse_find_sizes("memo.md\t12\n./skip\t3\n") == {"memo.md": 12, "skip": 3}
    assert diff_issues({}, {"a.md": 0}, [], [], False) == ["empty deliverable files: a.md"]
    assert any("no regular" in item for item in diff_issues({}, {}, [], [], False))
    assert diff_issues({}, {}, [], [], True) == []
    assert diff_issues({"a": 1}, {"a": 2}, [], [], False) == []
    linked = diff_issues({}, {"a": 4}, ["link"], [], False)
    assert any("symlink" in item for item in linked)
    assert all("no regular" not in item for item in linked)

    scratch_only = diff_issues({}, {"debug.tmp": 50, "__pycache__/x.pyc": 12}, [], [], False)
    assert any("temporary/log" in item for item in scratch_only)
    assert diff_issues({}, {"run.log": 40}, [], [], False) == []

    plan = (
        "Method:\nCompute loads in Python.\n\n"
        "DELIVERABLES:\n"
        "- `/app/output/calc_memo.md` (main memo)\n"
        "- results.csv\n"
        "- some directory without ext\n\n"
        "CHECKS:\nRun pytest.\n"
    )
    planned = extract_planned_deliverables(plan)
    assert planned == ["output/calc_memo.md", "results.csv"], planned
    bold = extract_planned_deliverables("**DELIVERABLES:**\n- `out/a.md`\n")
    assert bold == ["out/a.md"], bold
    missing = diff_issues({}, {"calc.py": 120}, [], ["calc.py"], False, expected_paths=planned)
    assert any("missing planned deliverables: output/calc_memo.md, results.csv" in x for x in missing), missing
    ok = diff_issues(
        {},
        {"output/calc_memo.md": 300, "results.csv": 45},
        [],
        [],
        False,
        expected_paths=planned,
    )
    assert ok == [], ok
    print("gates ok")


if __name__ == "__main__":
    _self_check()
