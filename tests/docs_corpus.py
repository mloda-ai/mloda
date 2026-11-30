"""Shared file list and fence-tag vocabulary for the docs/docs guard tests."""

import re
from pathlib import Path

# Anchored to this file, not the cwd: a relative glob run from elsewhere yields nothing,
# so these guards would pass while checking zero files (issue #937).
REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_ROOT = REPO_ROOT / "docs" / "docs"

RUNNABLE_TAG = "python"
ILLUSTRATIVE_TAG = "py"
OUTPUT_TAG = "text"
HIGHLIGHTED_OUTPUT_INFO = f"{RUNNABLE_TAG} output"

PYTHON_LOOKING = re.compile(r"i?py(thon)?[0-9]*(-repl)?|pycon", re.IGNORECASE)

PYTHON_BLOCK_PATTERN = re.compile(rf"```(?:{RUNNABLE_TAG}|{ILLUSTRATIVE_TAG})\n(.*?)```", re.DOTALL)


FENCE_OPENING = re.compile(r"(?P<marker>`{3,}(?=[^`]*$)|~{3,})(?P<info>.*)$")


def scan_fence_lines(text: str) -> tuple[list[tuple[int, re.Match[str]]], set[int], int | None]:
    """CommonMark fences: (opening line, match) pairs, every fenced line number, the unclosed opening line."""
    openings: list[tuple[int, re.Match[str]]] = []
    fenced: set[int] = set()
    open_match: re.Match[str] | None = None
    open_lineno: int | None = None
    for lineno, line in enumerate(text.splitlines(), 1):
        match = FENCE_OPENING.match(line.lstrip())
        if open_match is not None:
            fenced.add(lineno)
            if match is not None:
                marker = match.group("marker")
                opener = open_match.group("marker")
                if marker[0] == opener[0] and len(marker) >= len(opener) and not match.group("info").strip():
                    open_match = None
                    open_lineno = None
            continue
        if match is not None:
            open_match, open_lineno = match, lineno
            openings.append((lineno, match))
            fenced.add(lineno)
    return openings, fenced, open_lineno


def blank_fenced_lines(text: str) -> str:
    """The text with every fenced line (opening, body, closing) emptied, keeping line numbers."""
    _, fenced, _ = scan_fence_lines(text)
    lines = text.splitlines(keepends=True)
    return "".join(line[len(line.rstrip("\r\n")) :] if n in fenced else line for n, line in enumerate(lines, 1))


def doc_files(root: Path = DOCS_ROOT) -> list[Path]:
    """Every markdown file under root; never an empty list, so a bad path fails loudly at import time."""
    files = sorted(root.rglob("*.md"))
    if not files:
        raise RuntimeError(f"no markdown files found under {root}, doc guard tests would check nothing")
    return files


def doc_id(fpath: Path) -> str:
    """Repo-relative posix path used as a pytest parametrize id."""
    return fpath.relative_to(REPO_ROOT).as_posix()


def is_python_fence(info: str) -> bool:
    """Whether a fence's info string (the text after the opening backticks) tags it as Python."""
    parts = info.strip().split()
    tag = parts[0] if parts else ""
    return bool(PYTHON_LOOKING.fullmatch(tag))
