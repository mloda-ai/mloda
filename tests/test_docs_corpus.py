"""Pins the fence-tag vocabulary and is_python_fence classifier that tests/docs_corpus.py must expose."""

import pytest

import tests.docs_corpus as docs_corpus
from tests.docs_corpus import (
    DOCS_ROOT,
    ILLUSTRATIVE_TAG,
    OUTPUT_TAG,
    PYTHON_BLOCK_PATTERN,
    REPO_ROOT,
    RUNNABLE_TAG,
    blank_fenced_lines,
    doc_files,
    is_python_fence,
    scan_fence_lines,
)

PYTHON_LOOKING_INFO_STRINGS = (
    "python",
    " python",
    "py",
    "python3",
    "ipython",
    "pycon",
    "python-repl",
    'python title="x"',
    ' python title="x"',
    "Python",
    "PYTHON",
)

NON_PYTHON_INFO_STRINGS = (
    "json",
    "text",
    "pythonic",
    "pytest",
    "",
    "bash",
    "   ",
    "\t",
)


def test_fence_tag_constants() -> None:
    assert RUNNABLE_TAG == "python"
    assert ILLUSTRATIVE_TAG == "py"
    assert OUTPUT_TAG == "text"


def test_highlighted_output_info_constant() -> None:
    """GitHub highlights by the first word, so output fenced as ```python output renders as Python."""
    info = getattr(docs_corpus, "HIGHLIGHTED_OUTPUT_INFO", None)
    assert info == f"{RUNNABLE_TAG} output", (
        f"tests/docs_corpus.py must expose HIGHLIGHTED_OUTPUT_INFO = '{RUNNABLE_TAG} output', got {info!r}"
    )


def test_python_block_pattern_skips_highlighted_output() -> None:
    text = "```python\nprint(1)\n```\n\n```python output\n1\n```\n"
    assert PYTHON_BLOCK_PATTERN.findall(text) == ["print(1)\n"]


@pytest.mark.parametrize("info", PYTHON_LOOKING_INFO_STRINGS)
def test_is_python_fence_matches_python_looking_info(info: str) -> None:
    assert is_python_fence(info), f"{info!r} should be recognised as a python fence"


@pytest.mark.parametrize("info", NON_PYTHON_INFO_STRINGS)
def test_is_python_fence_rejects_non_python_info(info: str) -> None:
    assert not is_python_fence(info), f"{info!r} should not be recognised as a python fence"


def test_doc_files_default_returns_docs_root_files() -> None:
    files = doc_files()
    assert files
    assert files == sorted(DOCS_ROOT.rglob("*.md"))


def test_doc_files_accepts_explicit_root() -> None:
    other_root = DOCS_ROOT / "in_depth"
    files = doc_files(other_root)
    assert files
    assert files == sorted(other_root.rglob("*.md"))
    assert files != doc_files()


def test_doc_id_returns_repo_relative_posix_path() -> None:
    from tests.docs_corpus import doc_id

    fpath = doc_files()[0]
    result = doc_id(fpath)
    assert result == fpath.relative_to(REPO_ROOT).as_posix()
    assert not result.startswith("/")
    assert "\\" not in result


BLANK_CASES = {
    "info-string-closer": ("```\na\n```py\nb\n```\nc", "\n\n\n\n\nc"),
    "shorter-closer": ("````\na\n```\nb\n````\nc", "\n\n\n\n\nc"),
    "tilde-keeps-backtick-open": ("```\na\n~~~\nb\n```\nc", "\n\n\n\n\nc"),
    "indented-fence": ("- item\n\n  ```\n  code\n  ```\nafter", "- item\n\n\n\n\nafter"),
    "unclosed-after-closed": ("```\na\n```\nkeep\n```\nx\ny", "\n\n\nkeep\n\n\n"),
    "inline-backticks-not-a-fence": ("a\n```python``` is the tag\nb", "a\n```python``` is the tag\nb"),
    "trailing-newline": ("```\nx\n```\nkeep\n", "\n\n\nkeep\n"),
    "no-fences": ("one\n\ntwo\nthree", "one\n\ntwo\nthree"),
}


@pytest.mark.parametrize("text,expected", BLANK_CASES.values(), ids=BLANK_CASES.keys())
def test_blank_fenced_lines(text: str, expected: str) -> None:
    result = blank_fenced_lines(text)
    assert result == expected
    assert result.count("\n") == text.count("\n")


def test_scan_fence_lines_reports_unclosed_opening_line() -> None:
    _, _, unclosed = scan_fence_lines(BLANK_CASES["unclosed-after-closed"][0])
    assert unclosed == 5
