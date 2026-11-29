"""Guard against docs code blocks importing from the test tree.

Pure string parsing with no runtime dependency, so it lives outside
tests/test_documentation, which the default tox env ignores.
"""

from pathlib import Path
import re

import pytest

from tests.docs_corpus import DOCS_ROOT, PYTHON_BLOCK_PATTERN, doc_files, doc_id

TEST_IMPORT_PATTERN = re.compile(r"^\s*from\s+tests\..*$", re.MULTILINE)


@pytest.mark.parametrize("fpath", doc_files(DOCS_ROOT), ids=doc_id)
def test_no_test_imports_in_docs(fpath: Path) -> None:
    text = fpath.read_text(encoding="utf-8")
    violations = []
    for block in PYTHON_BLOCK_PATTERN.finditer(text):
        for match in TEST_IMPORT_PATTERN.finditer(block.group(1)):
            violations.append(match.group().strip())
    assert not violations, f"{fpath} imports from test modules (not available to users): {violations}"


ILLUSTRATIVE_BLOCK_WITH_TEST_IMPORT = "# Doc\n\n```py\nfrom tests.foo import bar\n```\n"


def test_test_imports_in_illustrative_blocks_are_scanned() -> None:
    """A ```py block is read by users too, so its test imports must be caught."""
    found = [
        match.group().strip()
        for block in PYTHON_BLOCK_PATTERN.finditer(ILLUSTRATIVE_BLOCK_WITH_TEST_IMPORT)
        for match in TEST_IMPORT_PATTERN.finditer(block.group(1))
    ]
    assert found == ["from tests.foo import bar"], (
        f"PYTHON_BLOCK_PATTERN matches only ```python, so blocks retagged to ```py go unscanned, got {found}"
    )
