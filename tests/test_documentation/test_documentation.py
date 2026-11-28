from collections.abc import Sequence
from pathlib import Path
import re
import subprocess  # nosec B404
import sys

import pytest


from typing import Any
import time
from mloda.steward import ExtenderHook, Extender
from tests.docs_corpus import PYTHON_BLOCK_PATTERN, RUNNABLE_TAG, doc_files, doc_id
import logging

logger = logging.getLogger(__name__)

# Anchored to this file, not to the cwd: a relative "docs" glob run from
# anywhere but the repo root yields nothing, and these tests then pass while
# checking zero files (issue #937).
REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"


# We need this to test DokuExtender
class DokuExtender(Extender):
    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.time()
        result = func(*args, **kwargs)
        logger.error(f"Time taken: {time.time() - start}")
        return result


class DokuValidateInputFeatureExtender(Extender):
    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.VALIDATE_INPUT_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.time()
        result = func(*args, **kwargs)
        print(f"Time taken: {time.time() - start}")
        return result


_DOC_CHECK_DRIVER = """\
import sys
from pathlib import Path
from mloda.user import PluginLoader
import inspect
from mktestdocs import check_md_file, register_executor
PluginLoader.all()


def run_python(source):
    ns = {"__name__": "__main__"}
    exec(source, ns)
    for name, obj in list(ns.items()):
        if getattr(obj, "__module__", None) != "__main__":
            continue
        if inspect.isclass(obj) and name.startswith("Test"):
            raise TypeError(f"doc-defined test class {name} is not collected; use test_* functions")
        if inspect.isfunction(obj) and name.startswith("test_"):
            if inspect.iscoroutinefunction(obj) or inspect.isgeneratorfunction(obj) or inspect.signature(obj).parameters:
                raise TypeError(f"doc-defined {name} must be a plain no-argument function")
            print(f"CALLING {name}", flush=True)
            obj()


register_executor("python", run_python)
for path in sys.argv[1:]:
    print(f"CHECKING {path}", flush=True)
    check_md_file(fpath=Path(path), memory=True)
"""


def run_md_files_isolated(fpaths: Sequence[Path]) -> None:
    """Run the python snippets of markdown files in one fresh interpreter.

    In-process execution lets FeatureGroup subclasses leaked by other tests
    pollute doc-snippet feature resolution (issue #828). One seeded child for
    the whole doc set keeps resolution isolated from that leakage while paying
    the plugin-load cost once; docs sharing one interpreter matches the
    pre-isolation semantics. Doc-defined test_* functions are called; a failure
    is attributed as <doc>[::<test>] from the last CHECKING and CALLING lines.
    """
    kept_paths = [fpath for fpath in fpaths if f"```{RUNNABLE_TAG}" in fpath.read_text(encoding="utf-8")]
    if not kept_paths:
        return
    # Safe: fixed argv (sys.executable, constant driver, file paths), no shell, no user input.
    # mktestdocs reads markdown without an encoding, so force UTF-8 on both sides.
    result = subprocess.run(  # nosec B603
        [sys.executable, "-X", "utf8", "-c", _DOC_CHECK_DRIVER, *map(str, kept_paths)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=110,
    )
    lines = result.stdout.splitlines()
    stdout_tail = "\n".join(lines[-50:])
    checking = [i for i, line in enumerate(lines) if line.startswith("CHECKING ")]
    doc = lines[checking[-1]].removeprefix("CHECKING ") if checking else "<unknown doc>"
    calling = [line for line in lines[checking[-1] if checking else 0 :] if line.startswith("CALLING ")]
    where = doc + (f"::{calling[-1].removeprefix('CALLING ')}" if calling else "")
    assert result.returncode == 0, (
        f"Doc snippet check failed in {where}\nstdout (last 50 lines):\n{stdout_tail}\nstderr:\n{result.stderr}"
    )


def run_md_file_isolated(fpath: Path) -> None:
    run_md_files_isolated([fpath])


@pytest.mark.timeout(120)
def test_files_good() -> None:
    run_md_files_isolated(doc_files(DOCS_DIR))


TEST_IMPORT_PATTERN = re.compile(r"^\s*from\s+tests\..*$", re.MULTILINE)


@pytest.mark.parametrize("fpath", doc_files(DOCS_DIR / "docs"), ids=doc_id)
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


DOCS_ROOT = DOCS_DIR / "docs"
REPO_MARKDOWN = [
    REPO_ROOT / p
    for p in ("README.md", "CONTRIBUTING.md", "mloda/core/README.md", "mloda_plugins/README.md", "tests/README.md")
]
SITE_URL = "https://mloda-ai.github.io/mloda/"
ABSOLUTE_LINK_PATTERN = re.compile(r"\[([^\]]*)\]\(https://mloda-ai\.github\.io/mloda/[^)]*\)")
MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")
HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


def _heading_to_anchor(heading: str) -> str:
    anchor = heading.strip().lower()
    anchor = re.sub(r"[^\w\s-]", "", anchor)
    anchor = re.sub(r"\s+", "-", anchor)
    return anchor


def _extract_headings(md_path: Path) -> set[str]:
    text = md_path.read_text(encoding="utf-8")
    return {_heading_to_anchor(m.group(1)) for m in HEADING_PATTERN.finditer(text)}


def _broken_internal_links(fpath: Path) -> list[str]:
    text = fpath.read_text(encoding="utf-8")
    errors: list[str] = []

    for match in MARKDOWN_LINK_PATTERN.finditer(text):
        link_text, target = match.group(1), match.group(2)

        path_part, _, anchor = target.partition("#")

        if target.startswith(SITE_URL):
            site_path = path_part[len(SITE_URL) :].strip("/")
            resolved = DOCS_ROOT / "index.md"
            if site_path:
                resolved = DOCS_ROOT / f"{site_path}.md"
                if not resolved.exists() and (DOCS_ROOT / site_path / "index.md").exists():
                    resolved = DOCS_ROOT / site_path / "index.md"
        elif target.startswith(("http://", "https://", "mailto:")):
            continue
        else:
            resolved = (fpath.parent / path_part).resolve() if path_part else fpath
        if not resolved.exists():
            errors.append(f"[{link_text}]({target}) -> file not found: {resolved}")
            continue

        if anchor:
            headings = _extract_headings(resolved)
            if anchor not in headings:
                errors.append(f"[{link_text}]({target}) -> anchor #{anchor} not found in {resolved.name}")

    return errors


@pytest.mark.parametrize("fpath", doc_files(DOCS_ROOT), ids=doc_id)
def test_no_absolute_site_links(fpath: Path) -> None:
    text = fpath.read_text(encoding="utf-8")
    matches = ABSOLUTE_LINK_PATTERN.findall(text)
    assert not matches, f"{fpath} contains absolute mloda-ai.github.io links (should be relative): {matches}"


@pytest.mark.parametrize("fpath", doc_files(DOCS_ROOT) + REPO_MARKDOWN, ids=doc_id)
def test_internal_link_targets_exist(fpath: Path) -> None:
    errors = _broken_internal_links(fpath)
    assert not errors, f"{fpath} has broken internal links:\n" + "\n".join(errors)


def test_broken_internal_links_are_reported(tmp_path: Path) -> None:
    (tmp_path / "other.md").write_text("# Other Heading\n", encoding="utf-8")
    page = tmp_path / "page.md"
    page.write_text(
        "# Real Heading\n\n[ok](#real-heading)\n[top](#)\n[bad](#missing-heading)\n"
        "[f](nofile.md)\n[x](other.md#nope)\n[y](other.md#other-heading)\n",
        encoding="utf-8",
    )

    errors = _broken_internal_links(page)

    assert len(errors) == 3
    assert sum("#missing-heading" in e for e in errors) == 1
    assert sum("nofile.md" in e for e in errors) == 1
    assert sum("#nope" in e for e in errors) == 1


def test_broken_site_links_are_reported(tmp_path: Path) -> None:
    site = "https://mloda-ai.github.io/mloda/"
    page = tmp_path / "page.md"
    page.write_text(
        f"[root]({site})\n"
        f"[install]({site}chapter1/installation/)\n"
        f"[top]({site}chapter1/installation/#)\n"
        f"[verify]({site}chapter1/installation/#3-verify-installation)\n"
        "[foreign](https://example.com/nowhere/)\n"
        f"[nopage]({site}no-such-page/)\n"
        f"[noanchor]({site}chapter1/installation/#no-such-anchor)\n",
        encoding="utf-8",
    )

    errors = _broken_internal_links(page)

    assert len(errors) == 2
    assert sum("no-such-page" in e for e in errors) == 1
    assert sum("#no-such-anchor" in e for e in errors) == 1


@pytest.mark.timeout(120)
def test_readme() -> None:
    run_md_file_isolated(REPO_ROOT / "README.md")
