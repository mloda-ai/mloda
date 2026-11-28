from collections.abc import Sequence
from pathlib import Path
import re
import subprocess  # nosec B404
import sys
import unicodedata
from typing import Literal

import pytest


from typing import Any
import time
from mloda.steward import ExtenderHook, Extender
from tests.docs_corpus import PYTHON_BLOCK_PATTERN, RUNNABLE_TAG, blank_fenced_lines, doc_files, doc_id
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
HEADING_PATTERN = re.compile(r"^#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", re.MULTILINE)


Renderer = Literal["mkdocs", "github"]
RULE_SET_NAMES = {"mkdocs": "MkDocs", "github": "GitHub"}


def _slug(heading: str, renderer: Renderer) -> str:
    if renderer == "mkdocs":
        value = unicodedata.normalize("NFKD", heading).encode("ascii", "ignore").decode("ascii")
        value = re.sub(r"[^\w\s-]", "", value).strip().lower()
        return re.sub(r"[-\s]+", "-", value)
    value = re.sub(r"[^\w\s-]", "", heading.strip().lower())
    return re.sub(r"\s", "-", value)


def _extract_headings(md_path: Path, renderer: Renderer) -> set[str]:
    text = blank_fenced_lines(md_path.read_text(encoding="utf-8"))
    separator = "_" if renderer == "mkdocs" else "-"
    anchors: set[str] = set()
    for m in HEADING_PATTERN.finditer(text):
        base = _slug(m.group(1), renderer)
        anchor, n = base, 0
        while anchor in anchors:
            n += 1
            anchor = f"{base}{separator}{n}"
        anchors.add(anchor)
    return anchors


def _broken_internal_links(fpath: Path, docs_root: Path = DOCS_ROOT) -> list[str]:
    text = blank_fenced_lines(fpath.read_text(encoding="utf-8"))
    errors: list[str] = []
    in_docs = fpath.resolve().is_relative_to(docs_root.resolve())

    for match in MARKDOWN_LINK_PATTERN.finditer(text):
        link_text, target = match.group(1), match.group(2)

        path_part, _, anchor = target.partition("#")

        is_site = target.startswith(SITE_URL)
        if is_site:
            site_path = path_part[len(SITE_URL) :].strip("/")
            resolved = docs_root / "index.md"
            if site_path:
                resolved = docs_root / f"{site_path}.md"
                if not resolved.exists() and (docs_root / site_path / "index.md").exists():
                    resolved = docs_root / site_path / "index.md"
        elif target.startswith(("http://", "https://", "mailto:")):
            continue
        else:
            resolved = (fpath.parent / path_part).resolve() if path_part else fpath
        if not resolved.exists():
            errors.append(f"[{link_text}]({target}) -> file not found: {resolved}")
            continue

        if anchor and resolved.is_file() and resolved.suffix == ".md":
            # The renderer the reader follows the link on: site for docs pages and site URLs, GitHub otherwise.
            renderer: Renderer = "mkdocs" if is_site or in_docs else "github"
            if anchor not in _extract_headings(resolved, renderer):
                errors.append(
                    f"[{link_text}]({target}) -> anchor #{anchor} not found in {resolved.name} "
                    f"({RULE_SET_NAMES[renderer]} slugs)"
                )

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
        "[f](nofile.md)\n[x](other.md#nope)\n[y](other.md#other-heading)\n"
        "[p](mod.py#L1)\n[d](subdir#frag)\n[m](missing.py#L1)\n"
        "```\n[z](fenced-missing.md)\n```\n"
        "````\n```\n[w](fenced-missing2.md)\n````\n",
        encoding="utf-8",
    )
    (tmp_path / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "subdir").mkdir()

    errors = _broken_internal_links(page, docs_root=tmp_path / "docs")

    assert len(errors) == 4
    assert sum("#missing-heading" in e for e in errors) == 1
    assert sum("nofile.md" in e for e in errors) == 1
    assert sum("#nope" in e for e in errors) == 1
    assert sum("missing.py" in e and "file not found" in e for e in errors) == 1
    assert not any("fenced-missing" in e for e in errors)
    assert all("GitHub" in e for e in errors if "anchor" in e)


def test_renderer_follows_the_source_file(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "target.md").write_text("# A - B\n", encoding="utf-8")
    page = tmp_path / "outside.md"
    page.write_text("[ok](docs/target.md#a---b)\n[bad](docs/target.md#a-b)\n", encoding="utf-8")

    errors = _broken_internal_links(page, docs_root=docs)

    assert len(errors) == 1
    assert "anchor #a-b not found" in errors[0]
    assert "GitHub" in errors[0]


# (renderer, page body, accepted anchors, rejected anchors)
SLUG_CASES = {
    "mkdocs-hyphen-run": ("mkdocs", "# A - B\n", ["a-b"], ["a---b"]),
    "github-hyphen-run": ("github", "# A - B\n", ["a---b"], ["a-b"]),
    "mkdocs-parens": ("mkdocs", "# prepare() + run()\n", ["prepare-run"], ["prepare--run"]),
    "github-parens": ("github", "# prepare() + run()\n", ["prepare--run"], ["prepare-run"]),
    "mkdocs-umlaut": ("mkdocs", "# Über\n", ["uber"], ["über"]),
    "github-umlaut": ("github", "# Über\n", ["über"], ["uber"]),
    "mkdocs-trailing-punct": ("mkdocs", "# A !\n", ["a"], ["a-"]),
    "github-trailing-punct": ("github", "# A !\n", ["a-"], ["a"]),
    "mkdocs-duplicates": ("mkdocs", "# x\n\n# x\n\n# x\n", ["x", "x_1", "x_2"], ["x-1"]),
    "github-duplicates": ("github", "# x\n\n# x\n\n# x\n", ["x", "x-1", "x-2"], ["x_1"]),
    "backtick-fence": ("github", "# Real\n\n```\n# Hidden\n```\n", ["real"], ["hidden"]),
    "tilde-fence": ("github", "# Real\n\n~~~\n# Hidden\n~~~\n", ["real"], ["hidden"]),
    "unclosed-fence": ("github", "# Real\n\n```\n# Hidden\n", ["real"], ["hidden"]),
    "lone-hash": ("github", "#\n\nfoo\n", [], ["foo"]),
    "github-closing-hashes": ("github", "## Foo ##\n", ["foo"], ["foo-"]),
    "mkdocs-closing-hashes": ("mkdocs", "## Foo ##\n", ["foo"], ["foo-"]),
    "inline-backticks-line": ("github", "```python``` is the tag\n\n# After\n", ["after"], ["nope"]),
    "fenced-duplicate": ("mkdocs", "# x\n\n```\n# x\n```\n\n# x\n", ["x", "x_1"], ["x_2"]),
}


@pytest.mark.parametrize("renderer,body,accepted,rejected", SLUG_CASES.values(), ids=SLUG_CASES.keys())
def test_anchor_slug_rules_per_renderer(
    tmp_path: Path, renderer: str, body: str, accepted: list[str], rejected: list[str]
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    page_dir = docs if renderer == "mkdocs" else tmp_path / "outside"
    page_dir.mkdir(exist_ok=True)
    page = page_dir / "page.md"
    links = "".join(f"[l](#{a})\n" for a in accepted + rejected)
    page.write_text(links + "\n" + body, encoding="utf-8")

    errors = _broken_internal_links(page, docs_root=docs)

    for anchor in accepted:
        assert not any(f"anchor #{anchor} not found" in e for e in errors), errors
    for anchor in rejected:
        assert sum(f"anchor #{anchor} not found" in e for e in errors) == 1, errors
    assert len(errors) == len(rejected)
    rule_set = "MkDocs" if renderer == "mkdocs" else "GitHub"
    assert all(rule_set in e for e in errors)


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

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "page.md").write_text("# A - B\n", encoding="utf-8")
    synthetic = tmp_path / "from_site.md"
    synthetic.write_text(f"[ok]({site}page/#a-b)\n[bad]({site}page/#a---b)\n", encoding="utf-8")

    errors = _broken_internal_links(synthetic, docs_root=docs)

    assert len(errors) == 1
    assert "anchor #a---b not found" in errors[0]
    assert "MkDocs" in errors[0]


@pytest.mark.timeout(120)
def test_readme() -> None:
    run_md_file_isolated(REPO_ROOT / "README.md")
