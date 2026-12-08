"""Uniform import policy for the mloda.user backend modules, and what core discovery does with it (issue #736).

Policy: importing ``mloda.user.<backend>`` NEVER raises ModuleNotFoundError because an optional
backend library is missing. The framework class always imports; a framework whose library is
missing reports itself unavailable through ``is_available()``, and core discovery
(``PreFilterPlugins.get_cfw_subclasses``) excludes it. This is what
``docs/docs/chapter1/compute-frameworks.md`` already promises and what the registry guide
documents (guarded module-level import plus ``is_available()``).

This file owns two facts per backend: the module imports and exports its classes with the library
blocked, and core discovery then includes or excludes those classes. It does NOT own
``is_available()`` per framework: that contract belongs to each framework's own test through
``assert_unavailable_when_import_blocked``
(``tests/helpers/availability_test_helper.py``), so do not
re-add is_available() assertions here.

The test lives next to the other mloda.user backend-module contracts (``test_compute_framework_exports``)
rather than in ``tests/test_core/test_optional_pyarrow/``: the policy spans pandas, polars, duckdb,
pyspark and pyiceberg, so it is not pyarrow-scoped, and it must be enforced by the default tox env.

Each case runs in a subprocess with the library blocked by a ``sys.meta_path`` finder, so the
result does not depend on which extras the current env happens to install.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import NamedTuple

import pytest

from tests.test_core.test_abstract_plugins.test_plugin_registry.test_compute_framework_exports import (
    _package_directory,
)
from tests.test_core.test_optional_pyarrow._pyarrow_blocker import run_blocked


class Backend(NamedTuple):
    """A mloda.user backend module, the library to block, and whether core discovery must still find its classes."""

    module: str
    library: str
    classes: tuple[str, ...]
    available: bool


# python_dict has no optional backend, so nothing of its own can be blocked: pyarrow stands in as an
# unrelated library, and blocking it must leave PythonDictFramework discoverable. That "stays
# discoverable" case has no owner elsewhere, because the per-framework helper can only express
# "becomes unavailable".
# sqlite is backed by the stdlib sqlite3, but its extra declares pyarrow (the relation and merge
# engine need it), so pyarrow is the library that decides its discovery.
# duckdb gets two rows: data only reaches the framework through Arrow, so pyarrow decides its
# discovery as much as duckdb does, and both must be blockable to excluded.
# Every mloda.user backend module needs at least one row here; the set is pinned against the
# directory below, so a new backend cannot land without a policy row.
BACKENDS: list[Backend] = [
    Backend("mloda.user.pandas", "pandas", ("PandasDataFrame",), False),
    Backend("mloda.user.pyarrow", "pyarrow", ("PyArrowTable",), False),
    Backend("mloda.user.polars", "polars", ("PolarsDataFrame", "PolarsLazyDataFrame"), False),
    Backend("mloda.user.duckdb", "duckdb", ("DuckDBFramework",), False),
    Backend("mloda.user.duckdb", "pyarrow", ("DuckDBFramework",), False),
    Backend("mloda.user.spark", "pyspark", ("SparkFramework",), False),
    Backend("mloda.user.spark", "pyarrow", ("SparkFramework",), False),
    Backend("mloda.user.iceberg", "pyiceberg", ("IcebergFramework",), False),
    Backend("mloda.user.sqlite", "pyarrow", ("SqliteFramework",), False),
    Backend("mloda.user.python_dict", "pyarrow", ("PythonDictFramework",), True),
]

_DISCOVERY_IDS = [f"{backend.module}:no-{backend.library}" for backend in BACKENDS]

# One import case per module: the pyarrow-blocked import check does not depend on which library a row blocks.
_IMPORT_CASES: list[Backend] = list({backend.module: backend for backend in BACKENDS}.values())

_PYARROW_IDS = [backend.module for backend in _IMPORT_CASES]

# Imports the backend module, then pins core discovery membership for every class it exports.
# A missing library must surface here, never as an import error.
_DISCOVERY_BODY: str = """
import importlib

from mloda.core.prepare.accessible_plugins import PreFilterPlugins

module = importlib.import_module("{module}")

discovered = PreFilterPlugins.get_cfw_subclasses()

for name in {classes}:
    cls = getattr(module, name, None)
    assert cls is not None, "{module} must export " + name

    assert (cls in discovered) is {available}, (
        "core discovery must " + ("include " if {available} else "exclude ") + name
        + " while {library} is blocked"
    )

print("OK")
"""

_IMPORT_BODY: str = """
import importlib

module = importlib.import_module("{module}")

for name in {classes}:
    assert getattr(module, name, None) is not None, "{module} must export " + name

print("OK")
"""


@pytest.mark.timeout(30)
@pytest.mark.parametrize("backend", BACKENDS, ids=_DISCOVERY_IDS)
def test_backend_module_imports_and_core_discovery_follows_without_its_library(backend: Backend) -> None:
    """With the library blocked: the module imports, exports its classes, and core discovery filters them."""
    body = _DISCOVERY_BODY.format(
        module=backend.module,
        classes=repr(list(backend.classes)),
        library=backend.library,
        available=backend.available,
    )
    result = run_blocked(body, module=backend.library)

    membership = "include" if backend.available else "exclude"
    assert result.returncode == 0, (
        f"import {backend.module} must not raise while '{backend.library}' is missing: a framework whose "
        f"library is absent stays importable, and core discovery must {membership} its classes "
        f"({backend.module} exports {', '.join(backend.classes)}).\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    assert "OK" in result.stdout.splitlines(), f"Expected OK sentinel. Got stdout:\n{result.stdout}"


@pytest.mark.timeout(30)
@pytest.mark.parametrize("backend", _IMPORT_CASES, ids=_PYARROW_IDS)
def test_backend_module_imports_with_pyarrow_blocked(backend: Backend) -> None:
    """pyarrow is the library that leaks across backends (duckdb, sqlite, iceberg and spark all
    reference it), so every backend module must import with pyarrow blocked, not just with its own
    library blocked.
    """
    body = _IMPORT_BODY.format(module=backend.module, classes=repr(list(backend.classes)))
    result = run_blocked(body, module="pyarrow")

    assert result.returncode == 0, (
        f"import {backend.module} must not raise while pyarrow is missing: pyarrow is an optional extra, "
        f"so no backend module may require it at import time.\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    assert "OK" in result.stdout.splitlines(), f"Expected OK sentinel. Got stdout:\n{result.stdout}"


def _shipped_backend_modules() -> set[str]:
    """The mloda.user.<backend> modules that exist on disk, read from the package directory."""
    sources: list[Path] = sorted(_package_directory("mloda.user").glob("*.py"))
    return {f"mloda.user.{source.stem}" for source in sources if source.name != "__init__.py"}


def test_every_shipped_backend_module_is_covered_by_the_policy() -> None:
    """The parametrization is derived, not written down: a new backend without a row fails here.

    Without this, adding mloda/user/<new>.py with an eager backend import passes the suite: the policy
    test has no row for it, and the completeness test in test_compute_framework_exports cannot catch it
    either, because PluginLoader silently skips a plugin module whose optional root import fails.
    """
    covered = {backend.module for backend in BACKENDS}
    shipped = _shipped_backend_modules()

    assert shipped == covered, (
        f"Every mloda.user backend module needs a BACKENDS row stating which library decides whether core "
        f"discovery finds it. Missing rows: {sorted(shipped - covered)}. Rows for modules that do not exist: "
        f"{sorted(covered - shipped)}."
    )


def _to_pandas_calls(tree: ast.AST, exempt_helper: bool) -> list[int]:
    lines: list[int] = []

    def visit(node: ast.AST, inside_helper: bool) -> None:
        if (
            exempt_helper
            and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "arrow_to_pandas"
        ):
            inside_helper = True
        if (
            not inside_helper
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to_pandas"
        ):
            lines.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, inside_helper)

    visit(tree, False)
    return lines


def test_no_to_pandas_call_outside_arrow_to_pandas() -> None:
    """Every Arrow to pandas conversion goes through arrow_to_pandas, which keeps nested zones."""
    import mloda
    import mloda_plugins

    roots = [Path(entry) for package in (mloda, mloda_plugins) for entry in package.__path__ if Path(entry).is_dir()]
    visited: list[Path] = []
    offenders: list[str] = []
    for root in roots:
        for source in sorted(root.rglob("*.py")):
            visited.append(source)
            is_helper_home = source.parts[-2:] == ("pyarrow", "arrow_build.py")
            tree = ast.parse(source.read_text(encoding="utf-8"))
            offenders.extend(f"{source}:{line}" for line in _to_pandas_calls(tree, is_helper_home))

    for expected in (("pyarrow", "arrow_build.py"), ("_testing", "framework_adapter.py")):
        assert any(path.parts[-2:] == expected for path in visited), f"scan never visited {'/'.join(expected)}"
    assert offenders == [], f"Use arrow_to_pandas instead of to_pandas: {offenders}"
