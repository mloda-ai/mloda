import ast
import configparser
import fnmatch
import ntpath
import os
import re
import tomllib
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from mloda.interfaces.cli.demo import README_URL, REQUEST
from tests.docs_corpus import RUNNABLE_TAG
from tests.readme_badge import badge_floor_problem, readme_badge_floor, suggested_badge_floor
from tests.readme_first_run import first_example

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class TestContributingFile:
    """Validate that CONTRIBUTING.md has substantive content for contributors."""

    def test_contributing_file_exists(self) -> None:
        assert (PROJECT_ROOT / "CONTRIBUTING.md").is_file(), "CONTRIBUTING.md must exist at project root"

    def test_contributing_has_dev_setup_section(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        content_lower = content.lower()
        assert "development" in content_lower or "setup" in content_lower or "getting started" in content_lower, (
            "CONTRIBUTING.md must include a development setup section"
        )

    def test_contributing_mentions_uv(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        assert "uv" in content, "CONTRIBUTING.md must mention uv as the dependency manager"

    def test_contributing_explains_tox_and_its_uv(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        assert "tox --version" in content, "CONTRIBUTING.md must say how to check the uv bundled with tox"
        assert "uv tool upgrade tox" in content, "CONTRIBUTING.md must say how to upgrade the uv bundled with tox"

    def test_contributing_mentions_python_version(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        assert "Python 3.11 or higher" in content, "CONTRIBUTING.md must state the minimum Python version (3.11)"
        assert "Python 3.10" not in content and "3.10," not in content, "CONTRIBUTING.md mentions Python 3.10"

    def test_contributing_has_code_style_section(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        content_lower = content.lower()
        assert "code style" in content_lower or "coding standard" in content_lower or "style" in content_lower, (
            "CONTRIBUTING.md must include a code style section"
        )

    def test_contributing_mentions_ruff(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        assert "ruff" in content, "CONTRIBUTING.md must mention ruff as the linter/formatter"

    def test_contributing_mentions_mypy(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        assert "mypy" in content, "CONTRIBUTING.md must mention mypy for type checking"

    def test_contributing_has_pr_workflow_section(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        content_lower = content.lower()
        assert "pull request" in content_lower or "pr" in content_lower, (
            "CONTRIBUTING.md must describe the pull request workflow"
        )

    def test_contributing_mentions_license(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        assert "Apache" in content, "CONTRIBUTING.md must mention the Apache 2.0 license"

    def test_contributing_has_plugin_development_section(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        content_lower = content.lower()
        assert "plugin" in content_lower, "CONTRIBUTING.md must cover plugin development"

    def test_contributing_mentions_registry_guides(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        assert "mloda-registry" in content, "CONTRIBUTING.md must reference the mloda-registry guides"
        assert "guides" in content.lower(), "CONTRIBUTING.md must mention the plugin development guides"

    def test_contributing_mentions_plugin_template(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        assert "mloda-plugin-template" in content, "CONTRIBUTING.md must reference the mloda-plugin-template"

    def test_contributing_describes_fork_workflow(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        content_lower = content.lower()
        assert "fork" in content_lower, "CONTRIBUTING.md must describe the fork workflow for external contributors"

    def test_contributing_clarifies_pytest_is_not_sufficient(self) -> None:
        content = _read_text(PROJECT_ROOT / "CONTRIBUTING.md")
        content_lower = content.lower()
        assert "not a substitute" in content_lower or "not sufficient" in content_lower, (
            "CONTRIBUTING.md must clarify that running pytest alone is not a substitute for tox"
        )


class TestLicenseFile:
    def test_license_file_exists(self) -> None:
        assert (PROJECT_ROOT / "LICENSE").is_file(), "LICENSE file must exist at project root"

    def test_no_uppercase_license_extension(self) -> None:
        assert not (PROJECT_ROOT / "LICENSE.TXT").exists(), "LICENSE.TXT should not exist; use LICENSE instead"

    def test_license_is_apache2(self) -> None:
        content = _read_text(PROJECT_ROOT / "LICENSE")
        assert "Apache License, Version 2.0" in content

    def test_license_is_spdx_expression(self) -> None:
        """License is an SPDX string and no License classifier is present."""
        project = _load_project()
        assert project["license"] == "Apache-2.0"
        assert not [c for c in project.get("classifiers", []) if c.startswith("License ::")]


def _load_project() -> dict[str, Any]:
    with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
        data: dict[str, Any] = tomllib.load(f)
    project: dict[str, Any] = data["project"]
    return project


def _load_extras() -> dict[str, list[str]]:
    extras: dict[str, list[str]] = _load_project()["optional-dependencies"]
    return extras


def _normalize_extra_name(name: str) -> str:
    return name.replace("_", "-")


def _supported_minors() -> list[int]:
    spec = SpecifierSet(_load_project()["requires-python"])
    return [m for m in range(31) if spec.contains(f"3.{m}")]


def _extra_requirements(extra_deps: list[str]) -> list[Requirement]:
    return [Requirement(d) for d in extra_deps if not d.startswith("mloda[")]


class TestExtrasConsistency:
    # nopyarrow_test is a test-only extra that must omit pyarrow (used by the
    # nopyarrow tox env); like spark, it is intentionally not part of [all].
    INTENTIONALLY_EXCLUDED_FROM_ALL = {"all", "spark", "nopyarrow_test"}

    def test_all_extras_uses_self_references(self) -> None:
        extras = _load_extras()
        for entry in extras["all"]:
            assert entry.startswith("mloda[") and entry.endswith("]"), (
                f"[all] must only contain self-references (mloda[...]), found raw dependency: {entry}"
            )

    def test_all_extras_covers_every_group(self) -> None:
        extras = _load_extras()
        referenced = {entry.split("[")[1].rstrip("]") for entry in extras["all"]}
        expected = set(extras.keys()) - self.INTENTIONALLY_EXCLUDED_FROM_ALL

        referenced_normalized = {_normalize_extra_name(r) for r in referenced}
        expected_normalized = {_normalize_extra_name(g) for g in expected}

        missing = expected_normalized - referenced_normalized
        assert not missing, f"[all] is missing references to extras groups: {missing}"

    def test_scikit_learn_version_consistent(self) -> None:
        extras = _load_extras()
        sklearn_specs: dict[str, str] = {}
        for group_name, deps in extras.items():
            for req in _extra_requirements(deps):
                if req.name == "scikit-learn":
                    sklearn_specs[group_name] = str(req.specifier)

        unique_specs = set(sklearn_specs.values())
        assert len(unique_specs) == 1, (
            f"scikit-learn has inconsistent version constraints across extras groups: {sklearn_specs}"
        )


class TestRuffConfig:
    """Validate that ruff lint rules enforce modern Python typing conventions."""

    def test_modern_typing_rules_configured(self) -> None:
        """UP006, UP007, UP045, UP036 (outdated version blocks) and UP017 (datetime.UTC) must be enforced."""
        with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
            data: dict[str, Any] = tomllib.load(f)
        extend_select = data.get("tool", {}).get("ruff", {}).get("lint", {}).get("extend-select", [])
        assert "UP006" in extend_select, "ruff must enforce UP006 (use builtin generics instead of typing generics)"
        assert "UP007" in extend_select, "ruff must enforce UP007 (use X | Y instead of Union)"
        assert "UP045" in extend_select, "ruff must enforce UP045 (use X | None instead of Optional)"
        assert "UP036" in extend_select, "ruff must enforce UP036 (remove outdated version blocks)"
        assert "UP017" in extend_select, "ruff must enforce UP017 (use datetime.UTC instead of timezone.utc)"

    def test_no_redundant_typing_generics_in_source(self) -> None:
        """Source files must not import redundant typing generics that UP006/UP007 replace."""
        redundant_names = {"Dict", "FrozenSet", "List", "Set", "Tuple", "Type"}
        source_dirs = [PROJECT_ROOT / "mloda", PROJECT_ROOT / "mloda_plugins"]
        violations: list[str] = []
        for source_dir in source_dirs:
            for py_file in source_dir.rglob("*.py"):
                for i, line in enumerate(_read_text(py_file).splitlines(), start=1):
                    if not line.startswith("from typing import"):
                        continue
                    imported = {name.strip() for name in line.split("import")[1].split(",")}
                    found = imported & redundant_names
                    if found:
                        violations.append(f"{py_file.relative_to(PROJECT_ROOT)}:{i} imports {found}")
        assert not violations, "Redundant typing imports found:\n" + "\n".join(violations)

    def test_no_optional_typing_usage_in_source(self) -> None:
        """Source and test files must not use Optional-style annotations that UP045 replaces."""
        needle = "Optional" + "["
        source_dirs = [PROJECT_ROOT / "mloda", PROJECT_ROOT / "mloda_plugins", PROJECT_ROOT / "tests"]
        violations: list[str] = []
        for source_dir in source_dirs:
            for py_file in source_dir.rglob("*.py"):
                for i, line in enumerate(_read_text(py_file).splitlines(), start=1):
                    if needle in line:
                        violations.append(f"{py_file.relative_to(PROJECT_ROOT)}:{i}")
        assert not violations, f"Found {len(violations)} {needle}...] usages (showing up to 20):\n" + "\n".join(
            violations[:20]
        )


class TestPackagingConfig:
    """Validate that pyproject.toml is the single source of packaging truth."""

    def test_no_setup_py(self) -> None:
        assert not (PROJECT_ROOT / "setup.py").exists(), (
            "setup.py must not exist; pyproject.toml is the single source of packaging configuration"
        )

    def test_no_setup_cfg(self) -> None:
        assert not (PROJECT_ROOT / "setup.cfg").exists(), (
            "setup.cfg must not exist; pyproject.toml is the single source of packaging configuration"
        )

    def test_pyproject_has_build_system(self) -> None:
        with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
            data: dict[str, Any] = tomllib.load(f)
        assert "build-system" in data, "pyproject.toml must have a [build-system] section"
        assert "requires" in data["build-system"], "pyproject.toml [build-system] must specify 'requires'"
        assert "build-backend" in data["build-system"], "pyproject.toml [build-system] must specify 'build-backend'"

    def test_python_classifiers_match_requires_python(self) -> None:
        """Python 3.X classifiers equal the minors admitted by requires-python."""
        project = _load_project()
        spec = SpecifierSet(project["requires-python"])
        prefix = "Programming Language :: Python :: 3."
        expected = {f"{prefix}{m}" for m in _supported_minors()}
        actual = {c for c in project.get("classifiers", []) if re.fullmatch(re.escape(prefix) + r"\d+", c)}
        assert actual == expected
        assert "3.10" not in spec, "requires-python must exclude 3.10"
        assert "3.11" in spec, "requires-python must admit 3.11"


_INSTALLATION_DOC = "docs/docs/chapter1/installation.md"
_NON_USER_EXTRAS = {"all", "test", "docs", "nopyarrow_test"}


def _table_rows(text: str, header_match: str) -> list[list[str]]:
    """Body rows of the first markdown table whose header contains header_match."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("|") and header_match in line:
            rows: list[list[str]] = []
            for row in lines[i + 2 :]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip().strip("|").split("|")])
            return rows
    pytest.fail(f"no markdown table with header containing {header_match!r}")


_FRAMEWORK_EXTRA: dict[str, str | None] = {
    "PandasDataFrame": "pandas",
    "PyArrowTable": "pyarrow",
    "PolarsDataFrame": "polars",
    "PolarsLazyDataFrame": "polars",
    "DuckDBFramework": "duckdb",
    "SqliteFramework": "sqlite",
    "IcebergFramework": "iceberg",
    "SparkFramework": "spark",
    "PythonDictFramework": None,
}
_VERSION_TOKEN = re.compile(r"([A-Za-z][A-Za-z0-9_.-]*) (\d+(?:\.\d+)*)\+")


def _bound_problems(label: str, cell: str, reqs: list[Requirement]) -> list[str]:
    """Mismatches between the >= / < bounds of reqs and the lowercased docs cell."""
    tokens = [(canonicalize_name(n), v) for n, v in _VERSION_TOKEN.findall(cell)]
    segments = cell.split(",")
    problems: list[str] = []
    for req in reqs:
        pkg = canonicalize_name(req.name)
        word = r"(?<![\w.-])" + re.sub(r"\\?-", "[-_.]", re.escape(pkg)) + r"(?![\w.-])"
        for spec in req.specifier:
            ver = spec.version
            if spec.operator == ">=":
                if not any(n == pkg and Version(v) == Version(ver) for n, v in tokens):
                    problems.append(f"{label}: missing '{pkg} {ver}+' for {req}")
            elif spec.operator == "<":
                below = rf"\bbelow {re.escape(ver)}\b"
                if not any(re.search(word, s) and re.search(below, s) for s in segments):
                    problems.append(f"{label}: missing 'below {ver}' tied to {pkg} for {req}")
            else:
                problems.append(f"{label}: unhandled operator in {req}")
    declared = {
        (canonicalize_name(r.name), Version(s.version)) for r in reqs for s in r.specifier if s.operator == ">="
    }
    packages = {canonicalize_name(r.name) for r in reqs}
    for name, ver in tokens:
        if name in packages and (name, Version(ver)) not in declared:
            problems.append(f"{label}: stale bound '{name} {ver}+'")
    return problems


class TestCompatibilityDocs:
    """Docs version statements stay in sync with pyproject.toml."""

    @pytest.mark.parametrize("doc", [_INSTALLATION_DOC, "docs/docs/faq.md"])
    def test_python_range_is_stated(self, doc: str) -> None:
        minors = _supported_minors()
        expected = f"Python 3.{minors[0]} to 3.{minors[-1]}"
        assert expected in _read_text(PROJECT_ROOT / doc), f"{doc} must state {expected!r}"

    def test_installation_table_matches_extras(self) -> None:
        rows = _table_rows(_read_text(PROJECT_ROOT / _INSTALLATION_DOC), "| Extra |")
        names = [_normalize_extra_name(r[0].strip("`")) for r in rows]
        assert len(names) == len(set(names)), f"{_INSTALLATION_DOC} extras table has duplicate rows"
        extras = {_normalize_extra_name(k): v for k, v in _load_extras().items() if k not in _NON_USER_EXTRAS}
        assert set(names) == set(extras), f"{_INSTALLATION_DOC} extras table rows differ from pyproject extras"
        problems: list[str] = []
        for name, row in zip(names, rows):
            problems += _bound_problems(name, row[-1].lower(), _extra_requirements(extras[name]))
        assert not problems, "\n".join(problems)

    def test_compute_framework_table_matches_extras(self) -> None:
        rows = _table_rows(_read_text(PROJECT_ROOT / "docs/docs/chapter1/compute-frameworks.md"), "Dependencies")
        frameworks = {m.group(1): row for row in rows if (m := re.search(r"\*\*(\w+)\*\*", row[0]))}
        assert set(frameworks) == set(_FRAMEWORK_EXTRA), (
            "compute-frameworks table rows differ from the known frameworks"
        )
        extras = _load_extras()
        problems: list[str] = []
        for framework, extra in _FRAMEWORK_EXTRA.items():
            if extra is not None:
                reqs = _extra_requirements(extras[extra])
                problems += _bound_problems(framework, frameworks[framework][-1].lower(), reqs)
        assert not problems, "\n".join(problems)


class TestToxConfig:
    """Validate the tox settings the CI and release workflows depend on."""

    TOX_INSTALL = re.compile(r"\binstall\b.*(?<![\w-])tox(?![\w-])")
    TOX_PIN = re.compile(r"uv tool install tox==\S+ --with tox-uv==\S+")

    @staticmethod
    def _tox_parser() -> configparser.ConfigParser:
        parser = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=("#",))
        assert parser.read(PROJECT_ROOT / "tox.ini", encoding="utf-8"), "tox.ini not found"
        return parser

    @staticmethod
    def _workflow(name: str) -> dict[str, Any]:
        config: dict[str, Any] = yaml.safe_load(_read_text(PROJECT_ROOT / ".github" / "workflows" / name))
        return config

    @classmethod
    def _workflow_jobs(cls, name: str) -> dict[str, Any]:
        jobs: dict[str, Any] = cls._workflow(name)["jobs"]
        return jobs

    def test_tox_opts_out_of_venv_redirect(self) -> None:
        """tox >= 4.64 otherwise writes a .venv redirect file that makes the release job's `uv lock` fail."""
        parser = self._tox_parser()
        assert not parser.getboolean("tox", "venv_redirect", fallback=True), (
            "tox.ini must set `venv_redirect = false` under [tox]"
        )

    def test_workflows_pin_the_same_tox(self) -> None:
        pins: dict[str, set[str]] = {}
        for workflow in sorted((PROJECT_ROOT / ".github" / "workflows").glob("*.y*ml")):
            for line in _read_text(workflow).splitlines():
                command = line.strip()
                if command.startswith("#") or not self.TOX_INSTALL.search(command):
                    continue
                match = self.TOX_PIN.search(command)
                assert match, (
                    f"{workflow.name} must install `uv tool install tox==X --with tox-uv==Y`, found: {command}"
                )
                pins.setdefault(workflow.name, set()).add(match.group(0))
        assert {"ci.yaml", "release.yaml"} <= pins.keys(), f"ci.yaml and release.yaml must install tox: {pins}"
        assert len(set().union(*pins.values())) == 1, f"workflows must install the same tox and tox-uv: {pins}"

    UV_INSTALL = re.compile(r"\bpip install\b.*(?<![\w-])uv(?![\w-])")
    UV_PIN = re.compile(r"(?<![\w-])uv==([\w.+!-]+)")

    @staticmethod
    def _uv_tool_config() -> dict[str, Any]:
        with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
            config: dict[str, Any] = tomllib.load(handle)["tool"]["uv"]
        return config

    def test_workflows_pin_the_same_uv(self) -> None:
        """Every workflow pins one uv, for pip and for tox-uv, satisfying [tool.uv] required-version."""
        pins: dict[str, set[str]] = {}
        for workflow in sorted((PROJECT_ROOT / ".github" / "workflows").glob("*.y*ml")):
            for line in _read_text(workflow).splitlines():
                command = line.strip()
                if command.startswith("#") or not (self.UV_INSTALL.search(command) or self.TOX_INSTALL.search(command)):
                    continue
                match = self.UV_PIN.search(command)
                assert match, f"{workflow.name} must pin `uv==X` (pip install or tox `--with uv==X`), found: {command}"
                pins.setdefault(workflow.name, set()).add(match.group(1))
        assert {"ci.yaml", "release.yaml"} <= pins.keys(), f"ci.yaml and release.yaml must install uv: {pins}"
        versions = set().union(*pins.values())
        assert len(versions) == 1, f"workflows must install the same uv: {pins}"
        required = self._uv_tool_config().get("required-version")
        assert required, "pyproject.toml [tool.uv] must set required-version"
        version = Version(next(iter(versions)))
        assert SpecifierSet(required).contains(version), f"uv=={version} violates required-version {required}"

    def test_lock_satisfies_constraint_dependencies(self) -> None:
        """Every locked version of a constrained package satisfies its constraint."""
        constraints = self._uv_tool_config().get("constraint-dependencies", [])
        assert constraints, "pyproject.toml [tool.uv] must set constraint-dependencies"
        with (PROJECT_ROOT / "uv.lock").open("rb") as handle:
            packages = tomllib.load(handle)["package"]
        for entry in constraints:
            requirement = Requirement(entry)
            for package in packages:
                if canonicalize_name(package["name"]) != canonicalize_name(requirement.name):
                    continue
                assert requirement.specifier.contains(Version(package["version"]), prereleases=True), (
                    f"uv.lock pins {package['name']} {package['version']}, violating constraint {entry}"
                )

    def test_tox_splits_tests_from_lint(self) -> None:
        """Plain `tox` runs python311 and lint; lint tools run only in the lint env."""
        parser = self._tox_parser()
        envlist = parser.get("tox", "envlist")
        envs = set(re.findall(r"[\w-]+", envlist))
        assert {"python311", "lint"} <= envs, f"envlist lacks python311/lint: {envlist}"
        assert "python310" not in envs, f"envlist must not include python310: {envlist}"
        assert parser.has_section("testenv:lint"), "tox.ini needs a [testenv:lint] section"
        lint = parser.get("testenv:lint", "commands", fallback="")
        for tool in ("ruff format", "ruff check", "pip-licenses", "mypy", "bandit"):
            assert tool in lint, f"[testenv:lint] commands must run {tool}"
        base = parser.get("testenv", "commands")
        assert "pytest" in base, "[testenv] commands must run pytest"
        for tool in ("ruff", "mypy", "bandit", "pip-licenses"):
            assert not re.search(rf"(?<![\w-]){tool}(?![\w-])", base), f"[testenv] commands must not run {tool}"
        assert "pytest" not in lint, "[testenv:lint] commands must not run pytest"
        bandit = [line.strip() for line in lint.splitlines() if line.strip().startswith("bandit")]
        assert bandit == [
            "bandit -c pyproject.toml -r -q -x ./tests .",
            "bandit -c pyproject.toml -r -q -s B105,B106 tests",
        ], f"bandit must run all rules outside tests and skip only B105/B106 in tests: {bandit}"
        overridden = [
            key
            for key in ("extras", "deps", "skip_install", "runner", "package")
            if parser.has_option("testenv:lint", key)
        ]
        assert not overridden, f"[testenv:lint] must inherit the full [testenv] install, overrides: {overridden}"
        pin = re.fullmatch(r"python(3\.\d+)", parser.get("testenv:lint", "basepython", fallback=""))
        assert pin, "[testenv:lint] must pin `basepython = python3.X` so it builds when tox runs on another Python"
        requires = _load_project()["requires-python"]
        assert SpecifierSet(requires).contains(pin.group(1)), f"lint basepython {pin.group(1)} violates {requires}"

    def test_windows_lint_matches_linux_ci(self) -> None:
        """Windows tox lint must type-check as linux and not rewrite ATTRIBUTION.md."""
        with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
            assert tomllib.load(handle)["tool"]["mypy"]["platform"] == "linux"
        setenv_lines = [line.strip() for line in self._tox_parser().get("testenv", "setenv").splitlines()]
        assert "win32: NO_WRITE_ATTRIBUTION_MD = 1" in setenv_lines

    def test_bandit_exclude_dirs_skip_only_artifact_dirs(self) -> None:
        """Bandit exclude entries must match only artifact dirs, never shipped or test files."""
        with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
            entries = tomllib.load(handle)["tool"]["bandit"]["exclude_dirs"]

        def excluded_forms(path: str) -> set[str]:
            win_path = ("." + ntpath.sep if path.startswith("./") else "") + ntpath.normpath(path)
            forms: set[str] = set()
            if any(entry in path or fnmatch.fnmatchcase(path, entry) for entry in entries):
                forms.add("posix")
            if any(
                entry in win_path or fnmatch.fnmatchcase(ntpath.normcase(win_path), ntpath.normcase(entry))
                for entry in entries
            ):
                forms.add("windows")
            return forms

        skipped: list[str] = []
        for top in ("mloda", "mloda_plugins"):
            for file in (PROJECT_ROOT / top).rglob("*.py"):
                path = "./" + file.relative_to(PROJECT_ROOT).as_posix()
                if excluded_forms(path):
                    skipped.append(path)
        for file in (PROJECT_ROOT / "tests").rglob("*.py"):
            path = file.relative_to(PROJECT_ROOT).as_posix()
            if excluded_forms(path):
                skipped.append(path)
        assert not skipped, f"bandit would skip shipped or test files: {skipped}"

        artifacts = [
            "./build/lib/mloda/x.py",
            "./dist/x.py",
            "./.venv/lib/x.py",
            "./venv/lib/x.py",
            "./.tox/lint/x.py",
            "./attribution/attributions.py",
            "./mloda.egg-info/x.py",
            "./.cache/mloda-main/x.py",
            "./.claude/worktrees/w/x.py",
            "./.vscode/x.py",
            "./lib/site-packages/x.py",
        ]
        kept = [path for path in artifacts if excluded_forms(path) != {"posix", "windows"}]
        assert not kept, f"bandit must exclude artifact paths under POSIX and Windows matching: {kept}"

    def _env_setenv_defaults(self, env: str) -> tuple[dict[str, str], dict[str, str], str]:
        parser = self._tox_parser()
        sections = [name for name in parser.sections() if name.replace(" ", "") == f"testenv:{env}"]
        assert len(sections) == 1, f"tox.ini needs exactly one [testenv:{env}] section: {parser.sections()}"
        setenv: dict[str, str] = {}
        for line in parser.get(sections[0], "setenv", fallback="").splitlines():
            key, sep, value = line.partition("=")
            if sep:
                setenv[key.strip()] = value.strip()
        defaults = {key: re.sub(r"^\{env:.*:([^:}]*)\}$", r"\1", value) for key, value in setenv.items()}
        return setenv, defaults, parser.get(sections[0], "commands", fallback="")

    def test_default_env_checks_the_skip_count(self) -> None:
        """The base [testenv] must default CHECK_SKIP_COUNT to 1 (README badge guard and skip pin rely on it)."""
        setenv = self._tox_parser().get("testenv", "setenv", fallback="")
        assert re.search(r"^\s*CHECK_SKIP_COUNT\s*=\s*\{env:CHECK_SKIP_COUNT:1\}\s*$", setenv, re.M), setenv

    def test_mcp_env_fails_when_its_smoke_test_is_skipped(self) -> None:
        """The mcp env runs one stdio smoke test; a failed `mcp` import must not skip it into a green run."""
        setenv, defaults, _ = self._env_setenv_defaults("mcp")
        assert defaults.get("CHECK_SKIP_COUNT") == "1", f"[testenv:mcp] must default CHECK_SKIP_COUNT to 1: {setenv}"
        assert defaults.get("EXPECTED_SKIP_COUNT") == "0", (
            f"[testenv:mcp] must default EXPECTED_SKIP_COUNT to 0: {setenv}"
        )

    def test_spark_env_gates_on_skip_count_and_runs_the_coverage_guard(self) -> None:
        """The spark env must gate on its skip count and run the mixin coverage guard."""
        setenv, defaults, commands = self._env_setenv_defaults("spark")
        assert defaults.get("CHECK_SKIP_COUNT") == "1", f"[testenv:spark] must default CHECK_SKIP_COUNT to 1: {setenv}"
        assert "EXPECTED_SKIP_COUNT" in defaults, f"[testenv:spark] must set EXPECTED_SKIP_COUNT: {setenv}"
        assert "tests/test_plugins/test_mixin_consumer_coverage.py" in commands, (
            f"[testenv:spark] must run the mixin coverage guard: {commands}"
        )

    def test_spark_env_uses_thread_timeout_method(self) -> None:
        """The spark env must time out via a thread, scoped to the test function only."""
        parser = self._tox_parser()
        sections = [name for name in parser.sections() if name.replace(" ", "") == "testenv:spark"]
        assert len(sections) == 1, f"tox.ini needs exactly one [testenv:spark] section: {parser.sections()}"
        commands = parser.get(sections[0], "commands", fallback="")
        assert "--timeout-method=thread" in commands, f"[testenv:spark] must use --timeout-method=thread: {commands}"
        assert "timeout_func_only=true" in commands, f"[testenv:spark] must set timeout_func_only=true: {commands}"

    @pytest.mark.parametrize(
        ("env", "python", "pins", "modules"),
        [
            ("pandas2", "3.11", ("pandas<3", "numpy<2.4"), ("pandas", "numpy")),
            ("duckdb1", "3.13", ("duckdb<2",), ("duckdb",)),
        ],
    )
    def test_ci_runs_pinned_major_env(
        self, env: str, python: str, pins: tuple[str, ...], modules: tuple[str, ...]
    ) -> None:
        """Lockfile everywhere except one dependency, pinned to another major via commands_pre."""
        parser = self._tox_parser()
        sections = [name for name in parser.sections() if name.replace(" ", "") == f"testenv:{env}"]
        assert len(sections) == 1, f"tox.ini needs exactly one [testenv:{env}] section: {parser.sections()}"
        section = sections[0]
        overridden = [key for key in ("runner", "deps", "package", "extras") if parser.has_option(section, key)]
        assert not overridden, f"[testenv:{env}] must inherit the lockfile install from [testenv]: {overridden}"
        lines = [ln.strip() for ln in parser.get(section, "commands_pre", fallback="").splitlines() if ln.strip()]
        installs = [i for i, ln in enumerate(lines) if ln.startswith("uv pip install") and all(p in ln for p in pins)]
        assert installs, f"commands_pre needs a `uv pip install` line with {pins}: {lines}"
        guards = [
            ln for ln in lines[installs[0] + 1 :] if all(word in ln for word in (*modules, "assert", "__version__"))
        ]
        assert guards, f"commands_pre needs an assert on {modules} __version__ after the install line: {lines}"
        matrix = self._workflow_jobs("ci.yaml")["build"]["strategy"]["matrix"]["include"]
        assert any(str(e.get("python-version")) == python and e.get("toxenv") == f"-e {env}" for e in matrix), (
            f"ci.yaml build matrix needs an include entry for python {python} with toxenv '-e {env}': {matrix}"
        )

    def test_bare_env_runs_readme_first_example_in_ci(self) -> None:
        """The bare env installs no extras and runs the README first example; CI must run it."""
        parser = self._tox_parser()
        sections = [name for name in parser.sections() if name.replace(" ", "") == "testenv:bare"]
        assert len(sections) == 1, f"tox.ini needs exactly one [testenv:bare] section: {parser.sections()}"
        assert parser.getboolean(sections[0], "skip_install", fallback=False), "[testenv:bare] must skip_install"
        assert "tests.readme_first_run" in parser.get(sections[0], "commands", fallback=""), (
            "[testenv:bare] commands must run tests.readme_first_run"
        )
        matrix = self._workflow_jobs("ci.yaml")["build"]["strategy"]["matrix"]["include"]
        assert any(e.get("toxenv") == "-e bare" for e in matrix), f"ci.yaml build matrix needs '-e bare': {matrix}"

    def test_readme_first_example_is_a_python_block_with_output(self) -> None:
        readme = _read_text(PROJECT_ROOT / "README.md")
        code, output = first_example(readme)
        assert "PythonDictFramework" in code, "the first README example must run on a bare install"
        fragment = urlsplit(README_URL).fragment
        assert fragment, f"demo.README_URL must link a README anchor: {README_URL}"
        assert _anchor_precedes_first_example(readme, fragment), (
            f"`mloda demo` links #{fragment}: README needs that anchor before the first ```{RUNNABLE_TAG} block"
        )
        (run_all,) = [
            node
            for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run_all"
        ]
        keywords = {kw.arg: ast.literal_eval(kw.value) for kw in run_all.keywords if kw.arg in ("features", "api_data")}
        assert keywords == {"features": REQUEST["features"], "api_data": REQUEST["data"]}, (
            "`mloda demo` must run the README first example"
        )
        assert output and output.strip(), (
            "the first README example must be followed by its ```text or ```python output block"
        )
        install_page = _read_text(PROJECT_ROOT / _INSTALLATION_DOC)
        assert code in install_page and output.strip() in install_page, (
            "the install page Quick Start must mirror the README first example"
        )

    def test_ci_runs_lint_env(self) -> None:
        jobs = self._workflow_jobs("ci.yaml")
        assert "lint" in jobs, "ci.yaml needs a lint job"
        tox_lint = re.compile(r"tox\s+-e\s+lint\b")
        versions = {str(v) for v in jobs["lint"].get("strategy", {}).get("matrix", {}).get("python-version", [])}
        assert versions == {"3.11", "3.14"}, f"lint job must matrix python-version over 3.11 and 3.14: {versions}"
        override = "-x testenv:lint.base_python=python${{ matrix.python-version }}"
        assert any(
            tox_lint.search(str(s.get("run", ""))) and override in str(s.get("run", ""))
            for s in jobs["lint"].get("steps", [])
        ), f"lint step must override the base Python with the matrix version: `tox -e lint {override}`"
        pin = self._tox_parser().get("testenv:lint", "basepython", fallback="").removeprefix("python")
        assert pin in versions, f"[testenv:lint] basepython {pin!r} must be one of the lint matrix versions {versions}"
        assert not any(tox_lint.search(str(s.get("run", ""))) for s in jobs["build"].get("steps", [])), (
            "build job must not run `tox -e lint`"
        )

    def test_ci_build_job_derives_workers_from_nproc(self) -> None:
        steps = self._workflow_jobs("ci.yaml")["build"]["steps"]
        write = re.compile(r"PYTEST_WORKERS=\$\(\(.*nproc.*\b3\b.*\)\).*GITHUB_ENV")
        assert any(write.search(line) for s in steps for line in str(s.get("run", "")).splitlines()), (
            "build job must write nproc, capped at 3, into PYTEST_WORKERS via $GITHUB_ENV"
        )
        hardcoded = [s for s in steps if "PYTEST_WORKERS" in (s.get("env") or {})]
        assert not hardcoded, "no build step may hardcode PYTEST_WORKERS in env"

    def test_ci_python312_spawn_entry_gets_longer_tox_timeout(self) -> None:
        """The spawn-default python312 entry runs much longer, so its tox step needs more headroom."""
        steps = self._workflow_jobs("ci.yaml")["build"]["steps"]
        tox_steps = [s for s in steps if str(s.get("run", "")).startswith("tox ")]
        assert len(tox_steps) == 1, (
            f"build job needs exactly one step whose run starts with `tox `, found {len(tox_steps)}"
        )
        (tox_step,) = tox_steps
        timeout = str(tox_step.get("timeout-minutes", ""))
        expr = r"\$\{\{\s*matrix\.toxenv == '-e python312'\s*&&\s*(\d+)\s*\|\|\s*(\d+)\s*\}\}"
        match = re.fullmatch(expr, timeout.strip())
        assert match, (
            f"tox step timeout-minutes must be `${{{{ matrix.toxenv == '-e python312' && N || M }}}}`: {timeout!r}"
        )
        assert int(match.group(1)) > int(match.group(2)), "python312 timeout must exceed the fallback timeout"
        matrix = self._workflow_jobs("ci.yaml")["build"]["strategy"]["matrix"]["include"]
        assert any(e.get("toxenv") == "-e python312" for e in matrix), (
            f"ci.yaml build matrix needs '-e python312' for the timeout expression to apply: {matrix}"
        )
        setenv, defaults, _ = self._env_setenv_defaults("python312")
        assert defaults.get("MLODA_MP_START_METHOD") == "spawn", (
            f"[testenv:python312] must default MLODA_MP_START_METHOD to spawn: {setenv}"
        )

    def test_release_license_write_runs_lint_env(self) -> None:
        steps = [s for job in self._workflow_jobs("release.yaml").values() for s in job.get("steps", [])]
        writers = [s for s in steps if "TOX_WRITE_THIRD_PARTY_LICENSES" in (s.get("env") or {})]
        assert writers, "release.yaml needs a step setting TOX_WRITE_THIRD_PARTY_LICENSES"
        for step in writers:
            run = str(step.get("run", ""))
            envs = {env for arg in re.findall(r"-e\s+(\S+)", run) for env in arg.split(",")}
            assert "lint" in envs, f"license step must run tox -e with lint: {run}"

    def test_ci_cancels_only_superseded_pr_runs(self) -> None:
        concurrency = self._workflow("ci.yaml").get("concurrency", {})
        assert concurrency.get("cancel-in-progress") is True, "ci.yaml must cancel in-progress runs"
        group = str(concurrency.get("group", ""))
        assert "pull_request" in group and "run_id" in group, (
            f"concurrency group must be unique per push run (run_id) and shared per PR: {group}"
        )


class TestReadmeTestCountBadge:
    @pytest.mark.parametrize("floor, count", [(28_847, 28_847), (24_000, 30_000), (27_000, 28_847)])
    def test_badge_floor_problem_accepts_floor_in_band(self, floor: int, count: int) -> None:
        assert badge_floor_problem(floor, count) is None

    @pytest.mark.parametrize(
        "floor, count",
        [(28_848, 28_847), (23_999, 30_000), (2_800, 28_847), (1, 11_111), (20_000, 10_999)],
    )
    def test_badge_floor_problem_rejects_floor_outside_band(self, floor: int, count: int) -> None:
        problem = badge_floor_problem(floor, count)
        suggested = suggested_badge_floor(count)
        assert problem is not None
        assert f"{suggested:,}" in problem
        assert f"{suggested:,}".replace(",", "%2C") + "%2B" in problem
        assert badge_floor_problem(suggested, count) is None

    @pytest.mark.parametrize("count, expected", [(28_847, 27_000), (11_111, 10_000), (100, 95)])
    def test_suggested_badge_floor(self, count: int, expected: int) -> None:
        assert suggested_badge_floor(count) == expected

    def test_readme_badge_floor_reads_the_badge(self) -> None:
        readme = '<img alt="Tests: 27,000+" src="https://img.shields.io/badge/tests-27%2C000%2B-brightgreen">'
        assert readme_badge_floor(readme) == 27_000

    @pytest.mark.parametrize(
        "readme",
        [
            "# Title\nno badge here\n",
            '<img alt="Tests: 27000+" src="https://img.shields.io/badge/tests-27000%2B-brightgreen">',
            '<img alt="Tests: 27,000" src="https://img.shields.io/badge/tests-27%2C000-brightgreen">',
            '<img alt="Tests: 25,000+" src="https://img.shields.io/badge/tests-27%2C000%2B-brightgreen">',
        ],
        ids=["missing", "no-separator", "no-plus", "alt-mismatch"],
    )
    def test_readme_badge_floor_rejects_a_missing_or_malformed_badge(self, readme: str) -> None:
        with pytest.raises(AssertionError):
            readme_badge_floor(readme)

    def test_readme_badge_matches_collected_test_count(self, request: pytest.FixtureRequest) -> None:
        if os.environ.get("CHECK_SKIP_COUNT") != "1":
            pytest.skip("only the full pinned tox run collects every test")
        floor = readme_badge_floor(_read_text(PROJECT_ROOT / "README.md"))
        count = request.session.testscollected
        assert count > 0
        problem = badge_floor_problem(floor, count)
        assert problem is None, problem


_CODE = 'print("hi")\n'
_OUT = "hi\n"
_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
_FIRST_RUNNABLE_FENCE = re.compile(rf"```{RUNNABLE_TAG}\n")


def _github_slug(heading: str) -> str:
    """GitHub's heading anchor: lowercase, drop punctuation, spaces to hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def _anchor_precedes_first_example(readme: str, fragment: str) -> bool:
    """True if an HTML anchor or heading slug named fragment sits before the first runnable python block."""
    fence = _FIRST_RUNNABLE_FENCE.search(readme)
    if fence is None:
        return False
    head = readme[: fence.start()]
    html = re.compile(rf"""<a\s+(?:[^>]*\s)?(?:id|name)\s*=\s*["']{re.escape(fragment)}["']""", re.IGNORECASE)
    return bool(html.search(head)) or any(_github_slug(m.group(1)) == fragment for m in _HEADING.finditer(head))


class TestReadmeFirstExampleParsing:
    """first_example pairs the first ```python block with the output block right after it."""

    @pytest.mark.parametrize("output_info", ["text", "python output"])
    @pytest.mark.parametrize("between", ["\n", "\n\n", "\n\n\n"], ids=["adjacent", "one-blank", "two-blanks"])
    def test_output_block_directly_after_the_first_python_block(self, output_info: str, between: str) -> None:
        readme = f"# R\n\n```python\n{_CODE}```{between}```{output_info}\n{_OUT}```\n"
        assert first_example(readme) == (_CODE, _OUT)

    def test_highlighted_output_is_not_taken_as_the_first_python_block(self) -> None:
        readme = f"# R\n\n```python output\nstale\n```\n\n```python\n{_CODE}```\n\n```python output\n{_OUT}```\n"
        assert first_example(readme) == (_CODE, _OUT)

    @pytest.mark.parametrize(
        "tail",
        [
            "",
            f"\nProse.\n\n```python output\n{_OUT}```\n",
            f"\n```python  output\n{_OUT}```\n",
            f"\n```python outputs\n{_OUT}```\n",
            f"\n```py\n{_OUT}```\n",
        ],
        ids=["none", "after-prose", "double-space", "outputs", "py"],
    )
    def test_no_output_block_directly_after(self, tail: str) -> None:
        assert first_example(f"# R\n\n```python\n{_CODE}```\n{tail}") == (_CODE, None)

    @pytest.mark.parametrize(
        ("readme", "expected"),
        [
            (f"# R\n\n## 30-Second Example\n\n```python\n{_CODE}```\n", True),
            (f'# R\n\n## How it works\n\n<a id="30-second-example"></a>\n\n```python\n{_CODE}```\n', True),
            (f"# R\n\n<a name='30-second-example'></a>\n\n```python\n{_CODE}```\n", True),
            (f"# R\n\n```python output\nstale\n```\n\n## 30-Second Example\n\n```python\n{_CODE}```\n", True),
            (f"# R\n\n## How it works\n\n```python\n{_CODE}```\n", False),
            (f"# R\n\n## 30-Second Examples\n\n```python\n{_CODE}```\n", False),
            (f"# R\n\n```python\n{_CODE}```\n\n## 30-Second Example\n", False),
            (f'# R\n\n```python\n{_CODE}```\n\n<a id="30-second-example"></a>\n', False),
            ('# R\n\n<a id="30-second-example"></a>\n', False),
        ],
        ids=[
            "heading-slug",
            "html-id",
            "html-name",
            "heading-after-python-output",
            "missing",
            "other-heading",
            "heading-after-first-python-block",
            "html-after-first-python-block",
            "no-python-block",
        ],
    )
    def test_demo_anchor_precedes_first_python_block(self, readme: str, expected: bool) -> None:
        assert _anchor_precedes_first_example(readme, "30-second-example") is expected


class TestReleaseWorkflow:
    """Releases use PyPI Trusted Publishing with a TestPyPI stage, no stored token."""

    ACTION = "pypa/gh-action-pypi-publish"
    PINNED = re.compile(r"^pypa/gh-action-pypi-publish@[0-9a-f]{40}$")
    EXPECTED_PUBLISHERS = {("release.yaml", "publish_testpypi"), ("publish-pypi.yaml", "publish_pypi")}

    EXPECTED_PERMISSIONS = {
        "publish_testpypi": {"id-token": "write"},
        "publish_pypi": {"contents": "read", "id-token": "write"},
    }
    # Must match the environment each Trusted Publisher is limited to on (Test)PyPI.
    EXPECTED_ENVIRONMENTS = {"publish_testpypi": "testpypi", "publish_pypi": "pypi"}

    @staticmethod
    def _workflow_names() -> list[str]:
        folder = PROJECT_ROOT / ".github" / "workflows"
        return sorted(p.name for p in folder.glob("*.y*ml"))

    @classmethod
    def _all_jobs(cls) -> dict[tuple[str, str], dict[str, Any]]:
        return {
            (name, job_name): job
            for name in cls._workflow_names()
            for job_name, job in TestToxConfig._workflow_jobs(name).items()
        }

    @staticmethod
    def _needs(job: dict[str, Any]) -> set[str]:
        needs = job.get("needs", [])
        return {needs} if isinstance(needs, str) else set(needs)

    def test_no_stored_pypi_token_or_twine_upload(self) -> None:
        for path in sorted((PROJECT_ROOT / ".github" / "workflows").glob("*.y*ml")):
            text = _read_text(path)
            assert "PYPI_API_TOKEN" not in text, f"{path.name} still references PYPI_API_TOKEN"
            assert "twine upload" not in text, f"{path.name} still runs twine upload"

    def test_only_expected_jobs_publish_with_oidc_only(self) -> None:
        jobs = self._all_jobs()
        publishers = {
            key
            for key, job in jobs.items()
            if any(str(s.get("uses", "")).startswith(self.ACTION) for s in job.get("steps", []))
        }
        assert publishers == self.EXPECTED_PUBLISHERS
        for key in publishers:
            job = jobs[key]
            assert job.get("permissions") == self.EXPECTED_PERMISSIONS[key[1]], f"{key} permissions"
            assert job.get("environment", {}).get("name") == self.EXPECTED_ENVIRONMENTS[key[1]], f"{key} environment"
            steps = job["steps"]
            assert not any(str(s.get("uses", "")).startswith("actions/checkout") for s in steps), f"{key} checkout"
            (publish,) = [s for s in steps if str(s.get("uses", "")).startswith(self.ACTION)]
            assert self.PINNED.match(publish["uses"]), f"{key} must pin the action by 40-hex SHA"
            has_url = "repository-url" in publish.get("with", {})
            if key[1] == "publish_testpypi":
                assert publish["with"]["repository-url"] == "https://test.pypi.org/legacy/"
            else:
                assert not has_url, f"{key} must publish to real PyPI"
        for key, job in jobs.items():
            if key not in publishers:
                assert "id-token" not in (job.get("permissions") or {}), f"{key} must not grant id-token"
        for name in self._workflow_names():
            assert "id-token" not in (TestToxConfig._workflow(name).get("permissions") or {}), f"{name} top-level"

    def test_wheel_is_built_once_and_flows_through_the_stages(self) -> None:
        jobs = self._all_jobs()
        builders = {
            key for key, job in jobs.items() if any("uv build" in str(s.get("run", "")) for s in job.get("steps", []))
        }
        assert builders == {("release.yaml", "build")}
        chain = ["build", "publish_testpypi", "attach_to_release"]
        for previous, current in zip(chain, chain[1:]):
            assert previous in self._needs(jobs[("release.yaml", current)]), f"{current} must need {previous}"

    def test_publish_pypi_is_manual_with_required_version(self) -> None:
        config = TestToxConfig._workflow("publish-pypi.yaml")
        by_key: dict[Any, Any] = config
        triggers: dict[str, Any] = by_key["on"] if "on" in by_key else by_key[True]
        assert set(triggers) == {"workflow_dispatch"}
        assert triggers["workflow_dispatch"]["inputs"]["version"]["required"] is True
