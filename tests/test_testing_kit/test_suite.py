"""ConformanceSuite hooks are validated at class creation: near-miss names on a test class are errors."""

from __future__ import annotations

import ast
import importlib.util
import pkgutil
import re
from pathlib import Path
from typing import Any, ClassVar

import pytest

import mloda._testing
from mloda._testing.framework_adapter import PythonDictAdapter
from mloda._testing.result import CheckResult
from mloda.provider import Cause
from mloda._testing.suite import ConformanceSuite, HookError, SwitchedOffError, assert_passed, check_hooks
from mloda.user.python_dict import PythonDictFramework


pytest_plugins = ["pytester"]


class _Plugin:
    pass


class _Base(ConformanceSuite, suite_base=True):
    match_names: ClassVar[tuple[str, ...]] = ()

    def input_data(self) -> list[str]:
        return []


def _hint(name: str, hook: str) -> str:
    return f"'{name}' is not a hook; did you mean '{hook}'? Rename it if it is not meant as one."


def test_misspelled_attribute_hook_raises_at_class_creation() -> None:
    with pytest.raises(HookError) as excinfo:

        class _Bad(_Base):
            plugin = _Plugin
            match_name = ("x",)

    message = str(excinfo.value)
    assert "_Bad" in message
    assert _hint("match_name", "match_names") in message
    assert "_testing" not in message


def test_misspelled_inherited_plugin_hook_raises() -> None:
    with pytest.raises(HookError) as excinfo:

        class _Bad(_Base):
            plugn = _Plugin

    assert _hint("plugn", "plugin") in str(excinfo.value)


def test_misspelled_method_hook_raises() -> None:
    with pytest.raises(HookError) as excinfo:

        class _Bad(_Base):
            def input_dat(self) -> list[str]:
                return []

    assert _hint("input_dat", "input_data") in str(excinfo.value)


def test_annotation_only_typo_raises() -> None:
    with pytest.raises(HookError) as excinfo:

        class _Bad(_Base):
            plugn: ClassVar[type[Any]]

    assert _hint("plugn", "plugin") in str(excinfo.value)


def test_multiple_failures_are_joined() -> None:
    with pytest.raises(HookError) as excinfo:

        class _Bad(_Base):
            plugn = _Plugin
            match_name = ("x",)

    assert str(excinfo.value) == "_Bad: " + _hint("match_name", "match_names") + "; " + _hint("plugn", "plugin")


def test_correct_subclass_with_unrelated_public_names_passes() -> None:
    class _Good(_Base):
        pytestmark = [pytest.mark.filterwarnings("ignore")]
        plugin = _Plugin
        match_names = ("x",)
        DATA = {"a": [1]}

        def setup_method(self) -> None:
            pass

        def input_data(self) -> list[str]:
            return ["x"]

        def build_rows(self) -> list[int]:
            return [1]

        match_values = ("x",)

        def _input_dat(self) -> None:
            pass

        def test_input_data(self) -> None:
            pass

    assert check_hooks(_Good) == CheckResult(check="hooks", subject="_Good", failures=())


def test_check_hooks_on_class_mutated_after_creation_returns_exact_failure() -> None:
    class _Good(_Base):
        plugin = _Plugin

    setattr(_Good, "match_name", ("x",))

    result = check_hooks(_Good)

    assert result == CheckResult(
        check="hooks",
        subject="_Good",
        failures=(_hint("match_name", "match_names"),),
    )


def test_check_hooks_on_root_suite_passes() -> None:
    assert check_hooks(ConformanceSuite) == CheckResult(check="hooks", subject="ConformanceSuite", failures=())


def test_second_level_suite_base_hook_becomes_known() -> None:
    class _Second(_Base, suite_base=True):
        extra_hook: ClassVar[int] = 0

    class _Good(_Second):
        extra_hook = 1

    assert check_hooks(_Good).failures == ()

    with pytest.raises(HookError) as excinfo:

        class _Bad(_Second):
            extra_hok = 1

    assert _hint("extra_hok", "extra_hook") in str(excinfo.value)


def test_suite_base_is_not_inherited() -> None:
    class _Plain(_Base):
        extra_setting = 1

    class _Child(_Plain):
        extra_settin = 2

    assert check_hooks(_Child).failures == ()


def test_plain_mixin_overriding_a_hook_is_allowed() -> None:
    class _Mixin:
        match_names: ClassVar[tuple[str, ...]] = ("x",)
        match_name: ClassVar[tuple[str, ...]] = ("y",)

        def input_data(self) -> list[str]:
            return ["x"]

    class _Good(_Mixin, _Base):
        plugin = _Plugin

    assert check_hooks(_Good).failures == ()


def _raises_name_error(parent: type) -> bool:
    # dont_inherit keeps this file's future import out of the probe source.
    code = compile("class Probe(Parent):\n    peer: Undefined\n", "<suite>", "exec", dont_inherit=True)
    try:
        exec(code, {"Parent": parent})  # nosec B102
    except NameError:
        return True
    return False


def test_unresolvable_annotation_behaves_like_a_plain_class() -> None:
    assert _raises_name_error(_Base) == _raises_name_error(object)


def test_default_compute_framework_is_python_dict() -> None:
    assert ConformanceSuite.compute_framework is PythonDictFramework


def _contract_base() -> type[ConformanceSuite]:
    class _Contract(ConformanceSuite, suite_base=True):
        def test_alpha(self) -> None:
            pass

        def test_beta(self) -> None:
            pass

    return _Contract


def _host_with(kind: str, declared: dict[str, Cause] | None) -> type[ConformanceSuite]:
    base = _contract_base()
    declared = declared or {}
    if kind == "redefined":

        class _Redefined(base):  # type: ignore[valid-type, misc]
            plugin = _Plugin
            switched_off = declared

            def test_alpha(self) -> None:
                pass

        return _Redefined
    if kind == "blanked":

        class _Blanked(base):  # type: ignore[valid-type, misc]
            plugin = _Plugin
            switched_off = declared
            test_alpha = None

        return _Blanked

    class _Mixin:
        def test_alpha(self) -> None:
            pass

    class _Mixed(_Mixin, base):  # type: ignore[valid-type, misc]
        plugin = _Plugin
        switched_off = declared

    return _Mixed


@pytest.mark.parametrize("kind", ["redefined", "blanked", "mixin"])
def test_undeclared_override_of_contract_test_raises(kind: str) -> None:
    with pytest.raises(SwitchedOffError) as excinfo:
        _host_with(kind, None)

    assert "test_alpha" in str(excinfo.value)
    assert "test_beta" not in str(excinfo.value)


@pytest.mark.parametrize("kind", ["redefined", "blanked", "mixin"])
def test_declared_override_of_contract_test_passes(kind: str) -> None:
    host = _host_with(kind, {"test_alpha": Cause.NOT_IMPLEMENTED})

    assert host.switched_off == {"test_alpha": Cause.NOT_IMPLEMENTED}


MARKS = [pytest.mark.skip(reason="x"), pytest.mark.skipif(True, reason="x"), pytest.mark.xfail(reason="x")]


@pytest.mark.parametrize("declare_all", [False, True])
@pytest.mark.parametrize("mark", MARKS)
def test_class_body_mark_requires_every_contract_test_declared(mark: Any, declare_all: bool) -> None:
    base = _contract_base()
    declared = {"test_alpha": Cause.BACKEND}
    if declare_all:
        declared["test_beta"] = Cause.BACKEND

    def build() -> type[ConformanceSuite]:
        class _Marked(base):  # type: ignore[valid-type, misc]
            plugin = _Plugin
            pytestmark = [mark]
            switched_off = declared

        return _Marked

    if declare_all:
        assert build().switched_off == declared
        return
    with pytest.raises(SwitchedOffError) as excinfo:
        build()

    message = str(excinfo.value)
    assert "test_beta" in message
    assert "test_alpha" not in message


@pytest.mark.parametrize(
    ("declared", "mentioned"),
    [({"test_alpa": Cause.OTHER}, ["test_alpa", "test_alpha"]), ({"test_alpha": "backend"}, ["test_alpha"])],
)
def test_invalid_switched_off_entry_raises(declared: Any, mentioned: list[str]) -> None:
    base = _contract_base()

    with pytest.raises(SwitchedOffError) as excinfo:

        class _Bad(base):  # type: ignore[valid-type, misc]
            plugin = _Plugin
            switched_off = declared

    assert all(name in str(excinfo.value) for name in mentioned)


def test_switched_off_set_raises_switched_off_error() -> None:
    base = _contract_base()

    with pytest.raises(SwitchedOffError):

        class _Bad(base):  # type: ignore[valid-type, misc]
            plugin = _Plugin
            switched_off = {"test_alpha"}


def test_child_host_replacing_switched_off_must_merge_parent_mapping() -> None:
    base = _contract_base()

    class _A(base):  # type: ignore[valid-type, misc]
        plugin = _Plugin
        switched_off = {"test_alpha": Cause.OTHER}

        def test_alpha(self) -> None:
            pass

    with pytest.raises(SwitchedOffError) as excinfo:

        class _B(_A):
            switched_off = {"test_beta": Cause.OTHER}

    message = str(excinfo.value)
    assert "test_alpha" in message
    assert "merg" in message


def test_switched_off_typo_is_a_hook_error() -> None:
    base = _contract_base()

    with pytest.raises(HookError) as excinfo:

        class _Bad(base):  # type: ignore[valid-type, misc]
            plugin = _Plugin
            switched_of = {"test_alpha": Cause.OTHER}

    assert _hint("switched_of", "switched_off") in str(excinfo.value)


def test_switched_off_defaults_to_empty() -> None:
    assert dict(ConformanceSuite.switched_off) == {}


def test_suite_base_may_redefine_parent_tests() -> None:
    base = _contract_base()

    class _Second(base, suite_base=True):  # type: ignore[valid-type, misc, call-arg]
        def test_alpha(self) -> None:
            pass

    class _Host(_Second):
        plugin = _Plugin

    assert _Host.plugin is _Plugin


@pytest.mark.parametrize("mark", MARKS)
def test_suite_base_with_skip_mark_is_rejected(mark: Any) -> None:
    with pytest.raises(SwitchedOffError):

        class _Bad(ConformanceSuite, suite_base=True):
            pytestmark = [mark]

            def test_alpha(self) -> None:
                pass


def _source_mixin() -> type:
    from mloda._testing.source.source_suite import SourceFeatureGroupTestMixin

    return SourceFeatureGroupTestMixin


def _column_discovery_mixin() -> type:
    from mloda._testing.source.column_discovery_suite import ColumnDiscoveryContractTestMixin

    return ColumnDiscoveryContractTestMixin


def _read_file_mixin() -> type:
    from mloda._testing.source.read_file_suite import ReadFileFGTestMixin

    return ReadFileFGTestMixin


def _time_window_suite() -> type:
    from mloda._testing.compute_framework.time_window_suite import TimeWindowRuleSuite

    return TimeWindowRuleSuite


def _filter_suite() -> type:
    from mloda._testing.compute_framework.filter_suite import FilterEngineSuite

    return FilterEngineSuite


def _read_db_mixin() -> type:
    from mloda._testing.source.read_db_suite import ReadDBFGTestMixin

    return ReadDBFGTestMixin


def _read_document_mixin() -> type:
    from mloda._testing.source.read_document_suite import ReadDocumentFGTestMixin

    return ReadDocumentFGTestMixin


def _file_loads_mixin() -> type:
    from mloda._testing.source.loads_into_framework_suite import FileLoadsIntoFrameworkTestMixin

    return FileLoadsIntoFrameworkTestMixin


def _file_loader_name_mixin() -> type:
    from mloda._testing.source.loads_into_framework_suite import FileLoaderNameTestMixin

    return FileLoaderNameTestMixin


def _db_loads_mixin() -> type:
    from mloda._testing.source.loads_into_framework_suite import DatabaseLoadsIntoFrameworkTestMixin

    return DatabaseLoadsIntoFrameworkTestMixin


def _document_loads_mixin() -> type:
    from mloda._testing.source.loads_into_framework_suite import DocumentLoadsIntoFrameworkTestMixin

    return DocumentLoadsIntoFrameworkTestMixin


_ADAPTER = {"adapter_class": PythonDictAdapter}


@pytest.mark.parametrize(
    ("get_mixin", "contract_test", "near_miss", "hook", "extra"),
    [
        (_source_mixin, "test_claims_its_own_source", "feature_group_clas", "feature_group_class", {}),
        (_column_discovery_mixin, "test_session_route_equals_the_group_call", "group_clss", "group_cls", {}),
        (_read_file_mixin, "test_file_claims_via_a_folder_entry", "write_fiel", "write_file", {}),
        (_read_db_mixin, "test_db_handle_names_one_credential", "credential_kee", "credential_key", {}),
        (
            _read_document_mixin,
            "test_doc_owns_exactly_the_expected_suffixes",
            "expected_sufixes",
            "expected_suffixes",
            {},
        ),
        (
            _file_loads_mixin,
            "test_loads_requested_columns",
            "write_fiel",
            "write_file",
            _ADAPTER,
        ),
        (
            _file_loader_name_mixin,
            "test_input_data_load_names_the_loader",
            "expected_loadr",
            "expected_loader",
            _ADAPTER,
        ),
        (
            _db_loads_mixin,
            "test_a_global_filter_returns_the_matching_rows",
            "credential_kee",
            "credential_key",
            _ADAPTER,
        ),
        (
            _document_loads_mixin,
            "test_loads_only_the_requested_outputs",
            "expected_tex",
            "expected_text",
            _ADAPTER,
        ),
    ],
)
def test_source_mixins_are_checked_conformance_suites(
    get_mixin: Any, contract_test: str, near_miss: str, hook: str, extra: dict[str, Any]
) -> None:
    mixin = get_mixin()

    with pytest.raises(SwitchedOffError) as switched:
        type("_Blanked", (mixin,), {contract_test: None, **extra})

    assert contract_test in str(switched.value)

    with pytest.raises(HookError) as hooked:
        type("_Typo", (mixin,), {near_miss: _Plugin, **extra})

    assert _hint(near_miss, hook) in str(hooked.value)


def test_no_testing_module_imports_a_plugin_feature_group_or_the_tests_tree() -> None:
    offenders = []
    for path in Path(mloda._testing.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [
                f"{path.name}: {n}"
                for n in names
                if n.startswith("mloda_plugins.feature_group") or n == "tests" or n.startswith("tests.")
            ]

    assert offenders == []


def _public_testing_modules() -> list[str]:
    found = pkgutil.walk_packages(mloda._testing.__path__, "mloda._testing.")
    return sorted(m.name for m in found if not m.ispkg and not m.name.rsplit(".", 1)[-1].startswith("_"))


def _declared_all_and_public_names(tree: ast.Module) -> tuple[list[Any] | None, list[str]]:
    declared: list[Any] | None = None
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            targets = [t for t in node.targets if isinstance(t, ast.Name)]
            names.update(t.id for t in targets)
            if len(node.targets) == 1 and targets and targets[0].id == "__all__":
                declared = ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return declared, sorted(n for n in names if n != "__all__" and not n.startswith("_"))


@pytest.mark.parametrize("module_name", _public_testing_modules())
def test_every_public_testing_module_pins_all_to_its_sorted_public_names(module_name: str) -> None:
    spec = importlib.util.find_spec(module_name)
    assert spec is not None and spec.origin is not None, module_name

    declared, expected = _declared_all_and_public_names(ast.parse(Path(spec.origin).read_text()))

    assert declared is not None, f"{module_name} has no plain top-level `__all__ = [...]` assignment"
    assert isinstance(declared, list), f"{module_name}: __all__ must be a list, got {type(declared).__name__}"
    missing = sorted(set(expected) - set(declared))
    extra = sorted(set(declared) - set(expected))
    assert declared == expected, f"{module_name}: __all__ must be sorted public names; missing={missing} extra={extra}"


def _testing_packages() -> list[str]:
    found = pkgutil.walk_packages(mloda._testing.__path__, "mloda._testing.")
    return sorted(["mloda._testing", *(m.name for m in found if m.ispkg)])


@pytest.mark.parametrize("package_name", _testing_packages())
def test_testing_package_init_defines_no_public_names(package_name: str) -> None:
    spec = importlib.util.find_spec(package_name)
    assert spec is not None and spec.origin is not None, package_name

    declared, public = _declared_all_and_public_names(ast.parse(Path(spec.origin).read_text()))

    assert (declared, public) == (None, []), f"{package_name} __init__ must define no public names or __all__"


def test_assert_passed_accepts_passing_result() -> None:
    assert_passed(CheckResult(check="c", subject="s"))


def test_assert_passed_fails_with_the_failures() -> None:
    result = CheckResult(check="c", subject="s", failures=("first problem", "second problem"))

    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_passed(result)

    message = str(excinfo.value)
    assert "first problem" in message and "second problem" in message


_WIRING_MODULE = """
from mloda._testing.compute_framework.filter_suite import FilterEngineSuite
from mloda._testing.framework_adapter import PythonDictAdapter
from mloda.core.abstract_plugins.compute_framework import ComputeFramework


class NoFilterFramework(ComputeFramework):
    pass


class NoFilterAdapter(PythonDictAdapter):
    def compute_framework(self):
        return NoFilterFramework


class TestNoFilter(FilterEngineSuite):
    adapter_class = NoFilterAdapter
"""

_LIFECYCLE_MODULE = """
from mloda._testing.compute_framework.filter_suite import FilterEngineSuite
from mloda._testing.framework_adapter import PythonDictAdapter

INSTANCES = []
SEEN = []


class RecordingAdapter(PythonDictAdapter):
    def __init__(self):
        self.opened = 0
        self.closed = False
        INSTANCES.append(self)

    def open(self):
        self.opened += 1

    def close(self):
        self.closed = True


class TestRecording(FilterEngineSuite):
    adapter_class = RecordingAdapter

    def test_first_adapter_is_open(self, adapter):
        assert adapter.opened == 1 and not adapter.closed
        SEEN.append(adapter)

    def test_second_adapter_is_a_new_open_one(self, adapter):
        assert adapter.opened == 1 and not adapter.closed
        assert all(adapter is not earlier for earlier in SEEN)
        SEEN.append(adapter)


def test_every_adapter_was_closed_and_each_was_opened_once():
    assert len(SEEN) == 2
    assert len(INSTANCES) > 2
    assert [a for a in INSTANCES if not a.closed] == []
    assert [a for a in INSTANCES if a.opened != 1] == []
"""


@pytest.mark.parametrize(
    "get_suite",
    [
        _filter_suite,
        _file_loads_mixin,
        _db_loads_mixin,
        _document_loads_mixin,
        _time_window_suite,
    ],
    ids=["filter", "file_loads", "db_loads", "document_loads", "time_window"],
)
def test_compute_framework_host_without_adapter_class_fails_at_class_creation(get_suite: Any) -> None:
    suite = get_suite()

    with pytest.raises(HookError) as excinfo:
        type("_NoAdapter", (suite,), {})

    assert "_NoAdapter" in str(excinfo.value)
    assert "adapter_class" in str(excinfo.value)


def test_compute_framework_host_missing_a_required_hook_fails_naming_it() -> None:
    from mloda._testing.compute_framework.host import ComputeFrameworkSuite
    from mloda._testing.framework_adapter import PythonDictAdapter

    class _NeedsHook(ComputeFrameworkSuite, suite_base=True):
        aspect = "filter"
        required_hooks = ("evaluate_rows",)

        def evaluate_rows(self) -> list[int]:
            raise NotImplementedError

    with pytest.raises(HookError) as excinfo:

        class _Missing(_NeedsHook):
            adapter_class = PythonDictAdapter

    assert "_Missing" in str(excinfo.value)
    assert "evaluate_rows" in str(excinfo.value)

    class _Provided(_NeedsHook):
        adapter_class = PythonDictAdapter

        def evaluate_rows(self) -> list[int]:
            return [1]

    assert _Provided.adapter_class is PythonDictAdapter


def test_time_window_host_without_implementation_fails_naming_it() -> None:
    from mloda._testing.framework_adapter import PythonDictAdapter

    with pytest.raises(HookError) as excinfo:
        type("_NoImplementation", (_time_window_suite(),), {"adapter_class": PythonDictAdapter})

    assert "_NoImplementation" in str(excinfo.value)
    assert "implementation" in str(excinfo.value)


_RELATION_WIRING_MODULE = """
from mloda._testing.compute_framework.relation_suite import SqlRelationWindowSuite
from mloda._testing.framework_adapter import PythonDictAdapter


class TestNoRelation(SqlRelationWindowSuite):
    adapter_class = PythonDictAdapter
"""


_MERGE_WIRING_MODULE = """
from mloda._testing.compute_framework.merge_suite import MergeEngineSuite
from mloda._testing.framework_adapter import PythonDictAdapter
from mloda.core.abstract_plugins.compute_framework import ComputeFramework


class NoMergeFramework(ComputeFramework):
    @classmethod
    def merge_engine(cls):
        raise NotImplementedError


class NoMergeAdapter(PythonDictAdapter):
    def compute_framework(self):
        return NoMergeFramework


class TestNoMerge(MergeEngineSuite):
    adapter_class = NoMergeAdapter
"""


_ASOF_WIRING_MODULE = """
from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite
from mloda._testing.framework_adapter import PythonDictAdapter
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.provider import BaseMergeEngine


class NoAsofFramework(ComputeFramework):
    @classmethod
    def merge_engine(cls):
        return BaseMergeEngine


class NoAsofAdapter(PythonDictAdapter):
    def compute_framework(self):
        return NoAsofFramework


class TestNoAsof(AsofMergeEngineSuite):
    adapter_class = NoAsofAdapter
"""


_DESELECT_TEMPORAL_CHECK = ["-k", "not test_declared_temporal_limits_are_gap_records"]


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("module", "select", "framework", "aspect"),
    [
        (_WIRING_MODULE, _DESELECT_TEMPORAL_CHECK, "NoFilterFramework", "filter"),
        (_RELATION_WIRING_MODULE, ["-k", "test_from_dict_basic or test_len"], "PythonDictFramework", "sql_relation"),
        (_MERGE_WIRING_MODULE, _DESELECT_TEMPORAL_CHECK, "NoMergeFramework", "merge"),
        (_ASOF_WIRING_MODULE, _DESELECT_TEMPORAL_CHECK, "NoAsofFramework", "asof merge"),
    ],
    ids=["filter", "relation", "merge", "asof"],
)
def test_framework_without_the_aspect_fails_with_the_wiring_message(
    pytester: pytest.Pytester, module: str, select: list[str], framework: str, aspect: str
) -> None:
    pytester.makepyfile(test_wiring=module)

    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", *select)

    outcomes = result.parseoutcomes()
    assert outcomes.get("errors", 0) > 0
    assert outcomes.get("passed", 0) == 0
    failed_lines = [line for line in result.stdout.str().splitlines() if line.startswith("E ") and "Failed:" in line]
    assert failed_lines
    assert all(framework in line and aspect in line for line in failed_lines)


def test_adapter_is_fresh_per_test_and_closed_afterwards(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(test_lifecycle=_LIFECYCLE_MODULE)

    result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "-p", "no:randomly")

    assert result.parseoutcomes().get("failed", 0) == 0
    assert result.ret == 0


def test_make_merge_link_uses_feature_group_itself_and_carries_the_settings() -> None:
    from mloda._testing.compute_framework.merge_suite import make_merge_link
    from mloda.core.abstract_plugins.components.index.index import Index
    from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
    from mloda.provider import FeatureGroup

    left, right = Index(("k", "a")), Index(("k", "b"))
    config = AsOfJoinConfig("lt", "rt", direction="forward")

    link = make_merge_link(JoinType.ASOF, left, right, config)

    assert link.left_feature_group is FeatureGroup
    assert link.right_feature_group is FeatureGroup
    assert link.jointype == JoinType.ASOF
    assert link.left_index == left
    assert link.right_index == right
    assert link.asof_config is config
    assert make_merge_link(JoinType.INNER, left, right).asof_config is None


def test_unsupported_cases_are_validated_at_class_creation() -> None:
    from mloda._testing.compute_framework.dtype_suite import DataTypeValidatorSuite
    from mloda._testing.framework_adapter import PandasAdapter
    from mloda.user import DataType

    with pytest.raises(SwitchedOffError, match="'nope' is not a case"):

        class _UnknownCase(DataTypeValidatorSuite):
            adapter_class = PandasAdapter
            unsupported_cases = {"nope": (Cause.BACKEND, "reason")}

    with pytest.raises(SwitchedOffError, match=r"must be \(Cause, reason\)"):

        class _BadCause(DataTypeValidatorSuite):
            adapter_class = PandasAdapter
            unsupported_cases = {"int8_col": ("backend", "reason")}  # type: ignore[dict-item]

    with pytest.raises(SwitchedOffError, match=r"must be \(Cause, reason\)"):

        class _BadReason(DataTypeValidatorSuite):
            adapter_class = PandasAdapter
            unsupported_cases = {"int8_col": (Cause.BACKEND, 5)}  # type: ignore[dict-item]

    with pytest.raises(SwitchedOffError, match="stored_as"):

        class _NonMappingStoredAs(DataTypeValidatorSuite):
            adapter_class = PandasAdapter
            unsupported_cases = {"int8_col": (Cause.BACKEND, "reason")}
            stored_as = ["int8_col"]  # type: ignore[assignment]

    with pytest.raises(SwitchedOffError, match="'timestamp_s_col'"):

        class _UndeclaredStoredAs(DataTypeValidatorSuite):
            adapter_class = PandasAdapter
            unsupported_cases = {"int8_col": (Cause.BACKEND, "reason")}
            stored_as = {"timestamp_s_col": DataType.TIMESTAMP_MILLIS}

    from mloda._testing.compute_framework.merge_suite import MergeEngineSuite
    from mloda._testing.framework_adapter import PyArrowAdapter

    with pytest.raises(SwitchedOffError, match="timestamp_us_dst_col"):

        class _DeclaredNotRead(DataTypeValidatorSuite):
            adapter_class = PandasAdapter
            unsupported_cases = {"timestamp_us_dst_col": (Cause.BACKEND, "reason")}
            stored_as = {"timestamp_us_dst_col": DataType.TIMESTAMP_MICROS}

    with pytest.raises(SwitchedOffError, match="join_utc_berlin"):

        class _MergeDeclaredNotRead(MergeEngineSuite):
            adapter_class = PyArrowAdapter
            unsupported_cases = {"join_utc_berlin": (Cause.BACKEND, "reason")}
            stored_as = {"join_utc_berlin": DataType.TIMESTAMP_MICROS}


ZONED_INNER = """
import pyarrow as pa

from mloda._testing.compute_framework.dtype_suite import DataTypeValidatorSuite
from mloda._testing.framework_adapter import PyArrowAdapter


class _UtcAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        fields = [pa.field(f.name, pa.timestamp("us", tz="UTC")) if pa.types.is_timestamp(f.type) else f for f in table.schema]
        return table.cast(pa.schema(fields))


class _BoomAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        raise ValueError("boom")


class TestFaithful(DataTypeValidatorSuite):
    adapter_class = PyArrowAdapter


class TestUtcOnly(DataTypeValidatorSuite):
    adapter_class = _UtcAdapter


class TestBoom(DataTypeValidatorSuite):
    adapter_class = _BoomAdapter
"""


def test_zoned_column_test_fails_hosts_that_lose_the_zone_or_raise_on_an_undeclared_case(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(test_inner=ZONED_INNER)

    result = pytester.runpytest_inprocess(
        "-p", "no:cacheprovider", "-p", "no:randomly", "--tb=short", "-rf", "-k", "zoned"
    )

    failed = [line for line in result.stdout.str().splitlines() if line.startswith("FAILED ")]
    assert failed
    assert all("TestFaithful" not in line for line in failed), failed
    assert any("TestUtcOnly" in line for line in failed), failed
    assert any("TestBoom" in line for line in failed), failed
    assert result.parseoutcomes().get("passed", 0) > 0


STRICT_ZONED_INNER = """
from mloda._testing.compute_framework.dtype_suite import DataTypeValidatorSuite
from mloda._testing.framework_adapter import PyArrowAdapter
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.divergence import Cause

ZONED = {
    case: (Cause.BACKEND, "zones are not held")
    for case in ("timestamp_us_dst_col", "timestamp_us_sub_hour_col", "timestamp_us_whole_hour_col")
}


class OddError(Exception):
    pass


class _TimeValueAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        raise TimeValueError(f"Column '{table.column_names[0]}' has zone {table.schema.field(0).type.tz} this backend cannot hold")


class _UnnamedAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        raise TimeValueError("this backend cannot hold the zone")


class _OddAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        raise OddError(f"Column '{table.column_names[0]}' has zone {table.schema.field(0).type.tz} this backend cannot hold")


class TestDeclaredButKept(DataTypeValidatorSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = ZONED


class TestUndeclaredRaises(DataTypeValidatorSuite):
    adapter_class = _TimeValueAdapter


class TestDeclaredRaises(DataTypeValidatorSuite):
    adapter_class = _TimeValueAdapter
    unsupported_cases = ZONED


class TestDeclaredUnnamed(DataTypeValidatorSuite):
    adapter_class = _UnnamedAdapter
    unsupported_cases = ZONED


class TestDeclaredRaisesOwnType(DataTypeValidatorSuite):
    adapter_class = _OddAdapter
    unsupported_cases = ZONED

    @classmethod
    def unsupported_error_types(cls):
        return (OddError,)
"""


def test_zoned_column_test_asserts_the_error_of_a_declared_case_and_the_value_of_an_undeclared_one(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(test_inner=STRICT_ZONED_INNER)

    result = pytester.runpytest_inprocess(
        "-p", "no:cacheprovider", "-p", "no:randomly", "--tb=short", "-rA", "-k", "zoned"
    )

    lines = result.stdout.str().splitlines()
    failed = [line for line in lines if line.startswith("FAILED ")]
    passed = [line for line in lines if line.startswith("PASSED ")]
    assert any("TestDeclaredButKept" in line for line in failed), failed
    assert any("TestUndeclaredRaises" in line for line in failed), failed
    assert any("TestDeclaredUnnamed" in line for line in failed), failed
    assert all("TestDeclaredRaises" not in line for line in failed), failed
    assert any("TestDeclaredRaises::" in line for line in passed), passed
    assert any("TestDeclaredRaisesOwnType" in line for line in passed), passed


STRICT_DTYPE_INNER = """
import pyarrow as pa

from mloda._testing.compute_framework.dtype_suite import DtypeExtractionSuite
from mloda._testing.framework_adapter import PyArrowAdapter
from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    TimeUnit,
    TimeValueError,
)
from mloda.core.abstract_plugins.components.divergence import Cause

TS_S = {"sem_ts_s": (Cause.BACKEND, "seconds are not held")}
SECONDS = ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.SECOND)
MICROS = ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND)


class _TimeValueAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        if any(pa.types.is_timestamp(f.type) for f in table.schema):
            raise TimeValueError(f"Column '{table.column_names[0]}' has a unit this backend cannot hold")
        return table


class TestStoredCorrect(DtypeExtractionSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = TS_S
    stored_as = {"sem_ts_s": SECONDS}


class TestStoredWrong(DtypeExtractionSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = TS_S
    stored_as = {"sem_ts_s": MICROS}


class TestDeclaredButKept(DtypeExtractionSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = TS_S


class TestNonTemporalDeclaredButKept(DtypeExtractionSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = {"sem_text": (Cause.BACKEND, "text is not held here")}


class OddError(Exception):
    pass


class _OddTextAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        if any(pa.types.is_string(f.type) for f in table.schema):
            raise OddError(f"Column '{table.column_names[0]}' holds text this backend cannot hold")
        return table


class TestNonTemporalRaises(DtypeExtractionSuite):
    adapter_class = _OddTextAdapter
    unsupported_cases = {"sem_text": (Cause.BACKEND, "text is not held here")}

    @classmethod
    def unsupported_error_types(cls):
        return (OddError,)


class TestDeclaredRaises(DtypeExtractionSuite):
    adapter_class = _TimeValueAdapter
    unsupported_cases = TS_S


class TestNonTemporalStoredAs(DtypeExtractionSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = {"sem_text": (Cause.BACKEND, "text is not held here")}
    stored_as = {"sem_text": ColumnSemantics(ColumnKind.TEXT)}


class _UnnamedTimeValueAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        if any(pa.types.is_timestamp(f.type) for f in table.schema):
            raise TimeValueError("a unit this backend cannot hold")
        return table


class TestDeclaredUnnamed(DtypeExtractionSuite):
    adapter_class = _UnnamedTimeValueAdapter
    unsupported_cases = TS_S


class TestDeclaredUnnamedOptOut(DtypeExtractionSuite):
    adapter_class = _UnnamedTimeValueAdapter
    unsupported_cases = TS_S
    unsupported_error_names_column = False
"""


def test_semantics_test_asserts_stored_as_or_the_error_of_a_declared_case(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(test_inner=STRICT_DTYPE_INNER)

    result = pytester.runpytest_inprocess(
        "-p",
        "no:cacheprovider",
        "-p",
        "no:randomly",
        "--tb=short",
        "-rA",
        "-k",
        "test_column_semantics_reads_arrow_meaning and (sem_ts_s or sem_text)",
    )

    lines = result.stdout.str().splitlines()
    failed = [line for line in lines if line.startswith("FAILED ")]
    passed = [line for line in lines if line.startswith("PASSED ")]
    assert any("TestStoredCorrect" in line and "sem_ts_s" in line for line in passed), (passed, failed)
    assert all("TestStoredCorrect" not in line for line in failed), failed
    assert any("TestStoredWrong" in line for line in failed), failed
    assert any("TestDeclaredButKept" in line for line in failed), failed
    assert any("TestDeclaredRaises" in line and "sem_ts_s" in line for line in passed), (passed, failed)
    assert any("TestNonTemporalDeclaredButKept::" in line and "sem_text" in line for line in failed), failed
    assert any("TestNonTemporalRaises::" in line and "sem_text" in line for line in passed), (passed, failed)
    assert all("TestNonTemporalRaises::" not in line for line in failed), failed
    assert any("TestNonTemporalStoredAs" in line and "sem_text" in line for line in passed), (passed, failed)
    assert all("TestNonTemporalStoredAs" not in line for line in failed), failed
    assert any("TestDeclaredUnnamed::" in line for line in failed), failed
    assert any("TestDeclaredUnnamedOptOut" in line and "sem_ts_s" in line for line in passed), (passed, failed)
    assert all("TestDeclaredUnnamedOptOut" not in line for line in failed), failed


STRICT_VALIDATOR_INNER = """
from mloda._testing.compute_framework.dtype_suite import DataTypeValidatorSuite
import pyarrow as pa
from mloda._testing.framework_adapter import PyArrowAdapter
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.divergence import Cause

TS = {"timestamp_s_col": (Cause.BACKEND, "seconds are not held")}


class _TimeValueAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        if any(pa.types.is_timestamp(f.type) for f in table.schema):
            raise TimeValueError(f"Column '{table.column_names[0]}' has a unit this backend cannot hold")
        return table


class TestStoredCorrect(DataTypeValidatorSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = TS
    stored_as = {"timestamp_s_col": DataType.TIMESTAMP_MICROS}


class TestStoredWrong(DataTypeValidatorSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = TS
    stored_as = {"timestamp_s_col": DataType.INT64}


class TestDeclaredButKept(DataTypeValidatorSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = TS


class TestNonTemporalDeclaredButKept(DataTypeValidatorSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = {"int8_col": (Cause.BACKEND, "int8 is not held here")}


class OddError(Exception):
    pass


class _OddIntAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        if any(pa.types.is_int8(f.type) for f in table.schema):
            raise OddError(f"Column '{table.column_names[0]}' holds int8 this backend cannot hold")
        return table


class TestNonTemporalRaises(DataTypeValidatorSuite):
    adapter_class = _OddIntAdapter
    unsupported_cases = {"int8_col": (Cause.BACKEND, "int8 is not held here")}

    @classmethod
    def unsupported_error_types(cls):
        return (OddError,)


class TestDeclaredRaises(DataTypeValidatorSuite):
    adapter_class = _TimeValueAdapter
    unsupported_cases = TS
"""


def test_validator_test_asserts_stored_as_or_the_error_of_a_declared_case(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(test_inner=STRICT_VALIDATOR_INNER)

    result = pytester.runpytest_inprocess(
        "-p",
        "no:cacheprovider",
        "-p",
        "no:randomly",
        "--tb=short",
        "-rA",
        "-k",
        "test_extended_column_resolves_to_expected_data_type and (timestamp_s_col or int8_col)",
    )

    lines = result.stdout.str().splitlines()
    failed = [line for line in lines if line.startswith("FAILED ")]
    passed = [line for line in lines if line.startswith("PASSED ")]
    assert any("TestStoredCorrect" in line and "timestamp_s_col" in line for line in passed), (passed, failed)
    assert all("TestStoredCorrect" not in line for line in failed), failed
    assert any("TestStoredWrong" in line for line in failed), failed
    assert any("TestDeclaredButKept" in line for line in failed), failed
    assert any("TestNonTemporalDeclaredButKept::" in line and "int8_col" in line for line in failed), failed
    assert any("TestNonTemporalRaises::" in line and "int8_col" in line for line in passed), (passed, failed)
    assert all("TestNonTemporalRaises::" not in line for line in failed), failed
    assert any("TestDeclaredRaises" in line and "timestamp_s_col" in line for line in passed), (passed, failed)
    assert all("TestDeclaredRaises" not in line for line in failed), failed


STRICT_MERGE_INNER = """
from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite, MergeEngineSuite
from mloda._testing.framework_adapter import PyArrowAdapter
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.divergence import Cause

JOIN = {
    "join_utc_berlin": (Cause.BACKEND, "zones are not held"),
    "join_multi_key": (Cause.BACKEND, "zones are not held"),
}
ASOF = {"asof_utc_berlin": (Cause.BACKEND, "zones are not held")}


class _TimeValueAdapter(PyArrowAdapter):
    def from_arrow(self, table):
        raise TimeValueError(f"Column '{table.column_names[0]}' has a zone this backend cannot hold")


class TestEquiDeclaredButKept(MergeEngineSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = JOIN


class TestEquiDeclaredRaises(MergeEngineSuite):
    adapter_class = _TimeValueAdapter
    unsupported_cases = JOIN


class TestAsofDeclaredButKept(AsofMergeEngineSuite):
    adapter_class = PyArrowAdapter
    unsupported_cases = ASOF


class TestAsofDeclaredRaises(AsofMergeEngineSuite):
    adapter_class = _TimeValueAdapter
    unsupported_cases = ASOF
"""


def test_merge_tests_assert_the_error_of_a_declared_temporal_case(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(test_inner=STRICT_MERGE_INNER)

    result = pytester.runpytest_inprocess(
        "-p",
        "no:cacheprovider",
        "-p",
        "no:randomly",
        "--tb=short",
        "-rA",
        "-k",
        "(test_equi_join_matches_by_instant and join_utc_berlin)"
        " or (test_equi_join_aligned_key_with_other_keys_or_nulls and join_multi_key)"
        " or (test_asof_across_zones_and_units and asof_utc_berlin and not tolerance)",
    )

    lines = result.stdout.str().splitlines()
    failed = [line for line in lines if line.startswith("FAILED ")]
    passed = [line for line in lines if line.startswith("PASSED ")]
    assert any("TestEquiDeclaredButKept" in line and "join_utc_berlin" in line for line in failed), failed
    assert any("TestEquiDeclaredButKept" in line and "join_multi_key" in line for line in failed), failed
    assert any("TestAsofDeclaredButKept" in line for line in failed), failed
    assert all("DeclaredRaises" not in line for line in failed), failed
    assert any("TestEquiDeclaredRaises" in line and "join_utc_berlin" in line for line in passed), passed
    assert any("TestEquiDeclaredRaises" in line and "join_multi_key" in line for line in passed), passed
    assert any("TestAsofDeclaredRaises" in line for line in passed), passed


SHARED_KEY_MERGE_INNER = """
import re
from types import SimpleNamespace

import pytest

from mloda._testing.compute_framework.merge_suite import MergeEngineSuite
from mloda._testing.framework_adapter import PandasAdapter, PyArrowAdapter


def _wrapped(change):
    @pytest.fixture
    def merge_engine(self, adapter, framework):
        engine = framework.merge_engine()(adapter.connection)
        return SimpleNamespace(merge=lambda left, right, link: change(engine.merge(left, right, link)))

    return merge_engine


def _right_values(table):
    rows = table.to_pylist()
    for row in rows:
        if row["x"] is not None and row["y"] is not None:
            row["a"], row["b"] = row["b"], row["a"]
    return type(table).from_pylist(rows, schema=table.schema)


class TestRightValues(MergeEngineSuite):
    adapter_class = PyArrowAdapter
    merge_engine = _wrapped(_right_values)


class TestRightValuesPinned(TestRightValues):
    pins_shared_keys = True


class TestDuplicatedShared(MergeEngineSuite):
    adapter_class = PandasAdapter
    merge_engine = _wrapped(lambda frame: frame.rename(columns=lambda name: re.sub("_[xy]$", "", name)))


class TestLeakedHelper(MergeEngineSuite):
    adapter_class = PyArrowAdapter
    merge_engine = _wrapped(lambda table: table.append_column("helper", table.column("x")))


class TestDroppedShared(MergeEngineSuite):
    adapter_class = PyArrowAdapter
    merge_engine = _wrapped(lambda table: table.drop_columns(["a", "b"]))
"""


def test_merge_conformance_checks_shared_key_names_and_pins_their_values(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(test_inner=SHARED_KEY_MERGE_INNER)

    result = pytester.runpytest_inprocess(
        "-p",
        "no:cacheprovider",
        "-p",
        "no:randomly",
        "--tb=short",
        "-rA",
        "-k",
        "test_merge_conformance and multi_swapped_key and OUTER",
    )

    lines = result.stdout.str().splitlines()
    outcomes = {line.split("::")[1]: line.split()[0] for line in lines if line.startswith(("PASSED ", "FAILED "))}
    assert outcomes == {
        "TestRightValues": "PASSED",
        "TestRightValuesPinned": "FAILED",
        "TestDuplicatedShared": "PASSED",
        "TestLeakedHelper": "FAILED",
        "TestDroppedShared": "FAILED",
    }, result.stdout.str()


TEMPORAL_LIMIT_INNER = """
from mloda._testing.compute_framework.dtype_suite import DataTypeValidatorSuite, DtypeExtractionSuite
from mloda._testing.compute_framework.frame_suite import AppendColumnsSuite
from mloda._testing.framework_adapter import PyArrowAdapter
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.provider import Cause, TemporalLimit

L = TemporalLimit


def _framework(*limits):
    class _Framework(ComputeFramework):
        @staticmethod
        def is_available():
            return True

        @classmethod
        def temporal_limits(cls):
            return {limit: "declared" for limit in limits}

    return _Framework


def _adapter(*limits):
    framework = _framework(*limits)

    class _Adapter(PyArrowAdapter):
        def compute_framework(self):
            return framework

    return _Adapter


class _NeverBuilt(PyArrowAdapter):
    def __init__(self):
        raise AssertionError("the check must not build an adapter when nothing is declared")


SECONDS = {"sem_ts_s": (Cause.BACKEND, "seconds are not held")}


class TestNothingDeclared(DtypeExtractionSuite):
    adapter_class = _NeverBuilt


class TestMissingRecord(DtypeExtractionSuite):
    adapter_class = _adapter()
    unsupported_cases = SECONDS


class TestMatchingRecord(DtypeExtractionSuite):
    adapter_class = _adapter(L.TIMESTAMP_UNITS)
    unsupported_cases = SECONDS


class TestUnrelatedRecord(DtypeExtractionSuite):
    adapter_class = _adapter(L.DURATIONS)
    unsupported_cases = SECONDS


class TestNonTemporalIgnored(DtypeExtractionSuite):
    adapter_class = _adapter()
    unsupported_cases = {"sem_text": (Cause.BACKEND, "text is not held here")}


class TestNonBackendIgnored(DtypeExtractionSuite):
    adapter_class = _adapter()
    unsupported_cases = {"sem_ts_s": (Cause.OTHER, "seconds are not held")}


class TestAnyOneOfSeveralSatisfies(DataTypeValidatorSuite):
    adapter_class = _adapter(L.NON_UTC_ZONES)
    unsupported_cases = {"timestamp_us_sub_hour_col": (Cause.BACKEND, "offsets are not held")}


class TestNoneOfSeveralFails(DataTypeValidatorSuite):
    adapter_class = _adapter(L.DURATIONS)
    unsupported_cases = {"timestamp_us_sub_hour_col": (Cause.BACKEND, "offsets are not held")}


class TestNanosFlagWithoutRecord(AppendColumnsSuite):
    adapter_class = _adapter()
    holds_nanoseconds = False


class TestNanosFlagWithRecord(AppendColumnsSuite):
    adapter_class = _adapter(L.NANOSECOND_TIMESTAMPS)
    holds_nanoseconds = False


class TestAwareNanosFlagWithoutRecord(AppendColumnsSuite):
    adapter_class = _adapter()
    holds_aware_nanoseconds = False


class TestSubHourFlagWithZonesRecord(AppendColumnsSuite):
    adapter_class = _adapter(L.NON_UTC_ZONES)
    holds_sub_hour_offsets = False


class TestSubHourFlagWithoutRecord(AppendColumnsSuite):
    adapter_class = _adapter()
    holds_sub_hour_offsets = False


class TestNestedFlagWithRecord(AppendColumnsSuite):
    adapter_class = _adapter(L.NESTED_AWARE_TIMESTAMPS)
    holds_nested_aware = False


class TestNestedFlagWithoutRecord(AppendColumnsSuite):
    adapter_class = _adapter(L.TIMESTAMP_UNITS)
    holds_nested_aware = False


class TestCaseAndFlagBothMissing(DtypeExtractionSuite, AppendColumnsSuite):
    adapter_class = _adapter()
    unsupported_cases = SECONDS
    holds_nanoseconds = False


class TestFlagsAllHeld(AppendColumnsSuite):
    adapter_class = _NeverBuilt
"""


_EXPECTED_LIMIT_MESSAGES = [
    ("TestMissingRecord", "sem_ts_s needs one of", ["TIMESTAMP_UNITS"]),
    ("TestNoneOfSeveralFails", "timestamp_us_sub_hour_col needs one of", ["SUB_HOUR_OFFSETS", "NON_UTC_ZONES"]),
    ("TestNanosFlagWithoutRecord", "holds_nanoseconds needs one of", ["NANOSECOND_TIMESTAMPS"]),
    ("TestSubHourFlagWithoutRecord", "holds_sub_hour_offsets needs one of", ["SUB_HOUR_OFFSETS", "NON_UTC_ZONES"]),
    ("TestNestedFlagWithoutRecord", "holds_nested_aware needs one of", ["NESTED_AWARE_TIMESTAMPS"]),
]


def _failure_sections(text: str) -> dict[str, str]:
    """The `--tb` failure sections of a pytest run, keyed by the host class name."""
    parts = re.split(r"^_+ (\w+)\.\w+ _+$", text, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2]))


@pytest.mark.timeout(60)
def test_declared_temporal_limits_check_needs_a_matching_gap_record_per_backend_temporal_case_and_false_flag(
    pytester: pytest.Pytester,
) -> None:
    pytester.makepyfile(test_inner=TEMPORAL_LIMIT_INNER)

    result = pytester.runpytest_subprocess(
        "-p",
        "no:cacheprovider",
        "-p",
        "no:randomly",
        "--tb=short",
        "-rA",
        "-k",
        "test_declared_temporal_limits_are_gap_records",
    )

    lines = result.stdout.str().splitlines()
    failed = {line.split("::")[1] for line in lines if line.startswith("FAILED ")}
    passed = {line.split("::")[1] for line in lines if line.startswith("PASSED ")}
    sections = _failure_sections(result.stdout.str())
    assert set(sections) == failed, (set(sections), failed)
    for host, case, limits in _EXPECTED_LIMIT_MESSAGES:
        assert case in sections[host], sections[host]
        assert all(f"TemporalLimit.{limit}" in sections[host] for limit in limits), sections[host]
        assert "return one from _Framework.temporal_limits()" in sections[host], sections[host]
    assert (
        "sem_ts_s needs one of TemporalLimit.TIMESTAMP_UNITS; "
        "holds_nanoseconds needs one of TemporalLimit.NANOSECOND_TIMESTAMPS; "
        "return one from _Framework.temporal_limits()"
    ) in sections["TestCaseAndFlagBothMissing"]
    assert failed == {
        "TestMissingRecord",
        "TestUnrelatedRecord",
        "TestNoneOfSeveralFails",
        "TestNanosFlagWithoutRecord",
        "TestAwareNanosFlagWithoutRecord",
        "TestSubHourFlagWithoutRecord",
        "TestNestedFlagWithoutRecord",
        "TestCaseAndFlagBothMissing",
    }, (failed, passed)
    assert passed == {
        "TestNothingDeclared",
        "TestMatchingRecord",
        "TestNonTemporalIgnored",
        "TestNonBackendIgnored",
        "TestAnyOneOfSeveralSatisfies",
        "TestNanosFlagWithRecord",
        "TestSubHourFlagWithZonesRecord",
        "TestNestedFlagWithRecord",
        "TestFlagsAllHeld",
    }, (failed, passed)


def _suite_classes() -> dict[str, Any]:
    from mloda._testing.compute_framework.dtype_suite import DataTypeValidatorSuite, DtypeExtractionSuite
    from mloda._testing.compute_framework.filter_suite import FilterEngineSuite
    from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite, MergeEngineSuite

    return {
        "dtype": DtypeExtractionSuite,
        "validator": DataTypeValidatorSuite,
        "filter": FilterEngineSuite,
        "merge": MergeEngineSuite,
        "asof": AsofMergeEngineSuite,
    }


def _temporal_case_keys() -> dict[str, frozenset[str]]:
    from mloda._testing.compute_framework import dtype_suite

    suites = _suite_classes()
    return {
        "dtype": frozenset(dtype_suite._TEMPORAL_SEMANTIC_CASES),
        "validator": frozenset(dtype_suite._TEMPORAL_CASES) | frozenset(dtype_suite._ZONED_CASES),
        "filter": suites["filter"].case_ids,
        "merge": suites["merge"].case_ids - {"join_multi_key", "join_multi_key_plain", "join_null_key"},
        "asof": suites["asof"].case_ids - {"asof_untyped_timestamp"},
    }


@pytest.mark.parametrize("suite", ["dtype", "validator", "filter", "merge", "asof"])
def test_each_suites_temporal_case_limits_keys_are_exactly_its_temporal_cases(suite: str) -> None:
    from mloda.provider import TemporalLimit

    limits = _suite_classes()[suite].temporal_case_limits

    assert set(limits) == _temporal_case_keys()[suite]
    assert all(isinstance(v, frozenset) and v and all(isinstance(x, TemporalLimit) for x in v) for v in limits.values())


def test_temporal_case_limits_default_to_empty_and_the_time_rule_suite_stays_unmapped() -> None:
    from mloda._testing.compute_framework.host import ComputeFrameworkSuite
    from mloda._testing.compute_framework.time_window_suite import TimeWindowRuleSuite

    assert dict(ComputeFrameworkSuite.temporal_case_limits) == {}
    assert dict(TimeWindowRuleSuite.temporal_case_limits) == {}
