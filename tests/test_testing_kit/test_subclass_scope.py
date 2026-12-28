"""check_subclass_scope: a well-scoped subclass passes, each broken pair fails only its own sub-check."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import pytest

from mloda._testing.framework_adapter import PandasAdapter, PythonDictAdapter
from mloda._testing.subclass_scope import (
    assert_sibling_scope,
    assert_subclass_scope,
    check_sibling_scope,
    check_subclass_scope,
)
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.default_options_key import DefaultOptionKeys
from mloda.core.abstract_plugins.components.divergence import Cause, Divergence, DivergenceKind
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.match_rejection import CoreDeclineCode, record_match_rejection
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.property_spec import PropertySpec, property_spec
from mloda.core.abstract_plugins.components.utils import escalate_match_abort
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.implementation import Implementation
from mloda.core.abstract_plugins.operation_feature_group import OperationFeatureGroup
from mloda.core.prepare.accessible_plugins import PreFilterPlugins
from mloda.user.python_dict import PythonDictFramework
from tests.mixins.name_path_group import make_name_path_group
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame

Pair = tuple[type[FeatureGroup], type[FeatureGroup]]
SELECTING = Options(group={"variant": "x"})
TWO_KEYS = Options(group={"variant": "x", "mode": "m"})
DATA = TypedTestData({"sc_src": (DataType.INT64, [1, 2, 3])})
CHANGED = Divergence(kind=DivergenceKind.VALUE, cause=Cause.BACKEND, reason="values changed")
CHANGED_TYPE = Divergence(kind=DivergenceKind.TYPE, cause=Cause.BACKEND, reason="type changed")
CHANGED_PART = Divergence(
    kind=DivergenceKind.VALUE, cause=Cause.BACKEND, outputs=frozenset({"p"}), reason="part changed"
)
ADDED_PART = Divergence(
    kind=DivergenceKind.VALUE, cause=Cause.BACKEND, outputs=frozenset({"extra"}), reason="part added"
)
GAP = Divergence(kind=DivergenceKind.GAP, cause=Cause.NOT_IMPLEMENTED)
CHANGED_VARIANT = Divergence(kind=DivergenceKind.VARIANT, cause=Cause.BACKEND, variant="v", reason="variant changed")
ALLOWING = Options(group={"variant": "x", str(DefaultOptionKeys.allow_variants): "v"})
Calc = Callable[[Any, Any, Any], Any]


def _calc(main: int | None, part: int | None = None, extra: int | None = None) -> Calc:
    """Writes sc_a = sc_src * main, sc_a~p = sc_src * part and sc_a~extra = sc_src * extra; None skips a column."""

    def calc(cls: Any, data: Any, features: Any) -> Any:
        if main is not None:
            data["sc_a"] = [v * main for v in data["sc_src"]]
        if part is not None:
            data["sc_a~p"] = [v * part for v in data["sc_src"]]
        if extra is not None:
            data["sc_a~extra"] = [v * extra for v in data["sc_src"]]
        return data

    return calc


def make_parent(
    *,
    base: type[FeatureGroup] = FeatureGroup,
    calculates: bool = True,
    parts: bool = False,
    divergences: tuple[Divergence, ...] = (),
    variants: frozenset[str] = frozenset(),
    names: frozenset[str] = frozenset({"sc_a"}),
    writes_on_match: bool = False,
    rule: set[type[ComputeFramework]] | None = None,
    run_time_parts: bool = False,
    property_mapping: dict[str, PropertySpec] | None = None,
) -> type[FeatureGroup]:
    class ScopeParent(base):  # type: ignore[valid-type, misc]
        DIVERGENCES = divergences
        if property_mapping is not None:
            PROPERTY_MAPPING = property_mapping
        if rule is not None:

            @classmethod
            def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
                return rule

        if variants:
            VARIANTS = variants
        if parts:
            OUTPUT_PARTS = ("p",)
        if run_time_parts:
            OUTPUT_PARTS = ("*",)
        if writes_on_match:

            @classmethod
            def match_feature_group_criteria(
                cls, feature_name: Any, options: Options, data_access_collection: Any = None
            ) -> bool:
                matched: bool = super().match_feature_group_criteria(feature_name, options, data_access_collection)
                if matched:
                    options.set("written_by_match", "yes")
                return matched

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return set(names)

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature("sc_src")}

        if calculates:
            calculate_feature = classmethod(_calc(2, 3 if parts or run_time_parts else None))

    return ScopeParent


def _gated_subclass(
    parent: type[FeatureGroup],
    required_key: str,
    calc: Calc | None = None,
    divergences: tuple[Divergence, ...] = (),
    presence_only: bool = False,
    value: str = "x",
) -> type[FeatureGroup]:
    class GatedChild(parent):  # type: ignore[valid-type, misc]
        if divergences:
            DIVERGENCES = divergences
        if calc is not None:
            calculate_feature = classmethod(calc)

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            if presence_only:
                if required_key not in options.group and required_key not in options.context:
                    return False
            elif value not in (options.group.get(required_key), options.context.get(required_key)):
                return False
            return super().match_feature_group_criteria(feature_name, options, data_access_collection)  # type: ignore[no-any-return]

    return GatedChild


def make_well_scoped() -> Pair:
    parent = make_parent()
    return parent, _gated_subclass(parent, "variant")


def make_changed(
    calc: Calc | None = None,
    divergences: tuple[Divergence, ...] = (),
    *,
    parts: bool = False,
    run_time_parts: bool = False,
) -> Pair:
    parent = make_parent(parts=parts, run_time_parts=run_time_parts)
    return parent, _gated_subclass(parent, "variant", calc or _calc(5), divergences)


def make_changed_with_inherited_record() -> Pair:
    parent = make_parent(divergences=(CHANGED,))
    return parent, _gated_subclass(parent, "variant", _calc(5))


def make_changed_with_variant_record(calc: Calc | None = None) -> Pair:
    parent = make_parent(variants=frozenset({"v"}))
    return parent, _gated_subclass(parent, "variant", calc or _calc(5), (CHANGED_VARIANT,))


def make_broken_run() -> Pair:
    def calc(cls: Any, data: Any, features: Any) -> Any:
        raise RuntimeError("boom")

    return make_changed(calc)


def make_ungated() -> Pair:
    parent = make_parent()

    class UngatedChild(parent):  # type: ignore[valid-type, misc]
        pass

    return parent, UngatedChild


def make_gate_rejects_own_option() -> Pair:
    parent = make_parent()
    return parent, _gated_subclass(parent, "other")


def make_presence_gated_pair(
    spec: PropertySpec | None = None, two_keys: bool = False, sub_spec: PropertySpec | None = None
) -> Pair:
    parent = make_parent(property_mapping=None if spec is None else {"variant": spec})
    if two_keys:
        return parent, _gated_subclass(_gated_subclass(parent, "variant"), "mode", presence_only=True)
    sub = _gated_subclass(parent, "variant", presence_only=True)
    if sub_spec is not None:

        class Redeclared(sub):  # type: ignore[valid-type, misc]
            PROPERTY_MAPPING = {"variant": sub_spec}

        return parent, Redeclared
    return parent, sub


def make_unrelated() -> Pair:
    return make_parent(), make_well_scoped()[1]


def make_nameless_pair() -> Pair:
    class NamelessParent(FeatureGroup):
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return str(feature_name) == "nl_a"

    class NamelessChild(NamelessParent):
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return str(feature_name) == "nl_a" and "variant" in options.group

    return NamelessParent, NamelessChild


def make_keyed_pair(
    spec: dict[str, PropertySpec] | None = None,
    child_mapping: dict[str, PropertySpec] | None = None,
    gate: Callable[[Options], bool] | None = None,
) -> Pair:
    mapping = spec or {"variant": PropertySpec("Variant.", allowed_values=("x", "y"), strict_validation=True)}

    class KeyedParent(FeatureGroup):
        PROPERTY_MAPPING = mapping

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"kp_a"}

    class KeyedChild(KeyedParent):
        if child_mapping is not None:
            PROPERTY_MAPPING = child_mapping
        if gate is not None:

            @classmethod
            def match_feature_group_criteria(
                cls, feature_name: Any, options: Options, data_access_collection: Any = None
            ) -> bool:
                if not gate(options):
                    return False
                return super().match_feature_group_criteria(feature_name, options, data_access_collection)

    return KeyedParent, KeyedChild


DEFERRED = PropertySpec("Variant.", allowed_values=("x", "y"), strict_validation=True, deferred_binding=True)
NARROWED = PropertySpec("Variant.", allowed_values=("x",), strict_validation=True, deferred_binding=True)
MODE = PropertySpec("Mode.", allowed_values=("m", "n"), strict_validation=True, default=None)
MODE_NARROWED = PropertySpec("Mode.", allowed_values=("m",), strict_validation=True, default=None)
OPT = PropertySpec("Optional.", allowed_values=("a", "b"), default=None)


def _claims_option_or_variant(options: Options) -> bool:
    return bool({"opt", "variant"} & {*options.group, *options.context})


def _not_variant_y(options: Options) -> bool:
    return bool(options.get("variant") != "y")


Family = tuple[type[FeatureGroup], dict[type[FeatureGroup], dict[Any, str]]]


def make_backend_family(
    key: str = "backend",
    values: tuple[Any, Any] = ("a", "b"),
    *,
    declared: bool = False,
    parent_backends: tuple[Any, ...] = (),
    parent_records: bool = False,
    ungated_second: bool = False,
    needs: str | None = None,
    aborts: Callable[[Any, Options], bool] | None = None,
    parent_ungated: bool = False,
    spec: PropertySpec | None = None,
    runtime_siblings: bool = False,
) -> Family:
    """Inert parent and two siblings; a sibling matches the bare name only with its own BACKENDS value."""

    class BackendParent(FeatureGroup):
        BACKENDS: dict[Any, str] = dict.fromkeys(parent_backends, "")
        if declared or spec is not None:
            PROPERTY_MAPPING = {key: spec or PropertySpec("Backend.", default=None)}

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"bf_a"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            if aborts is not None and aborts(feature_name, options):
                raise escalate_match_abort(ValueError("match aborted"))
            if str(feature_name) not in cls.feature_names_supported():
                return False
            if needs is not None and options.get(needs) is None:
                return False
            if parent_ungated and cls is BackendParent:
                return True
            section = options.context if declared or runtime_siblings else options.group
            if key in section and section[key] in cls.BACKENDS:
                return True
            if cls.BACKENDS or parent_records:
                record_match_rejection(cls.__name__, "backend not served", code=CoreDeclineCode.OPTION_VALUE_REJECTED)
            return False

    sibling_mapping = {key: property_spec("Backend.", default=None, runtime=True)}

    class BackendA(BackendParent):
        BACKENDS = {values[0]: "a"}
        if runtime_siblings:
            PROPERTY_MAPPING = sibling_mapping

    class BackendB(BackendParent):
        BACKENDS = {values[1]: "b"}
        if runtime_siblings:
            PROPERTY_MAPPING = sibling_mapping
        if ungated_second:

            @classmethod
            def match_feature_group_criteria(
                cls, feature_name: Any, options: Options, data_access_collection: Any = None
            ) -> bool:
                return str(feature_name) in cls.feature_names_supported()

    return BackendParent, {BackendA: BackendA.BACKENDS, BackendB: BackendB.BACKENDS}


def make_request_pair() -> Pair:
    class RequestParent(FeatureGroup):
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return str(feature_name) == "rq_a"

    class RequestChild(RequestParent):
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return str(feature_name) == "rq_a" and options.group.get("variant") == "x"

    return RequestParent, RequestChild


def make_optional_option_stealer() -> Pair:
    class OptParent(FeatureGroup):
        PROPERTY_MAPPING = {"opt": PropertySpec("Optional.", allowed_values=("a", "b"), default=None)}

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"op_a"}

    class OptStealer(OptParent):
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            if not {"opt", "variant"} & {*options.group, *options.context}:
                return False
            return super().match_feature_group_criteria(feature_name, options, data_access_collection)

    return OptParent, OptStealer


def make_parent_rejecting_selecting_option() -> Pair:
    class StrictParent(FeatureGroup):
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return str(feature_name) == "sp_a" and "variant" not in options.group

    class StrictChild(StrictParent):
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return str(feature_name) == "sp_a" and "variant" in options.group

    return StrictParent, StrictChild


def make_unloaded_framework_pair() -> tuple[type[FeatureGroup], type[FeatureGroup], type[ComputeFramework]]:
    class UnloadedFramework(ComputeFramework):
        pass

    parent = make_parent()

    class UnloadedChild(parent):  # type: ignore[valid-type, misc]
        @classmethod
        def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
            return {UnloadedFramework}

    return parent, UnloadedChild, UnloadedFramework


@pytest.mark.parametrize("data", [None, DATA])
def test_well_scoped_subclass_passes(data: TypedTestData | None) -> None:
    parent, sub = make_well_scoped()
    result = check_subclass_scope(sub, parent, SELECTING, input_data=data)
    assert result.check == "subclass_scope"
    assert result.subject == sub.__name__
    assert result.failures == ()


STRICT_SPEC = PropertySpec("Variant.", allowed_values=("x", "y"), strict_validation=True, default=None)


@pytest.mark.parametrize(
    ("make", "selecting", "phrase", "absent", "free"),
    [
        pytest.param(make_presence_gated_pair, SELECTING, "'variant'", "", (), id="free_form_group"),
        pytest.param(
            make_presence_gated_pair, Options(context={"variant": "x"}), "'variant'", "", (), id="free_form_context"
        ),
        pytest.param(
            functools.partial(make_presence_gated_pair, STRICT_SPEC),
            SELECTING,
            "'y'",
            "",
            (),
            id="strict_allowed_values",
        ),
        pytest.param(
            functools.partial(make_presence_gated_pair, STRICT_SPEC, sub_spec=PropertySpec("Variant.", default=None)),
            SELECTING,
            "'y'",
            "",
            (),
            id="allowed_values_from_parent_spec",
        ),
        pytest.param(
            functools.partial(make_presence_gated_pair, two_keys=True),
            TWO_KEYS,
            "'mode'",
            "'variant'",
            (),
            id="two_keys_only_mode_gated",
        ),
        pytest.param(
            functools.partial(make_presence_gated_pair, two_keys=True),
            TWO_KEYS,
            "'mode'",
            "",
            ("variant",),
            id="two_keys_free_variant_still_steals_on_mode",
        ),
    ],
)
def test_presence_gated_subclass_steals(
    make: Callable[[], Pair], selecting: Options, phrase: str, absent: str | None, free: tuple[str, ...]
) -> None:
    parent, sub = make()
    result = check_subclass_scope(sub, parent, selecting, free=free)
    assert not result.passed
    assert all(f.startswith("steals:") for f in result.failures), result.failures
    assert phrase in " ".join(result.failures), result.failures
    if absent:
        assert absent not in " ".join(result.failures), result.failures
    assert not any("deferred_binding" in n for n in result.notes), result.notes


@pytest.mark.parametrize(
    ("make", "prefix", "data", "phrase"),
    [
        (make_ungated, "steals:", None, ""),
        (make_gate_rejects_own_option, "misses:", None, ""),
        (make_ungated, "steals:", DATA, ""),
        (make_changed, "values:", DATA, "differs"),
        (functools.partial(make_changed, divergences=(GAP,)), "values:", DATA, "differs"),
        (make_changed_with_inherited_record, "values:", DATA, "differs"),
        (
            functools.partial(make_changed, _calc(5, 3), (CHANGED_PART,), parts=True),
            "values:",
            DATA,
            "differs",
        ),
        (functools.partial(make_changed, _calc(2), parts=True), "values:", DATA, "missing from GatedChild"),
        (functools.partial(make_changed, _calc(2, extra=7)), "values:", DATA, "missing from ScopeParent"),
        (
            functools.partial(make_changed, _calc(2, 3, extra=7), parts=True),
            "values:",
            DATA,
            "missing from ScopeParent",
        ),
        (
            functools.partial(make_changed, _calc(2, extra=7), (GAP,)),
            "values:",
            DATA,
            "missing from ScopeParent",
        ),
        (
            functools.partial(make_changed, _calc(2, extra=7), (CHANGED_PART,)),
            "values:",
            DATA,
            "missing from ScopeParent",
        ),
        (
            functools.partial(make_changed, _calc(2, 3, extra=7), run_time_parts=True),
            "values:",
            DATA,
            "missing from ScopeParent",
        ),
        (
            functools.partial(make_changed, _calc(2), run_time_parts=True),
            "values:",
            DATA,
            "missing from GatedChild",
        ),
        (
            functools.partial(make_changed, _calc(2), (CHANGED,), parts=True),
            "values:",
            DATA,
            "missing from GatedChild",
        ),
        (make_changed_with_variant_record, "values:", DATA, "differs"),
        (
            functools.partial(make_changed_with_variant_record, _calc(2, extra=7)),
            "values:",
            DATA,
            "missing from ScopeParent",
        ),
        (make_broken_run, "values:", DATA, "run raised"),
    ],
)
def test_broken_pair_fails_only_its_sub_check(
    make: Callable[[], Pair], prefix: str, data: TypedTestData | None, phrase: str
) -> None:
    parent, sub = make()
    result = check_subclass_scope(sub, parent, SELECTING, input_data=data)
    assert not result.passed
    assert all(f.startswith(prefix) for f in result.failures), result.failures
    assert phrase in " ".join(result.failures), result.failures


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(functools.partial(make_changed, divergences=(CHANGED,)), id="value"),
        pytest.param(functools.partial(make_changed, divergences=(CHANGED_TYPE,)), id="type"),
        pytest.param(functools.partial(make_changed, _calc(2, 9), (CHANGED_PART,), parts=True), id="part"),
        pytest.param(functools.partial(make_changed, _calc(2, extra=7), (CHANGED,)), id="added-unscoped"),
        pytest.param(functools.partial(make_changed, _calc(2, extra=7), (ADDED_PART,)), id="added-part"),
        pytest.param(
            functools.partial(make_changed, _calc(2, 3, extra=7), (CHANGED,), run_time_parts=True),
            id="added-run-time-part",
        ),
        pytest.param(
            functools.partial(make_changed, _calc(2, 3, extra=7), (ADDED_PART,), run_time_parts=True),
            id="added-run-time-part-scoped",
        ),
    ],
)
def test_declared_divergence_excuses_changed_column(make: Callable[[], Pair]) -> None:
    parent, sub = make()
    assert check_subclass_scope(sub, parent, SELECTING, input_data=DATA).failures == ()


@pytest.mark.parametrize(
    "calc",
    [pytest.param(_calc(5), id="changed"), pytest.param(_calc(2, extra=7), id="added")],
)
def test_allowed_variant_record_excuses_changed_column(calc: Calc) -> None:
    parent, sub = make_changed_with_variant_record(calc)
    assert check_subclass_scope(sub, parent, ALLOWING, input_data=DATA).failures == ()


def test_misses_failure_skips_values_with_note() -> None:
    parent, sub = make_gate_rejects_own_option()
    result = check_subclass_scope(sub, parent, SELECTING, input_data=DATA)
    assert all(f.startswith("misses:") for f in result.failures), result.failures
    assert result.failures
    assert any(n.startswith("values: not compared") for n in result.notes), result.notes


def test_duplicate_request_names_fail_once() -> None:
    parent, sub = make_changed()
    result = check_subclass_scope(sub, parent, SELECTING, requests=["sc_a", "sc_a"], input_data=DATA)
    values = [f for f in result.failures if f.startswith("values:") and "sc_a" in f]
    assert len(values) == 1, result.failures


def test_no_input_data_notes_values_not_compared() -> None:
    parent, sub = make_changed()
    result = check_subclass_scope(sub, parent, SELECTING)
    assert result.failures == ()
    assert any(n.startswith("values:") and "no input_data" in n for n in result.notes), result.notes


@pytest.mark.parametrize("require_run", [False, True])
def test_parent_without_calculate_feature_notes_and_skips_values(require_run: bool) -> None:
    parent = make_parent(calculates=False)
    sub = _gated_subclass(parent, "variant", _calc(5))
    result = check_subclass_scope(sub, parent, SELECTING, input_data=DATA, require_run=require_run)
    assert result.failures == ()
    assert any(n.startswith("values:") for n in result.notes), result.notes


@pytest.mark.parametrize(
    ("calc", "record", "passes"),
    [
        (_calc(5), True, True),
        (_calc(5), False, False),
        (_calc(2, extra=7), True, True),
        (_calc(2, extra=7), False, False),
    ],
)
def test_operation_group_values_use_serving_implementations(
    make_implementation: Callable[..., type[Implementation[Any]]], calc: Calc, record: bool, passes: bool
) -> None:
    parent = make_parent(base=OperationFeatureGroup, calculates=False)
    sub = _gated_subclass(parent, "variant")
    make_implementation(parent, PythonDictFramework, _calc(2))
    sub_impl = make_implementation(sub, PythonDictFramework, calc)
    if record:
        setattr(sub_impl, "divergences", (CHANGED,))
    result = check_subclass_scope(sub, parent, SELECTING, input_data=DATA)
    assert result.passed is passes, result.failures
    assert all(f.startswith("values:") for f in result.failures), result.failures


def test_part_request_reaches_the_route_gate_as_base_name_and_part(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    parent = make_parent(base=OperationFeatureGroup, calculates=False, parts=True)
    sub = _gated_subclass(parent, "variant")

    def accepts(cls: Any, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        return feature_name == "sc_a" and part == "p"

    for group in (parent, sub):
        impl = make_implementation(group, PythonDictFramework, _calc(2, 3))
        setattr(impl, "accepts", classmethod(accepts))
    result = check_subclass_scope(sub, parent, SELECTING, requests=["sc_a~p"], input_data=DATA)
    assert result.failures == (), result.failures
    assert not any(n.startswith("values:") for n in result.notes), result.notes


def test_route_gate_sees_options_written_by_the_match(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    parent = make_parent(base=OperationFeatureGroup, calculates=False, writes_on_match=True)
    sub = _gated_subclass(parent, "variant")

    def accepts(cls: Any, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        return bool(options.get("written_by_match") == "yes")

    for group, factor in ((parent, 2), (sub, 5)):
        impl = make_implementation(group, PythonDictFramework, _calc(factor))
        setattr(impl, "accepts", classmethod(accepts))
    result = check_subclass_scope(sub, parent, SELECTING, input_data=DATA)
    assert any(f.startswith("values:") and "differs" in f for f in result.failures), result.failures
    assert not any(n.startswith("values:") and "not routed" in n for n in result.notes), result.notes


@pytest.mark.parametrize("require_run", [False, True])
def test_operation_group_without_serving_implementation_skips_values_comparison(
    make_implementation: Callable[..., type[Implementation[Any]]], require_run: bool
) -> None:
    parent = make_parent(base=OperationFeatureGroup, calculates=False)
    sub = _gated_subclass(parent, "variant")
    make_implementation(parent, PandasDataFrame, lambda _, data, features: data)
    result = check_subclass_scope(sub, parent, SELECTING, input_data=DATA, require_run=require_run)
    message = f"values: no implementation of {parent.__name__} serves PythonDictFramework"
    if require_run:
        assert message in result.failures, result.failures
        assert message not in result.notes, result.notes
    else:
        assert result.failures == (), result.failures
        assert message in result.notes, result.notes


@pytest.mark.parametrize("require_run", [False, True])
def test_rule_excluded_adapter_framework_skips_values_comparison(require_run: bool) -> None:
    pytest.importorskip("pandas")
    parent = make_parent(rule={PandasDataFrame})
    sub = _gated_subclass(parent, "variant", _calc(5))
    result = check_subclass_scope(sub, parent, SELECTING, input_data=DATA, require_run=require_run)
    values = [f for f in (*result.failures, *result.notes) if f.startswith("values:")]
    assert values, result
    assert all("excluded by compute_framework_rule" in v for v in values), values
    if require_run:
        assert not any(n.startswith("values:") for n in result.notes), result.notes
        assert result.failures, result
    else:
        assert result.failures == (), result.failures


class _UnavailableAdapter(PythonDictAdapter):
    def is_available(self) -> bool:
        return False


@pytest.mark.parametrize("require_run", [False, True])
def test_unavailable_adapter_stays_a_note(require_run: bool) -> None:
    parent, sub = make_changed()
    result = check_subclass_scope(
        sub, parent, SELECTING, input_data=DATA, adapter=_UnavailableAdapter(), require_run=require_run
    )
    assert result.failures == (), result.failures
    assert any(n.startswith("values:") for n in result.notes), result.notes


def test_not_a_subclass_is_a_setup_failure() -> None:
    parent, sub = make_unrelated()
    result = check_subclass_scope(sub, parent, SELECTING)
    assert not result.passed
    assert all(f.startswith("setup:") for f in result.failures), result.failures


@pytest.mark.parametrize("data", [None, DATA])
@pytest.mark.parametrize(
    "selecting",
    [TWO_KEYS, Options(group={"variant": "x"}, context={"mode": "m"})],
    ids=["group", "context"],
)
def test_free_key_is_exempt_from_the_value_probe_and_named_in_a_note(
    data: TypedTestData | None, selecting: Options
) -> None:
    parent, sub = make_presence_gated_pair(two_keys=True)
    result = check_subclass_scope(sub, parent, selecting, free={"mode"}, input_data=data)
    assert result.failures == (), result.failures
    assert any(n.startswith("scope:") and "mode" in n for n in result.notes), result.notes


def test_bare_str_free_is_one_key() -> None:
    parent, sub = make_presence_gated_pair(two_keys=True)
    result = check_subclass_scope(sub, parent, TWO_KEYS, free="mode")
    assert result.failures == (), result.failures


def test_free_key_still_steals_when_no_other_key_is_probed() -> None:
    spec = PropertySpec("Variant.", allowed_values=("x",), strict_validation=True, default=None)
    parent = make_parent(property_mapping={"variant": spec})
    sub = _gated_subclass(parent, "mode", presence_only=True)
    result = check_subclass_scope(sub, parent, TWO_KEYS, free={"mode"})
    assert not result.passed
    assert all(f.startswith("steals:") for f in result.failures), result.failures
    assert "free" in " ".join(result.failures), result.failures


@pytest.mark.parametrize("free", [{"nope"}, {"variant", "mode"}], ids=["not_selecting", "nothing_left_to_probe"])
def test_invalid_free_is_a_setup_failure(free: set[str]) -> None:
    parent, sub = make_presence_gated_pair(two_keys=True)
    result = check_subclass_scope(sub, parent, TWO_KEYS, free=free)
    assert not result.passed
    assert all(f.startswith("setup:") and "free" in f for f in result.failures), result.failures
    assert not any(n.startswith("scope:") for n in result.notes), result.notes


def test_selecting_key_already_in_base_options_is_a_setup_failure() -> None:
    parent, sub = make_keyed_pair()
    result = check_subclass_scope(sub, parent, SELECTING)
    assert not result.passed
    assert all(f.startswith("setup:") for f in result.failures), result.failures


_RUNTIME_VARIANT = property_spec("Variant.", default="base", runtime=True)
_GROUP_ONLY_VARIANT = property_spec("Variant.", default="base", context=False, group_only=True)


@pytest.mark.parametrize(
    ("spec", "selecting", "refused"),
    [
        pytest.param(_RUNTIME_VARIANT, SELECTING, True, id="runtime_in_group"),
        pytest.param(_RUNTIME_VARIANT, Options(context={"variant": "x"}), False, id="runtime_in_context"),
        pytest.param(_GROUP_ONLY_VARIANT, Options(context={"variant": "x"}), True, id="group_only_in_context"),
        pytest.param(_GROUP_ONLY_VARIANT, SELECTING, False, id="group_only_in_group"),
    ],
)
def test_selecting_key_in_the_refused_section_is_a_setup_failure(
    spec: PropertySpec, selecting: Options, refused: bool
) -> None:
    parent = make_parent()

    class DeclaringChild(_gated_subclass(parent, "variant")):  # type: ignore[misc]
        PROPERTY_MAPPING = {"variant": spec}

    result = check_subclass_scope(DeclaringChild, parent, selecting)
    if not refused:
        assert result.failures == (), result.failures
        return
    assert not result.passed
    assert all(f.startswith("setup:") and "'variant'" in f for f in result.failures), result.failures


def test_selecting_key_with_a_parent_default_is_checked_normally() -> None:
    parent = make_parent(property_mapping={"variant": property_spec("Variant.", default="base")})
    result = check_subclass_scope(_gated_subclass(parent, "variant"), parent, SELECTING)
    assert result.failures == (), result.failures


def test_optional_probes_place_a_runtime_key_in_context_only() -> None:
    seen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    mapping = {"rt_factor": property_spec("Factor.", default=2, runtime=True)}

    class RecordingParent(make_parent(property_mapping=mapping)):  # type: ignore[misc]
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            seen.append((dict(options.group), dict(options.context)))
            return super().match_feature_group_criteria(feature_name, options, data_access_collection)  # type: ignore[no-any-return]

    result = check_subclass_scope(_gated_subclass(RecordingParent, "variant"), RecordingParent, SELECTING)
    assert result.failures == (), result.failures
    assert not any("rt_factor" in group for group, _ in seen), seen
    assert {context.get("rt_factor") for _, context in seen} == {None, 2}, seen
    assert ({}, {}) in seen, seen


def test_parent_without_names_needs_explicit_requests() -> None:
    parent, sub = make_nameless_pair()
    result = check_subclass_scope(sub, parent, SELECTING)
    assert not result.passed
    assert all(f.startswith("names:") for f in result.failures), result.failures


def test_explicit_requests_pass_for_nameless_parent() -> None:
    parent, sub = make_request_pair()
    assert check_subclass_scope(sub, parent, SELECTING, requests=["rq_a"]).failures == ()


def test_partial_steal_by_optional_parent_option_fails_only_steals() -> None:
    parent, sub = make_optional_option_stealer()
    result = check_subclass_scope(sub, parent, SELECTING)
    assert not result.passed
    assert all(f.startswith("steals:") for f in result.failures), result.failures


def test_subclass_serving_request_alone_when_parent_rejects_selecting_option_passes() -> None:
    parent, sub = make_parent_rejecting_selecting_option()
    assert check_subclass_scope(sub, parent, SELECTING, requests=["sp_a"]).failures == ()


def test_unloaded_compute_framework_is_a_setup_failure_naming_the_class(monkeypatch: pytest.MonkeyPatch) -> None:
    parent, sub, dummy = make_unloaded_framework_pair()
    loaded = PreFilterPlugins.get_cfw_subclasses()
    monkeypatch.setattr(
        PreFilterPlugins, "get_cfw_subclasses", staticmethod(lambda: {c for c in loaded if c is not dummy})
    )
    result = check_subclass_scope(sub, parent, SELECTING)
    assert not result.passed
    assert any(f.startswith("setup:") and sub.__name__ in f for f in result.failures), result.failures


def test_parent_rejecting_its_own_request_is_a_setup_failure() -> None:
    parent, sub = make_request_pair()
    result = check_subclass_scope(sub, parent, SELECTING, requests=["not_rq_a"])
    assert not result.passed
    assert any(f.startswith("setup:") for f in result.failures), result.failures


def test_selecting_option_in_context_passes_for_gated_subclass() -> None:
    parent, sub = make_well_scoped()
    assert check_subclass_scope(sub, parent, Options(context={"variant": "x"})).failures == ()


def test_explicitly_empty_requests_is_a_names_failure_without_pass_requests_hint() -> None:
    parent, sub = make_well_scoped()
    result = check_subclass_scope(sub, parent, SELECTING, requests=[])
    assert not result.passed
    assert all(f.startswith("names:") for f in result.failures), result.failures
    assert all("pass requests=" not in f for f in result.failures), result.failures


def test_assert_passes_silently_for_well_scoped_subclass() -> None:
    parent, sub = make_well_scoped()
    assert_subclass_scope(sub, parent, SELECTING)


def test_assert_forwards_free() -> None:
    parent, sub = make_presence_gated_pair(two_keys=True)
    assert_subclass_scope(sub, parent, TWO_KEYS, free={"mode"})


def test_assert_raises_pytest_failure_for_ungated_subclass() -> None:
    parent, sub = make_ungated()
    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_subclass_scope(sub, parent, SELECTING)
    assert "steals:" in str(excinfo.value)


def test_assert_forwards_input_data_and_raises_on_undeclared_value_change() -> None:
    parent, sub = make_changed()
    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_subclass_scope(sub, parent, SELECTING, input_data=DATA)
    assert "values:" in str(excinfo.value)


Impls = tuple[type[FeatureGroup], type[FeatureGroup], type[Implementation[Any]], type[Implementation[Any]]]


def _calc_two(a: int, b: int) -> Calc:
    def calc(cls: Any, data: Any, features: Any) -> Any:
        data["sc_a"] = [v * a for v in data["sc_src"]]
        data["sc_b"] = [v * b for v in data["sc_src"]]
        return data

    return calc


def _two_framework_pair(
    make_implementation: Callable[..., type[Implementation[Any]]],
    parent_calc: Calc,
    sub_calc: Calc,
    *,
    names: frozenset[str] = frozenset({"sc_a"}),
    variants: frozenset[str] = frozenset(),
) -> Impls:
    """Parent and subclass resolve on Pandas; the PythonDict implementations are the ones under test."""
    pytest.importorskip("pandas")
    parent = make_parent(base=OperationFeatureGroup, calculates=False, names=names, variants=variants)
    sub = _gated_subclass(parent, "variant")
    make_implementation(parent, PandasDataFrame, parent_calc)
    make_implementation(sub, PandasDataFrame, sub_calc)
    parent_impl = make_implementation(parent, PythonDictFramework, parent_calc)
    sub_impl = make_implementation(sub, PythonDictFramework, sub_calc)
    return parent, sub, parent_impl, sub_impl


def _declining(impl: type[Implementation[Any]], *, only: str | None = None) -> None:
    def accepts(cls: Any, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        return only is not None and feature_name != only

    setattr(impl, "accepts", classmethod(accepts))


@pytest.mark.parametrize("require_run", [False, True])
@pytest.mark.parametrize("who", ["parent", "subclass", "variant"])
def test_unroutable_pair_skips_values_comparison_and_compares_nothing(
    make_implementation: Callable[..., type[Implementation[Any]]], who: str, require_run: bool
) -> None:
    parent, sub, parent_impl, sub_impl = _two_framework_pair(
        make_implementation, _calc(2), _calc(5), variants=frozenset({"v"}) if who == "variant" else frozenset()
    )
    if who == "parent":
        _declining(parent_impl)
    elif who == "subclass":
        _declining(sub_impl)
    else:
        setattr(sub_impl, "divergences", (CHANGED_VARIANT,))
    result = check_subclass_scope(sub, parent, SELECTING, input_data=DATA, require_run=require_run)
    if require_run:
        assert any(f.startswith("values:") and "sc_a" in f for f in result.failures), result.failures
        assert not any(n.startswith("values:") for n in result.notes), result.notes
    else:
        assert result.failures == (), result.failures
        assert any(n.startswith("values:") and "sc_a" in n for n in result.notes), result.notes


@pytest.mark.parametrize("require_run", [False, True])
def test_declined_name_does_not_stop_the_other_name_from_being_compared(
    make_implementation: Callable[..., type[Implementation[Any]]], require_run: bool
) -> None:
    parent, sub, _, sub_impl = _two_framework_pair(
        make_implementation, _calc_two(2, 2), _calc_two(2, 5), names=frozenset({"sc_a", "sc_b"})
    )
    _declining(sub_impl, only="sc_a")
    result = check_subclass_scope(sub, parent, SELECTING, input_data=DATA, require_run=require_run)
    assert any(f.startswith("values:") and "'sc_b' differs" in f for f in result.failures), result.failures
    if require_run:
        assert any(f.startswith("values:") and "sc_a" in f and "differs" not in f for f in result.failures), (
            result.failures
        )
        assert not any(n.startswith("values:") for n in result.notes), result.notes
    else:
        assert any(n.startswith("values:") and "sc_a" in n for n in result.notes), result.notes
        assert not any("'sc_a'" in f for f in result.failures), result.failures


INPUT_ONLY = TypedTestData({"sc_src": (DataType.INT64, [1, 2, 3]), "sc_a~p": (DataType.INT64, [4, 5, 6])})


@pytest.mark.parametrize(("data", "phrase"), [(DATA, "did not produce"), (INPUT_ONLY, "wrote no column")])
def test_parent_writing_no_requested_column_is_a_setup_failure(
    make_implementation: Callable[..., type[Implementation[Any]]], data: TypedTestData, phrase: str
) -> None:
    parent, sub, _, _ = _two_framework_pair(make_implementation, _calc(None), _calc(5))
    result = check_subclass_scope(sub, parent, SELECTING, input_data=data)
    assert any(f.startswith("setup:") and phrase in f and "sc_a" in f for f in result.failures), result.failures
    assert not any("is missing from" in f for f in result.failures), result.failures


@pytest.mark.parametrize(
    ("make", "data"),
    [
        (functools.partial(make_changed, _calc_two(2, 5)), DATA),
        (functools.partial(make_changed, _calc(2, 9)), INPUT_ONLY),
    ],
)
def test_unrequested_and_input_columns_are_not_compared(make: Callable[[], Pair], data: TypedTestData) -> None:
    parent, sub = make()
    assert check_subclass_scope(sub, parent, SELECTING, input_data=data).failures == ()


@pytest.mark.parametrize(
    ("divergences", "passes"),
    [pytest.param((CHANGED_PART,), True, id="declared"), pytest.param((), False, id="undeclared")],
)
def test_part_request_change_is_excused_by_a_part_record(divergences: tuple[Divergence, ...], passes: bool) -> None:
    parent, sub = make_changed(_calc(2, 9), divergences, parts=True)
    result = check_subclass_scope(sub, parent, SELECTING, requests=["sc_a~p"], input_data=DATA)
    assert result.passed is passes, result.failures
    assert all(f.startswith("values:") and "differs" in f for f in result.failures), result.failures


def test_base_requested_next_to_its_part_counts_as_written_by_the_part_column() -> None:
    def calc(cls: Any, data: Any, features: Any) -> Any:
        for feature in features.features:
            column = "sc_a~p" if feature.requested_parts else "sc_a"
            data[column] = [v * 2 for v in data["sc_src"]]
        return data

    class PartOnlyParent(make_parent(parts=True)):  # type: ignore[misc]
        calculate_feature = classmethod(calc)

    sub = _gated_subclass(PartOnlyParent, "variant")
    result = check_subclass_scope(sub, PartOnlyParent, SELECTING, requests=["sc_a", "sc_a~p"], input_data=DATA)
    assert result.failures == (), result.failures


EMPTY = TypedTestData({"sc_src": (DataType.INT64, [])})


@pytest.mark.parametrize("require_run", [False, True])
def test_empty_fixture_compares_nothing(
    make_implementation: Callable[..., type[Implementation[Any]]], require_run: bool
) -> None:
    parent, sub, _, _ = _two_framework_pair(make_implementation, _calc(2), _calc(5, extra=7))
    result = check_subclass_scope(sub, parent, SELECTING, input_data=EMPTY, require_run=require_run)
    if require_run:
        assert any(f.startswith("values:") and "no rows" in f for f in result.failures), result.failures
        assert not any(n.startswith("values:") and "no rows" in n for n in result.notes), result.notes
    else:
        assert result.failures == (), result.failures
        assert any(n.startswith("values:") and "no rows" in n for n in result.notes), result.notes


@pytest.mark.parametrize("case", ["declined", "rule_excluded", "empty"])
def test_assert_fails_on_skipped_comparison_unless_not_required(
    make_implementation: Callable[..., type[Implementation[Any]]], case: str
) -> None:
    if case == "declined":
        parent, sub, parent_impl, _ = _two_framework_pair(make_implementation, _calc(2), _calc(5))
        _declining(parent_impl)
    elif case == "empty":
        parent, sub, _, _ = _two_framework_pair(make_implementation, _calc(2), _calc(5))
    else:
        pytest.importorskip("pandas")
        parent = make_parent(rule={PandasDataFrame})
        sub = _gated_subclass(parent, "variant", _calc(5))
    data = EMPTY if case == "empty" else DATA
    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_subclass_scope(sub, parent, SELECTING, input_data=data)
    assert "values:" in str(excinfo.value)
    assert_subclass_scope(sub, parent, SELECTING, input_data=data, require_run=False)


def test_allowed_variant_still_compares_through_the_implementation(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    parent, sub, _, sub_impl = _two_framework_pair(make_implementation, _calc(2), _calc(5), variants=frozenset({"v"}))
    setattr(sub_impl, "divergences", (CHANGED_VARIANT,))
    result = check_subclass_scope(sub, parent, ALLOWING, input_data=DATA)
    assert result.failures == (), result.failures
    assert not any(n.startswith("values:") for n in result.notes), result.notes


def _name_path_pair(
    default: str | None = None,
    key: str = "variant",
    value: str = "x",
    parts: tuple[str, ...] | None = None,
    presence_only: bool = False,
) -> Pair:
    parent = make_name_path_group(default=default)
    if parts is not None:

        class PartedParent(parent):  # type: ignore[valid-type, misc]
            OUTPUT_PARTS = parts

        parent = PartedParent
    return parent, _gated_subclass(parent, key, value=value, presence_only=presence_only)


@pytest.mark.parametrize(
    ("default", "key", "value", "selecting"),
    [
        pytest.param(None, "variant", "x", SELECTING, id="no_default"),
        pytest.param("fast", "variant", "x", SELECTING, id="default"),
        pytest.param(None, "mode", "slow", Options(context={"mode": "slow"}), id="selecting_key_is_name_bound"),
    ],
)
def test_name_path_parent_is_probed_with_the_requested_names_bound(
    default: str | None, key: str, value: str, selecting: Options
) -> None:
    parent, sub = _name_path_pair(default, key, value)
    result = check_subclass_scope(sub, parent, selecting, requests=["x__tt_slow"])
    assert result.passed, result.failures


@pytest.mark.parametrize("presence_only", [False, True], ids=["well_scoped", "presence_gated"])
def test_name_path_parent_is_probed_with_a_part_request(presence_only: bool) -> None:
    parent, sub = _name_path_pair(parts=("p",), presence_only=presence_only)
    result = check_subclass_scope(sub, parent, SELECTING, requests=["x__tt_slow~p"])
    if not presence_only:
        assert result.passed, result.failures
        return
    assert not result.passed
    assert all(f.startswith("steals:") for f in result.failures), result.failures


def _aborts_always(feature_name: Any, options: Options) -> bool:
    return True


def _aborts_when_selecting_absent(feature_name: Any, options: Options) -> bool:
    return "variant" not in options.group


@pytest.mark.parametrize(
    ("aborts", "prefix"),
    [
        pytest.param(lambda n, o: "variant" in o.group, "", id="selecting_present"),
        pytest.param(_aborts_always, "", id="always"),
        pytest.param(_aborts_when_selecting_absent, "setup:", id="selecting_absent"),
    ],
)
def test_escalating_parent_match_is_a_failure_not_a_raise(aborts: Callable[[Any, Options], bool], prefix: str) -> None:
    class EscalatingParent(make_parent()):  # type: ignore[misc]
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            if aborts(feature_name, options):
                raise escalate_match_abort(ValueError("match aborted"))
            return str(feature_name) == "sc_a"

    sub = _gated_subclass(EscalatingParent, "variant")
    result = check_subclass_scope(sub, EscalatingParent, SELECTING)
    assert not result.passed
    assert any(f.startswith(prefix) and "match aborted" in f for f in result.failures), result.failures


def test_name_path_scaling_parent_values_path_passes_for_a_non_first_scaler() -> None:
    pytest.importorskip("sklearn")
    from mloda_plugins.feature_group.experimental.sklearn.scaling.pandas import PandasScaling  # noqa: F401
    from mloda_plugins.feature_group.experimental.sklearn.scaling.base import ScalingFeatureGroup

    sub = _gated_subclass(ScalingFeatureGroup, "variant")
    data = TypedTestData({"x": (DataType.DOUBLE, [1.0, 2.0, 3.0])})
    result = check_subclass_scope(
        sub, ScalingFeatureGroup, SELECTING, requests=["x__minmax_scaled"], input_data=data, adapter=PandasAdapter()
    )
    assert result.passed, result.failures


@pytest.mark.parametrize(
    ("make", "selecting", "phrase", "noted"),
    [
        pytest.param(
            functools.partial(make_keyed_pair, {"variant": DEFERRED}, {"variant": NARROWED}),
            SELECTING,
            None,
            True,
            id="deferred_narrowed",
        ),
        pytest.param(
            functools.partial(make_keyed_pair, {"variant": DEFERRED}, gate=_not_variant_y),
            SELECTING,
            None,
            True,
            id="inherited_deferred_spec",
        ),
        pytest.param(
            functools.partial(make_keyed_pair, {"variant": DEFERRED}),
            SELECTING,
            "'y'",
            True,
            id="ungated_still_steals_other_value",
        ),
        pytest.param(
            functools.partial(
                make_keyed_pair,
                {"variant": DEFERRED, "mode": MODE},
                {"variant": NARROWED, "mode": MODE_NARROWED},
            ),
            TWO_KEYS,
            "without ['mode', 'variant']",
            False,
            id="mixed_non_deferred_key",
        ),
        pytest.param(
            functools.partial(
                make_keyed_pair,
                {"variant": DEFERRED, "opt": OPT},
                {"variant": NARROWED, "opt": OPT},
                _claims_option_or_variant,
            ),
            SELECTING,
            "with option 'opt'",
            False,
            id="optional_option_steal_without_bare_steal",
        ),
        pytest.param(
            functools.partial(
                make_keyed_pair,
                {"variant": DEFERRED, "opt": OPT},
                {"variant": NARROWED, "opt": OPT},
            ),
            SELECTING,
            None,
            True,
            id="deferred_skips_optional_probes",
        ),
        pytest.param(
            functools.partial(
                make_keyed_pair,
                {"variant": DEFERRED},
                {
                    "variant": PropertySpec(
                        "Variant.", allowed_values=("x",), strict_validation=True, default="x", deferred_binding=True
                    )
                },
            ),
            SELECTING,
            "without ['variant']",
            False,
            id="deferred_with_default_still_steals",
        ),
    ],
)
def test_deferred_selecting_keys_note_the_bare_steal(
    make: Callable[[], Pair], selecting: Options, phrase: str | None, noted: bool
) -> None:
    parent, sub = make()
    result = check_subclass_scope(sub, parent, selecting)
    if phrase is None:
        assert result.failures == (), result.failures
    else:
        assert not result.passed
        assert all(f.startswith("steals:") for f in result.failures), result.failures
        assert phrase in " ".join(result.failures), result.failures
    deferred = [n for n in result.notes if "deferred_binding" in n]
    if noted:
        assert len(deferred) == 1, result.notes
        assert deferred[0].startswith("scope:"), deferred
        assert "'kp_a'" in deferred[0] and "variant" in deferred[0] and sub.__name__ in deferred[0], deferred
    else:
        assert deferred == [], result.notes


@pytest.mark.parametrize(
    ("kwargs", "as_str"),
    [
        pytest.param({}, False, id="group_key"),
        pytest.param({"declared": True}, False, id="context_key"),
        pytest.param({}, True, id="bare_str_value"),
        pytest.param({"values": (1, 2)}, False, id="non_str_values"),
        pytest.param({"spec": PropertySpec("Backend.", context=False)}, False, id="required_group_key"),
        pytest.param({"runtime_siblings": True}, False, id="runtime_key_on_siblings_only"),
    ],
)
def test_well_scoped_inert_family_passes(kwargs: dict[str, Any], as_str: bool) -> None:
    parent, siblings = make_backend_family(**kwargs)
    claims: dict[type[FeatureGroup], Any] = {s: next(iter(v)) if as_str else v for s, v in siblings.items()}
    result = check_sibling_scope(parent, claims, "backend")
    assert result.check == "sibling_scope"
    assert result.subject == parent.__name__
    assert result.failures == (), result.failures


def test_base_options_supply_another_required_key() -> None:
    parent, siblings = make_backend_family(needs="tenant")
    with_it = check_sibling_scope(parent, siblings, "backend", base_options=Options(group={"tenant": "t"}))
    assert with_it.failures == (), with_it.failures
    without = check_sibling_scope(parent, siblings, "backend")
    assert not without.passed
    assert all(f.startswith("misses:") for f in without.failures), without.failures


def _overlapping() -> tuple[Family, Any]:
    family = make_backend_family()
    first, second = family[1]
    return family, {first: ["a"], second: ["a", "b"]}


def _missing_own_value() -> tuple[Family, Any]:
    family = make_backend_family()
    first, second = family[1]
    return family, {first: ["a", "c"], second: ["b"]}


@pytest.mark.parametrize(
    ("make", "prefix", "phrases"),
    [
        pytest.param(_overlapping, "overlap:", ("'a'",), id="overlap"),
        pytest.param(_missing_own_value, "misses:", ("'backend'='c'",), id="sibling_misses_own_value"),
        pytest.param(
            lambda: (make_backend_family(ungated_second=True), None),
            "steals:",
            ("without 'backend'", "'backend'='conformance_unknown_value'", "'backend'='a'"),
            id="ungated_sibling",
        ),
        pytest.param(
            lambda: (make_backend_family(parent_backends=("a",)), None),
            "inert:",
            ("matches",),
            id="parent_matches",
        ),
        pytest.param(
            lambda: (make_backend_family(parent_records=True), None),
            "inert:",
            ("records a rejection",),
            id="parent_records_rejection",
        ),
        pytest.param(
            lambda: (make_backend_family(parent_ungated=True), None),
            "inert:",
            ("matches",),
            id="parent_matches_unclaimed",
        ),
    ],
)
def test_broken_family_fails_only_its_prefix(
    make: Callable[[], tuple[Family, Any]], prefix: str, phrases: tuple[str, ...]
) -> None:
    (parent, siblings), claims = make()
    result = check_sibling_scope(parent, claims or siblings, "backend")
    assert not result.passed
    assert all(f.startswith(prefix) for f in result.failures), result.failures
    for phrase in phrases:
        assert phrase in " ".join(result.failures), result.failures


@pytest.mark.parametrize(
    "case",
    [
        "non_subclass",
        "no_siblings",
        "no_values",
        "no_names",
        "key_in_base",
        "aborts",
        "is_parent",
        "runtime_key_in_group",
        "group_only_key_in_context",
    ],
)
def test_sibling_setup_failures(case: str) -> None:
    aborts = _aborts_always if case == "aborts" else None
    parent, siblings = make_backend_family(aborts=aborts)
    first, second = siblings
    claims: dict[type[FeatureGroup], Any] = dict(siblings)
    requests: list[str] | None = None
    base: Options | None = None
    if case == "non_subclass":
        claims = {make_parent(): ["a"]}
    elif case == "is_parent":
        claims = {parent: ["a"]}
    elif case == "no_siblings":
        claims = {}
    elif case == "no_values":
        claims = {first: [], second: ["b"]}
    elif case == "no_names":
        requests = []
    elif case == "key_in_base":
        base = Options(group={"backend": "a"})
    elif case == "runtime_key_in_group":
        mapping = {"rt_factor": property_spec("Factor.", default=2, runtime=True)}

        class RuntimeA(first):  # type: ignore[valid-type, misc]
            PROPERTY_MAPPING = mapping

        class RuntimeB(second):  # type: ignore[valid-type, misc]
            PROPERTY_MAPPING = mapping

        claims = {RuntimeA: ["a"], RuntimeB: ["b"]}
        base = Options(group={"rt_factor": 3})
    elif case == "group_only_key_in_context":
        only = {"go_factor": property_spec("Factor.", default=2, context=False, group_only=True)}

        class GroupOnlyA(first):  # type: ignore[valid-type, misc]
            PROPERTY_MAPPING = only

        class GroupOnlyB(second):  # type: ignore[valid-type, misc]
            PROPERTY_MAPPING = only

        claims = {GroupOnlyA: ["a"], GroupOnlyB: ["b"]}
        base = Options(context={"go_factor": 3})
    result = check_sibling_scope(parent, claims, "backend", requests, base_options=base)
    assert not result.passed
    expected = "names:" if case == "no_names" else "setup:"
    assert all(f.startswith(expected) for f in result.failures), result.failures
    if case == "aborts":
        assert any("match aborted" in f for f in result.failures), result.failures
    if case == "runtime_key_in_group":
        assert len(result.failures) == 1 and "'rt_factor'" in result.failures[0], result.failures
    if case == "group_only_key_in_context":
        assert len(result.failures) == 1 and "'go_factor'" in result.failures[0], result.failures


def test_sibling_unloaded_compute_framework_is_a_setup_failure_naming_the_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent, siblings = make_backend_family()

    class UnloadedFramework(ComputeFramework):
        pass

    class UnloadedSibling(parent):  # type: ignore[valid-type, misc]
        BACKENDS = {"c": "c"}

        @classmethod
        def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
            return {UnloadedFramework}

    loaded = PreFilterPlugins.get_cfw_subclasses()
    monkeypatch.setattr(
        PreFilterPlugins, "get_cfw_subclasses", staticmethod(lambda: {c for c in loaded if c is not UnloadedFramework})
    )
    result = check_sibling_scope(parent, {**siblings, UnloadedSibling: ["c"]}, "backend")
    assert not result.passed
    assert any(f.startswith("setup:") and UnloadedSibling.__name__ in f for f in result.failures), result.failures


def test_assert_sibling_scope_passes_silently_for_a_well_scoped_family() -> None:
    parent, siblings = make_backend_family()
    assert_sibling_scope(parent, siblings, "backend")


def test_assert_sibling_scope_raises_for_a_broken_family() -> None:
    parent, siblings = make_backend_family(ungated_second=True)
    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_sibling_scope(parent, siblings, "backend")
    assert "steals:" in str(excinfo.value)
