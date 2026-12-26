"""Hand-set context splits fixed-name sources and follows their downstream consumers."""

import itertools
import re
from decimal import Decimal
from enum import StrEnum
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pytest

from mloda.core.prepare.stable_text import stable_text
from mloda.provider import (
    ComputeFramework,
    DataCreatorFeatureGroup,
    FeatureChainParser,
    FeatureGroup,
    FeatureSet,
    PropertySpec,
)
from mloda.user import (
    ColumnCollisionError,
    Feature,
    FeatureName,
    JoinSpec,
    Link,
    Options,
    ParallelizationMode,
    PluginCollector,
    mloda,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from tests.test_core.test_abstract_plugins.name_bound_fixtures import make_name_bound_fg, make_root_fg

ROOT = "explicit_candidates"
ALTERNATE = "explicit_candidates_alternate"
CONSUMERS = ("explicit_small", "explicit_large")
OUTER = {"explicit_outer_small": (CONSUMERS[0], 1), "explicit_outer_large": (CONSUMERS[1], 2)}
FRAMEWORKS = [PythonDictFramework, PyArrowTable]
ROOT_REMEDY = re.escape(
    "Give every request the same values, mark the keys with split_context_keys, "
    "have the feature group declare them with PropertySpec(split_key=True), or make them group options."
)
NON_ROOT_REMEDY = re.escape(
    "Give every request the same values, mark the keys with split_context_keys, "
    "have the feature group declare them with PropertySpec(split_key=True), "
    "push context keys with cascade_context_keys so the inputs split too, "
    "or make them group options forwarded to the inputs."
)


def _values(data: Any, name: str) -> list[int]:
    return list(data[name].to_pylist()) if isinstance(data, pa.Table) else list(data[name])


def _columns(results: Any) -> dict[str, list[list[int]]]:
    columns: dict[str, list[list[int]]] = {}
    for frame in results:
        data = frame.to_pydict() if isinstance(frame, pa.Table) else frame
        for name, values in data.items():
            columns.setdefault(name, []).append(list(values))
    return {name: sorted(values) for name, values in columns.items()}


class ExplicitContextRoot(DataCreatorFeatureGroup):
    PROPERTY_MAPPING = {
        "top_k": PropertySpec("The hand-set source parameter.", context=True),
        "padding": PropertySpec("A materialized context default.", context=True, default="filled"),
    }
    calls: ClassVar[list[tuple[int, ...]]] = []
    observed: ClassVar[list[Options]] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {ROOT, ALTERNATE}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.calls.append(tuple(sorted(int(feature.options.get("top_k")) for feature in features.features)))
        cls.observed.extend(feature.options for feature in features.features)
        return {str(feature.name): [int(feature.options.get("top_k")) * 10] for feature in features.features}


class RenamingContextConsumer(FeatureGroup):
    PROPERTY_MAPPING = {"candidates_top_k": PropertySpec("Renamed when handed to the source.", context=True)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(CONSUMERS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        source_options = Options(context={"top_k": options.get("candidates_top_k")})
        return {Feature(ROOT, source_options, split_context_keys={"top_k"})}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {str(feature.name): [value + 1 for value in _values(data, ROOT)] for feature in features.features}


class SecondLevelContextConsumer(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(OUTER)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        source, top_k = OUTER[str(feature_name)]
        return {Feature(source, Options(context={"candidates_top_k": top_k}))}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {
            str(feature.name): [value + 1 for value in _values(data, OUTER[str(feature.name)][0])]
            for feature in features.features
        }


NAMINGS = [(True, "no_patterns"), (False, "no_patterns"), (False, "unreadable_name"), (False, "patterns_raise")]
NAMING_IDS = ["marked", "unmarked", "unmarked-unreadable_name", "unmarked-patterns_raise"]


def _raise_patterns(cls: type) -> Any:
    raise RuntimeError("unreadable patterns")


def _apply_naming(naming: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the root's name patterns unreadable as the naming requires."""
    if naming == "unreadable_name":
        monkeypatch.setattr(ExplicitContextRoot, "PREFIX_PATTERN", ROOT, raising=False)
        # ROOT has no "__" source, so the pattern matches but resolve_name raises.
        with pytest.raises(ValueError):
            FeatureChainParser.resolve_name(
                ROOT, ExplicitContextRoot._get_prefix_patterns(), ExplicitContextRoot.PROPERTY_MAPPING
            )
    elif naming == "patterns_raise":
        monkeypatch.setattr(ExplicitContextRoot, "_get_prefix_patterns", classmethod(_raise_patterns))


def _groups(
    calls: list[tuple[int, ...]], observed: list[Options]
) -> tuple[type[FeatureGroup], type[FeatureGroup], type[FeatureGroup]]:
    ExplicitContextRoot.calls = calls
    ExplicitContextRoot.observed = observed

    return ExplicitContextRoot, RenamingContextConsumer, SecondLevelContextConsumer


def _run(
    requests: list[Feature | str], groups: set[type[FeatureGroup]], frameworks: list[type[ComputeFramework]]
) -> Any:
    return mloda.run_all(
        requests,
        compute_frameworks=frameworks,
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
        parallelization_modes={ParallelizationMode.SYNC},
    )


def _declare_split_key(group: type[FeatureGroup], key: str, **spec: Any) -> type[FeatureGroup]:
    """Return a subclass of group that declares key as a split key; use it in place of group."""
    mapping = group.PROPERTY_MAPPING
    assert mapping is not None
    declared = {**mapping, key: PropertySpec("A declared split key.", split_key=True, **spec)}
    return type(f"{group.__name__}Split{key.title()}", (group,), {"PROPERTY_MAPPING": declared})


def _assert_explicit_source_marker(observed: list[Options], top_k: int, marked: bool = True) -> None:
    matching = [options for options in observed if options.get("top_k") == top_k]
    assert matching
    if marked:
        assert all("top_k" in options.split_context_keys for options in matching)
    assert all(options.inherited_context_keys == frozenset() for options in observed)
    assert all(options.get("padding") == "filled" for options in observed)


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("reverse", [False, True], ids=["direct-first", "consumer-first"])
@pytest.mark.parametrize("direct_top_k", [2, 3], ids=["equal-values", "different-values"])
@pytest.mark.parametrize("marked, naming", NAMINGS, ids=NAMING_IDS)
def test_renamed_input_context_shares_equal_values_and_splits_different_values(
    framework: type[ComputeFramework],
    reverse: bool,
    direct_top_k: int,
    marked: bool,
    naming: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _apply_naming(naming, monkeypatch)
    if not marked:

        def input_features(self: RenamingContextConsumer, options: Options, feature_name: FeatureName) -> set[Feature]:
            return {Feature(ROOT, Options(context={"top_k": options.get("candidates_top_k")}))}

        monkeypatch.setattr(RenamingContextConsumer, "input_features", input_features)
    calls: list[tuple[int, ...]] = []
    observed: list[Options] = []
    root, consumer, _ = _groups(calls, observed)
    requests: list[Feature | str] = [
        Feature(ROOT, Options(context={"top_k": direct_top_k})),
        Feature(CONSUMERS[0], Options(context={"candidates_top_k": 2})),
    ]
    if reverse:
        requests.reverse()

    results = _run(requests, {root, consumer}, [framework])

    assert _columns(results) == {ROOT: [[direct_top_k * 10]], CONSUMERS[0]: [[21]]}
    assert sorted(calls) == ([(2,)] if direct_top_k == 2 else [(2,), (3,)])
    _assert_explicit_source_marker(observed, 2, marked)


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("declared", [False, True], ids=["undeclared", "declared"])
@pytest.mark.parametrize("marked, naming", NAMINGS, ids=NAMING_IDS)
def test_direct_requests_differing_in_a_context_key_are_rejected_unless_marked_or_declared_split(
    framework: type[ComputeFramework], declared: bool, marked: bool, naming: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _apply_naming(naming, monkeypatch)
    calls: list[tuple[int, ...]] = []
    root, _, _ = _groups(calls, [])
    if declared:
        root = _declare_split_key(root, "top_k", context=True)
    keys = {"top_k"} if marked else set()
    requests: list[Feature | str] = [
        Feature(ROOT, Options(context={"top_k": k}), split_context_keys=keys) for k in (2, 3)
    ]

    if not marked and not declared:
        with pytest.raises(
            ValueError, match=f"(?s)is reached twice with differing values for context key.*{ROOT_REMEDY}"
        ):
            _run(requests, {root}, [framework])
        return

    results = _run(requests, {root}, [framework])

    assert sorted(calls) == [(2,), (3,)]
    assert sorted(v for column in _columns(results)[ROOT] for v in column) == [20, 30]
    for top_k, request in zip((2, 3), requests):
        assert isinstance(request, Feature)
        assert _values(results.frame_for(request), ROOT) == [top_k * 10]


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("default_first", [True, False], ids=["default-first", "default-last"])
@pytest.mark.parametrize(
    "default, explicit_value, context",
    [("filled", "other", True), (None, "other", True), (None, None, True), ("filled", "other", False)],
    ids=["filled-vs-other", "none-vs-other", "none-vs-explicit-none", "group-default-vs-other"],
)
def test_split_key_twins_with_and_without_the_defaulted_key_keep_request_order(
    framework: type[ComputeFramework], default_first: bool, default: Any, explicit_value: Any, context: bool
) -> None:
    root, _, _ = _groups([], [])
    root = _declare_split_key(root, "padding", context=context, default=default)
    relying = Feature(ROOT, Options(context={"top_k": 2}))
    explicit = Feature(ROOT, Options(context={"top_k": 2, "padding": explicit_value}))
    requests: list[Feature | str] = [relying, explicit] if default_first else [explicit, relying]

    results = _run(requests, {root}, [framework])

    assert len(results) == 2
    for position, request in enumerate(requests):
        assert isinstance(request, Feature)
        assert results.frame_for(request) is results[position]


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("marked_padding", [{}, {"padding": "other"}], ids=["marked-plain", "marked-sets-key"])
def test_a_defaulted_key_only_a_twin_pushes_does_not_block_the_other_twins_frame(
    framework: type[ComputeFramework], marked_padding: dict[str, str]
) -> None:
    root, _, _ = _groups([], [])
    marked = Feature(ROOT, Options(context={"top_k": 2, **marked_padding}), split_context_keys={"top_k"})
    pushing = Feature(
        ROOT, Options(context={"top_k": 3, "padding": "filled"}, propagate_context_keys=frozenset({"padding"}))
    )
    requests: list[Feature | str] = [marked, pushing]

    results = _run(requests, {root}, [framework])

    assert len(results) == 2
    for position, request in enumerate(requests):
        assert isinstance(request, Feature)
        assert results.frame_for(request) is results[position]


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize(
    "held, ask, allow_none, resolves_to",
    [(None, "omitted", False, 0), ("absent", None, False, 0), (None, "omitted", True, "ambiguous")],
    ids=["omitted-ask-finds-none-step", "none-ask-finds-absent-step", "opted-in-none-stays-ambiguous"],
)
def test_frame_for_reads_absent_and_explicit_none_alike_only_for_a_split_key_not_opted_in_to_none(
    framework: type[ComputeFramework], held: Any, ask: Any, allow_none: bool, resolves_to: int | str
) -> None:
    root, _, _ = _groups([], [])
    root = _declare_split_key(root, "padding", context=True, default=None, allow_explicit_none=allow_none)

    def feature(padding: Any) -> Feature:
        context = {"top_k": 2} if padding == "absent" else {"top_k": 2, "padding": padding}
        return Feature(ROOT, Options(context=context))

    requests: list[Feature | str] = [feature(held), feature("other")]
    asked = feature("absent" if ask == "omitted" else ask)

    results = _run(requests, {root}, [framework])

    assert len(results) == 2
    if resolves_to == "ambiguous":
        with pytest.raises(ValueError, match="ambiguous") as excinfo:
            results.frame_for(asked)
        assert "split context key(s) ['padding']" in str(excinfo.value)
        return
    assert results.frame_for(asked) is results[0]


class _PaddingName(StrEnum):
    A = "a"


EQUAL_PAIRS: list[tuple[Any, Any]] = [
    ([1, 2], (1, 2)),
    (1, 1.0),
    (1, True),
    ({1}, {1.0}),
    ({1: "x"}, {True: "x"}),
    (Decimal(1), 1),
    (_PaddingName.A, "a"),
]
EQUAL_PAIR_IDS = ["list-tuple", "int-float", "int-bool", "set", "dict-key", "decimal-int", "str-enum"]


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("first, second", EQUAL_PAIRS, ids=EQUAL_PAIR_IDS)
def test_members_of_one_step_holding_equal_values_agree_and_frame_for_finds_their_frame(
    framework: type[ComputeFramework], first: Any, second: Any
) -> None:
    root, _, _ = _groups([], [])
    root = _declare_split_key(root, "padding", context=True, default=None)

    def feature(name: str, padding: Any) -> Feature:
        return Feature(name, Options(context={"top_k": 2, "padding": padding}))

    requests: list[Feature | str] = [feature(ROOT, first), feature(ALTERNATE, second), feature(ROOT, "other")]

    results = _run(requests, {root}, [framework])

    shared = results.frame_for(feature(ROOT, first))
    assert results.frame_for(feature(ROOT, second)) is shared
    assert results.frame_for(feature(ROOT, "other")) is not shared


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("first, second", EQUAL_PAIRS, ids=EQUAL_PAIR_IDS)
def test_twin_key_does_not_depend_on_which_members_form_the_step_holds(
    framework: type[ComputeFramework], first: Any, second: Any
) -> None:
    smaller = min((first, second), key=stable_text)

    def twin_key(root_value: Any, alternate_value: Any) -> str:
        root, _, _ = _groups([], [])
        root = _declare_split_key(root, "padding", context=True, default=None)
        requests: list[Feature | str] = [
            Feature(ROOT, Options(context={"top_k": 2, "padding": root_value})),
            Feature(ALTERNATE, Options(context={"top_k": 2, "padding": alternate_value})),
            Feature(ROOT, Options(context={"top_k": 2, "padding": "other"})),
        ]
        results = _run(requests, {root}, [framework])
        [step] = [s for s in results.plan if s.step_kind == "compute" and ALTERNATE in s.requested_feature_names]
        return str(step.twin_key)

    assert twin_key(first, second) == twin_key(smaller, smaller)


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("merge", ["intake", "narrower-fold"])
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_equal_marked_and_plain_requests_keep_the_marker_when_they_merge(
    framework: type[ComputeFramework], merge: str, order: tuple[int, ...]
) -> None:
    calls: list[tuple[int, ...]] = []
    observed: list[Options] = []
    root, consumer, _ = _groups(calls, observed)
    pin = framework.get_class_name() if merge == "narrower-fold" else None
    requests: list[Feature | str] = [
        Feature(ROOT, Options(context={"top_k": 2}), compute_framework=pin),
        Feature(CONSUMERS[0], Options(context={"candidates_top_k": 2}), compute_framework=pin),
        Feature(ROOT, Options(context={"top_k": 3})),
    ]
    frameworks = [framework]
    if merge == "narrower-fold":
        frameworks.extend(candidate for candidate in FRAMEWORKS if candidate is not framework)

    results = _run([requests[index] for index in order], {root, consumer}, frameworks)

    assert _columns(results) == {ROOT: [[20], [30]], CONSUMERS[0]: [[21]]}
    assert sorted(calls) == [(2,), (3,)]
    _assert_explicit_source_marker(observed, 2)


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("reverse", [False, True])
def test_second_level_consumers_follow_explicitly_split_root_variants(
    framework: type[ComputeFramework], reverse: bool
) -> None:
    calls: list[tuple[int, ...]] = []
    observed: list[Options] = []
    groups = _groups(calls, observed)
    requests: list[Feature | str] = list(OUTER)
    if reverse:
        requests.reverse()

    results = _run(requests, set(groups), [framework])

    assert _columns(results) == {"explicit_outer_small": [[12]], "explicit_outer_large": [[22]]}
    assert sorted(calls) == [(1,), (2,)]
    _assert_explicit_source_marker(observed, 1)
    _assert_explicit_source_marker(observed, 2)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_context_metadata_without_a_split_marker_keeps_one_call(framework: type[ComputeFramework]) -> None:
    calls: list[tuple[int, ...]] = []
    observed: list[Options] = []
    root, _, _ = _groups(calls, observed)
    requests = [
        Feature(ROOT, Options(context={"top_k": 2, "metadata": "one"})),
        Feature(ALTERNATE, Options(context={"top_k": 2, "metadata": "two"})),
    ]

    results = _run(list(requests), {root}, [framework])

    assert _columns(results) == {ROOT: [[20]], ALTERNATE: [[20]]}
    assert calls == [(2, 2)]
    assert all(options.split_context_keys == frozenset() for options in observed)


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("marker_location", ["chain-root", "third-direct-root"])
def test_one_marker_in_the_root_scope_keeps_both_plain_downstream_paths_separate(
    framework: type[ComputeFramework], reverse: bool, marker_location: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def input_features(self: RenamingContextConsumer, options: Options, feature_name: FeatureName) -> set[Feature]:
        value = options.get("candidates_top_k")
        keys = {"top_k"} if marker_location == "chain-root" and value == 1 else frozenset[str]()
        return {Feature(ROOT, Options(context={"top_k": value}), split_context_keys=keys)}

    monkeypatch.setattr(RenamingContextConsumer, "input_features", input_features)
    calls: list[tuple[int, ...]] = []
    observed: list[Options] = []
    groups = _groups(calls, observed)
    requests: list[Feature | str] = list(OUTER)
    expected = {"explicit_outer_small": [[12]], "explicit_outer_large": [[22]]}
    expected_calls = [(1,), (2,)]
    marked_value = 1
    if marker_location == "third-direct-root":
        requests.insert(0, Feature(ROOT, Options(context={"top_k": 3}), split_context_keys={"top_k"}))
        expected[ROOT] = [[30]]
        expected_calls.append((3,))
        marked_value = 3
    if reverse:
        requests.reverse()

    results = _run(requests, set(groups), [framework])

    assert _columns(results) == expected
    assert sorted(calls) == expected_calls
    _assert_explicit_source_marker(observed, marked_value)


FORWARDED = ("forwarded_small", "forwarded_large")


class ForwardingConsumer(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(FORWARDED)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(ROOT)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {str(feature.name): [value + 1 for value in _values(data, ROOT)] for feature in features.features}


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("reverse", [False, True])
def test_forwarded_context_key_splits_a_fixed_name_root_without_a_marker(
    framework: type[ComputeFramework], reverse: bool
) -> None:
    calls: list[tuple[int, ...]] = []
    observed: list[Options] = []
    root, _, _ = _groups(calls, observed)
    requests: list[Feature | str] = [
        Feature(name, Options(context={"top_k": top_k}, propagate_context_keys=frozenset({"top_k"})))
        for name, top_k in zip(FORWARDED, (1, 2))
    ]
    if reverse:
        requests.reverse()

    results = _run(requests, {root, ForwardingConsumer}, [framework])

    assert _columns(results) == {"forwarded_small": [[11]], "forwarded_large": [[21]]}
    assert sorted(calls) == [(1,), (2,)]


MID = "marked_mid"
BASE = "marked_base"
TWIN_CONSUMERS = {"marked_twin_one": 1, "marked_twin_two": 2}
MARKING_TWINS: set[str] = set(TWIN_CONSUMERS)


class MarkedBaseRoot(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {BASE}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {BASE: [1]}


class MarkedMid(FeatureGroup):
    PROPERTY_MAPPING = {"level": PropertySpec("The marked value.", context=True)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {MID}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(BASE)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {MID: [1]}


class MarkedTwinConsumer(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(TWIN_CONSUMERS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        level = TWIN_CONSUMERS[str(feature_name)]
        marked: set[str] = {"level"} if str(feature_name) in MARKING_TWINS else set()
        return {Feature(MID, Options(context={"level": level}), split_context_keys=marked)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {str(feature.name): [1] for feature in features.features}


def test_non_root_input_reached_with_differing_values_is_rejected_at_plan_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(f"{__name__}.MARKING_TWINS", set())
    with pytest.raises(
        ValueError, match=f"(?s)is reached twice with differing values for context key.*{NON_ROOT_REMEDY}"
    ) as excinfo:
        _run(list(TWIN_CONSUMERS), {MarkedBaseRoot, MarkedMid, MarkedTwinConsumer}, [PythonDictFramework])
    assert "split_context_keys" in str(excinfo.value)
    assert "split_key" in str(excinfo.value)


@pytest.mark.parametrize(
    "marking, declared",
    [
        ({"marked_twin_one", "marked_twin_two"}, False),
        ({"marked_twin_one"}, False),
        ({"marked_twin_two"}, False),
        (set(), True),
    ],
    ids=["both", "only_first", "only_second", "declared"],
)
def test_non_root_input_reached_with_differing_split_values_forks_with_right_values(
    marking: set[str], declared: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f"{__name__}.MARKING_TWINS", marking)
    mid = _declare_split_key(MarkedMid, "level", context=True) if declared else MarkedMid
    levels: list[int] = []

    def mid_calculate(cls: type[FeatureGroup], data: Any, features: FeatureSet) -> Any:
        level = int(next(iter(features.features)).options.get("level"))
        levels.append(level)
        return {MID: [level]}

    def consumer_calculate(cls: type[FeatureGroup], data: Any, features: FeatureSet) -> Any:
        return {str(feature.name): _values(data, MID) for feature in features.features}

    monkeypatch.setattr(MarkedMid, "calculate_feature", classmethod(mid_calculate))
    monkeypatch.setattr(MarkedTwinConsumer, "calculate_feature", classmethod(consumer_calculate))

    results = _run(list(TWIN_CONSUMERS), {MarkedBaseRoot, mid, MarkedTwinConsumer}, [PythonDictFramework])

    assert _columns(results) == {"marked_twin_one": [[1]], "marked_twin_two": [[2]]}
    assert sorted(levels) == [1, 2]


RM_BASE = "rm_base"
RM_MID = "rm_mid"
RM_CONSUMERS = {"rm_one": 1, "rm_two": 2, "rm_three": 3}
RM_OUTERS = {f"rm_outer_{name[3:]}": name for name in RM_CONSUMERS}
RM_MARKED: set[str] = set()


class ReplacingBaseRoot(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {RM_BASE}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {RM_BASE: [1, 2, 3]}


class ReplacingMid(FeatureGroup):
    PROPERTY_MAPPING = {"level": PropertySpec("The rows depend on it.", context=True)}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {RM_MID}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(RM_BASE)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        level = int(next(iter(features.features)).options.get("level"))
        return {RM_MID: [level] * level}


class ReplacingConsumer(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(RM_CONSUMERS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        keys = {"level"} if str(feature_name) in RM_MARKED else set()
        return {Feature(RM_MID, Options(context={"level": RM_CONSUMERS[str(feature_name)]}), split_context_keys=keys)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {str(feature.name): [sum(data[RM_MID])] * len(data[RM_MID]) for feature in features.features}


class ReplacingOuter(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(RM_OUTERS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(RM_OUTERS[str(feature_name)])}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {str(feature.name): data[RM_OUTERS[str(feature.name)]] for feature in features.features}


RM_GROUPS: set[type[FeatureGroup]] = {ReplacingBaseRoot, ReplacingMid, ReplacingConsumer, ReplacingOuter}


def _rm_expected(levels: tuple[int, ...]) -> dict[str, list[list[int]]]:
    return {name: [[level * level] * level] for name, level in RM_CONSUMERS.items() if level in levels}


@pytest.mark.parametrize("placement", ["third-consumer", "third-direct", "every-copy", "no-marker", "declared"])
def test_a_marker_on_one_copy_of_a_replaces_rows_input_splits_every_copy(
    placement: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    marked = {
        "third-consumer": {"rm_three"},
        "third-direct": set(),
        "every-copy": set(RM_CONSUMERS),
        "no-marker": set(),
        "declared": set(),
    }[placement]
    monkeypatch.setattr(f"{__name__}.RM_MARKED", marked)
    groups = RM_GROUPS
    if placement == "declared":
        groups = (RM_GROUPS - {ReplacingMid}) | {_declare_split_key(ReplacingMid, "level", context=True)}
    requests: list[Feature | str] = ["rm_one", "rm_two"]
    requests.append(
        Feature(RM_MID, Options(context={"level": 3}), split_context_keys={"level"})
        if placement == "third-direct"
        else "rm_three"
    )

    if placement == "no-marker":
        with pytest.raises(
            ValueError,
            match=f"(?s)is reached twice with differing values for context key.*{NON_ROOT_REMEDY}",
        ):
            _run(requests, groups, [PythonDictFramework])
        return

    columns = _columns(_run(requests, groups, [PythonDictFramework]))

    if placement == "third-direct":
        assert columns == {**_rm_expected((1, 2)), RM_MID: [[3, 3, 3]]}
    else:
        assert columns == _rm_expected((1, 2, 3))


@pytest.mark.parametrize("marked", [{"rm_three"}, set(RM_CONSUMERS)], ids=["one-copy", "all-copies"])
def test_second_level_consumers_follow_split_replaces_rows_copies(
    marked: set[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(f"{__name__}.RM_MARKED", marked)

    columns = _columns(_run(list(RM_OUTERS), RM_GROUPS, [PythonDictFramework]))

    assert columns == {outer: [[level * level] * level] for outer, level in zip(RM_OUTERS, RM_CONSUMERS.values())}


SPLIT_CASES = [
    ("context", False),
    ("context", True),
    ("group", False),
    ("default", False),
    ("default", True),
    ("name_bound", False),
    ("name_bound-undeclared", False),
]


@pytest.mark.parametrize(
    "form, equal", SPLIT_CASES, ids=[f"{form}-{'equal' if equal else 'different'}" for form, equal in SPLIT_CASES]
)
def test_names_differing_in_a_declared_split_key_compute_in_separate_calls(form: str, equal: bool) -> None:
    if form in ("name_bound", "name_bound-undeclared"):
        declared = form == "name_bound"
        nb_calls: list[list[str]] = []
        provider = make_name_bound_fg(
            "SplitKeyBound",
            __name__,
            "splitkb",
            ("w",),
            input_column="split_bound_src",
            calls=nb_calls,
            split_keys=("w",) if declared else (),
        )
        source = make_root_fg("SplitKeyBound", __name__, "split_bound_src", [1, 2])

        _run(
            [Feature("split_bound_src__splitkb_a"), Feature("split_bound_src__splitkb_b")],
            {provider, source},
            [PythonDictFramework],
        )

        both = ["split_bound_src__splitkb_a", "split_bound_src__splitkb_b"]
        expected = [[both[0]], [both[1]]] if declared else [both]
        assert sorted(sorted(call) for call in nb_calls) == expected
        return

    calls: list[tuple[int, ...]] = []
    observed: list[Options] = []
    root, _, _ = _groups(calls, observed)
    first, second = (2, 2) if equal or form == "default" else (2, 3)
    if form == "context":
        root = _declare_split_key(root, "top_k", context=True)
        requests = [
            Feature(ROOT, Options(context={"top_k": first})),
            Feature(ALTERNATE, Options(context={"top_k": second})),
        ]
    elif form == "group":
        root = _declare_split_key(root, "top_k", context=False)
        requests = [
            Feature(ROOT, Options(group={"top_k": first})),
            Feature(ALTERNATE, Options(group={"top_k": second})),
        ]
    else:
        root = _declare_split_key(root, "padding", context=True, default="filled")
        other: dict[str, Any] = {} if equal else {"padding": "other"}
        requests = [
            Feature(ROOT, Options(context={"top_k": 2})),
            Feature(ALTERNATE, Options(context={"top_k": 2, **other})),
        ]

    _run(list(requests), {root}, [PythonDictFramework])

    assert sorted(calls) == ([(2, 2)] if equal else [(first,), (second,)])
    if form == "group":
        assert all("top_k" in options.group and "top_k" not in options.context for options in observed)


TWIN_VALUES: dict[str, tuple[str, str, Any, Any]] = {
    "group-minus-one-two": ("group", "top_k", -1, -2),
    "split-minus-one-two": ("context", "top_k", -1, -2),
    "split-dict-items": ("context", "padding", {"a": 1}, (("a", 1),)),
    "group-equal-arrays": ("group", "blob", np.arange(3), np.arange(3)),
}


@pytest.mark.parametrize(
    "case, second_name",
    [
        ("group-minus-one-two", ROOT),
        ("group-minus-one-two", ALTERNATE),
        ("split-minus-one-two", ROOT),
        ("split-minus-one-two", ALTERNATE),
        ("split-dict-items", ROOT),
        ("group-equal-arrays", ALTERNATE),
    ],
    ids=lambda value: {ROOT: "same-name", ALTERNATE: "different-names"}.get(value, value),
)
def test_values_share_a_call_only_when_equal(case: str, second_name: str) -> None:
    holder, key, first, second = TWIN_VALUES[case]
    calls: list[tuple[int, ...]] = []
    root, _, _ = _groups(calls, [])
    if holder == "context":
        root = _declare_split_key(root, key, context=True)

    def feature(name: str, value: Any) -> Feature:
        options: dict[str, Any] = {"group": {}, "context": {"top_k": 2}}
        if key == "top_k":
            options["context"] = {}
        options[holder][key] = value
        return Feature(name, Options(**options))

    requests = [feature(ROOT, first), feature(second_name, second)]
    top_ks = [first, second] if key == "top_k" else [2, 2]
    shared = case == "group-equal-arrays"

    results = _run(list(requests), {root}, [PythonDictFramework])

    expected_calls = [(2, 2)] if shared else sorted((top_k,) for top_k in top_ks)
    assert sorted(calls) == expected_calls
    assert len(results) == len(expected_calls)
    for request, top_k in zip(requests, top_ks):
        assert _values(results.frame_for(request), str(request.name)) == [top_k * 10]
    assert (results.frame_for(requests[0]) is results.frame_for(requests[1])) is shared


def test_frame_for_reads_a_name_bound_split_key_from_the_feature_name() -> None:
    provider = make_name_bound_fg(
        "SplitKeyBoundFrame",
        __name__,
        "splitkf",
        ("w",),
        unbound_keys=("p",),
        defaults={"w": "z", "p": "d"},
        input_column="split_bound_frame_src",
        split_keys=("w", "p"),
    )
    source = make_root_fg("SplitKeyBoundFrame", __name__, "split_bound_frame_src", [1, 2])
    name = "split_bound_frame_src__splitkf_a"
    requests: list[Feature | str] = [Feature(name), Feature(name, Options(context={"p": "x"}))]

    results = _run(requests, {provider, source}, [PythonDictFramework])

    assert len(results) == 2
    for position, request in enumerate(requests):
        assert isinstance(request, Feature)
        assert results.frame_for(request) is results[position]


SPLIT_INPUTS = {"split_consumer_a": ROOT, "split_consumer_b": ALTERNATE}
SPLIT_CONSUMER_CALLS: list[list[str]] = []


class SplitKeyConsumer(FeatureGroup):
    PROPERTY_MAPPING = {"top_k": PropertySpec("The consumer split key.", context=True)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(SPLIT_INPUTS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(SPLIT_INPUTS[str(feature_name)], Options(context={"top_k": options.get("top_k")}))}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        SPLIT_CONSUMER_CALLS.append(sorted(str(feature.name) for feature in features.features))
        return {str(feature.name): _values(data, SPLIT_INPUTS[str(feature.name)]) for feature in features.features}


def test_a_split_key_a_consumer_declares_does_not_split_its_input_group(monkeypatch: pytest.MonkeyPatch) -> None:
    consumer_calls: list[list[str]] = []
    monkeypatch.setattr(f"{__name__}.SPLIT_CONSUMER_CALLS", consumer_calls)
    consumer = _declare_split_key(SplitKeyConsumer, "top_k", context=True)
    calls: list[tuple[int, ...]] = []
    root, _, _ = _groups(calls, [])
    requests: list[Feature | str] = [
        Feature("split_consumer_a", Options(context={"top_k": 2})),
        Feature("split_consumer_b", Options(context={"top_k": 3})),
    ]

    results = _run(requests, {root, consumer}, [PythonDictFramework])

    assert _columns(results) == {"split_consumer_a": [[20]], "split_consumer_b": [[30]]}
    assert calls == [(2, 3)]
    assert sorted(consumer_calls) == [["split_consumer_a"], ["split_consumer_b"]]


NB_SOURCE = "split_nb_src"
NB_NAME = f"{NB_SOURCE}__splitkc_5"


WRITTEN_SHAPES = [(False, False), (True, False), (True, True)]
WRITTEN_SHAPE_IDS = ["undeclared", "declared_appending", "declared_replaces_rows"]
WRITTEN_REQUESTS: dict[str, list[str | float | None]] = {
    "name_then_str": [None, "5"],
    "str_then_name": ["5", None],
    "str_then_float": ["5", 5.0],
    "float_then_str": [5.0, "5"],
}


def _written_requests(order: str) -> list[Feature | str]:
    return [
        Feature(NB_NAME) if value is None else Feature(NB_NAME, Options(context={"w": value}))
        for value in WRITTEN_REQUESTS[order]
    ]


@pytest.mark.parametrize("order", list(WRITTEN_REQUESTS))
@pytest.mark.parametrize("declared, replaces_rows", WRITTEN_SHAPES, ids=WRITTEN_SHAPE_IDS)
def test_requests_differing_only_in_the_written_form_of_a_name_bound_value(
    declared: bool, replaces_rows: bool, order: str
) -> None:
    calls: list[list[str]] = []
    provider = make_name_bound_fg(
        "SplitKeyWritten",
        __name__,
        "splitkc",
        ("w",),
        converters={"w": int},
        capture="[0-9]",
        input_column=NB_SOURCE,
        calls=calls,
        replaces_rows=replaces_rows,
        split_keys=("w",) if declared else (),
    )
    source = make_root_fg("SplitKeyWritten", __name__, NB_SOURCE, [1, 2, 3])

    results = _run(_written_requests(order), {provider, source}, [PythonDictFramework])

    assert calls == [[NB_NAME]]
    assert _columns(results).get(NB_NAME) == [[1, 2, 3]]


@pytest.mark.parametrize("order", ["name_then_str", "str_then_float"])
def test_written_forms_of_a_name_bound_value_return_one_appended_column_on_pyarrow(order: str) -> None:
    provider = make_name_bound_fg(
        "SplitKeyWrittenArrow",
        __name__,
        "splitkc",
        ("w",),
        converters={"w": int},
        capture="[0-9]",
        input_column=NB_SOURCE,
        append_columns=True,
    )
    source = make_root_fg("SplitKeyWrittenArrow", __name__, NB_SOURCE, [1, 2, 3], append_columns=True)

    results = _run(_written_requests(order), {provider, source}, [PyArrowTable])

    tables = [frame for frame in results if isinstance(frame, pa.Table)]
    assert len(tables) == 1
    assert tables[0].column_names.count(NB_NAME) == 1
    assert tables[0][NB_NAME].to_pylist() == [1, 2, 3]


def test_a_written_form_request_that_also_differs_in_an_unbound_key_does_not_merge() -> None:
    provider = make_name_bound_fg(
        "SplitKeyWrittenUnbound",
        __name__,
        "splitkc",
        ("w",),
        unbound_keys=("u",),
        converters={"w": int},
        capture="[0-9]",
        input_column=NB_SOURCE,
    )
    source = make_root_fg("SplitKeyWrittenUnbound", __name__, NB_SOURCE, [1, 2, 3])
    requests: list[Feature | str] = [
        Feature(NB_NAME, Options(context={"u": "a"})),
        Feature(NB_NAME, Options(context={"w": "5", "u": "b"})),
    ]

    with pytest.raises(ColumnCollisionError) as excinfo:
        _run(requests, {provider, source}, [PythonDictFramework])

    assert excinfo.value.option_keys == ("u",)


CONTRADICTING_REQUESTS: dict[str, list[str | None]] = {
    "name_first": [None, "6"],
    "contradicting_first": ["6", None],
    "both_contradicting": ["6", "7"],
}


@pytest.mark.parametrize("order", list(CONTRADICTING_REQUESTS))
@pytest.mark.parametrize("declared, replaces_rows", WRITTEN_SHAPES, ids=WRITTEN_SHAPE_IDS)
def test_a_value_contradicting_the_name_splits_when_declared_and_is_refused_otherwise(
    declared: bool, replaces_rows: bool, order: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLODA_ALLOW_FORWARDED_NAME_MISMATCH", "1")
    calls: list[list[str]] = []
    provider = make_name_bound_fg(
        "SplitKeyWrittenMismatch",
        __name__,
        "splitkc",
        ("w",),
        converters={"w": int},
        capture="[0-9]",
        input_column=NB_SOURCE,
        calls=calls,
        replaces_rows=replaces_rows,
        split_keys=("w",) if declared else (),
    )
    source = make_root_fg("SplitKeyWrittenMismatch", __name__, NB_SOURCE, [1, 2, 3])
    requests: list[Feature | str] = [
        Feature(NB_NAME) if value is None else Feature(NB_NAME, Options(context={"w": value}))
        for value in CONTRADICTING_REQUESTS[order]
    ]

    if not declared:
        with pytest.raises(ColumnCollisionError) as excinfo:
            _run(requests, {provider, source}, [PythonDictFramework])
        assert excinfo.value.option_keys == ("w",)
        assert "contradicts" in str(excinfo.value)
        assert NB_NAME in str(excinfo.value)
        return

    results = _run(requests, {provider, source}, [PythonDictFramework])

    assert calls == [[NB_NAME], [NB_NAME]]
    if not replaces_rows:
        assert len(results) == 2
        assert [_values(frame, NB_NAME) for frame in results] == [[1, 2, 3], [1, 2, 3]]


class WrittenFormConsumer(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"written_form_consumer"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(NB_NAME, Options(context={"w": "5"}))}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"written_form_consumer": _values(data, NB_NAME)}


SKIP_KINDS = ["skip_check_mixin", "plain_group"]


@pytest.mark.parametrize("group_kind", ["standard", *SKIP_KINDS])
@pytest.mark.parametrize("direct_first", [True, False], ids=["direct_first", "consumer_first"])
def test_a_consumer_input_contradicting_the_name_next_to_a_direct_request_is_refused(
    direct_first: bool, group_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLODA_ALLOW_FORWARDED_NAME_MISMATCH", "1")
    _push_six(monkeypatch)
    if group_kind == "standard":
        provider = make_name_bound_fg(
            "SplitKeyWrittenConsumerMismatch",
            __name__,
            "splitkc",
            ("w",),
            converters={"w": int},
            capture="[0-9]",
            input_column=NB_SOURCE,
        )
    else:
        provider = _skip_check_group(group_kind, False, [])
    source = make_root_fg(f"SplitKeyWrittenConsumerMismatch{group_kind}", __name__, NB_SOURCE, [1, 2, 3])
    requests: list[Feature | str] = [Feature(NB_NAME), Feature("written_form_consumer")]
    if not direct_first:
        requests.reverse()

    with pytest.raises(ColumnCollisionError) as excinfo:
        _run(requests, {provider, source, WrittenFormConsumer}, [PythonDictFramework])

    assert excinfo.value.option_keys == ("w",)
    assert "contradicts" in str(excinfo.value)


NB_OTHER = f"{NB_SOURCE}__splitkc_7"
SKIP_FRAMEWORKS = [(PythonDictFramework, False), (PyArrowTable, True)]
SKIP_FRAMEWORK_IDS = ["python_dict", "pyarrow_appending"]


def _skip_check_group(kind: str, append: bool, calls: list[list[str]]) -> type[FeatureGroup]:
    """A group whose match accepts a value contradicting the name, from the mixin or a plain FeatureGroup."""
    if kind in ("skip_check_mixin", "replaces_rows"):
        return make_name_bound_fg(
            f"SkipCheck{kind}{append}",
            __name__,
            "splitkc",
            ("w",),
            converters={"w": int},
            capture="[0-9]",
            input_column=NB_SOURCE,
            calls=calls,
            append_columns=append,
            replaces_rows=kind == "replaces_rows",
            skip_agreement_check=True,
        )

    if kind == "root":

        def root_calculate(cls: Any, data: Any, features: FeatureSet) -> Any:
            names = [str(feature.name) for feature in features.features]
            calls.append(names)
            if append:
                return pa.table({name: [1, 2, 3] for name in dict.fromkeys(names)})
            return {name: [1, 2, 3] for name in names}

        root_namespace = {
            "__module__": __name__,
            "PREFIX_PATTERN": r".*__splitkc_(?P<w>[0-9])$",
            "PROPERTY_MAPPING": {"w": PropertySpec("Declared key.", context=True, name_converter=int)},
            "feature_names_supported": classmethod(lambda cls: {NB_NAME}),
            "calculate_feature": classmethod(root_calculate),
        }
        return type(f"RootSkipCheck{append}", (DataCreatorFeatureGroup,), root_namespace)

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        calls.append([str(feature.name) for feature in features.features])
        if append:
            for feature in features.features:
                data = data.append_column(str(feature.name), data[NB_SOURCE])
            return data
        return {str(feature.name): data[NB_SOURCE] for feature in features.features}

    namespace = {
        "__module__": __name__,
        "PREFIX_PATTERN": r".*__splitkc_(?P<w>[0-9])$",
        "PROPERTY_MAPPING": {"w": PropertySpec("Declared key.", context=True, name_converter=int)},
        "feature_names_supported": classmethod(lambda cls: {NB_NAME}),
        "input_features": lambda self, options, feature_name: {Feature(NB_SOURCE)},
        "calculate_feature": classmethod(calculate_feature),
    }
    return type(f"PlainSkipCheck{append}", (FeatureGroup,), namespace)


def _pushing_consumer(name: str, *values: str) -> type[FeatureGroup]:
    """A consumer named ``name`` reading NB_NAME once per value of ``w``."""

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        return {name: _values(data, NB_NAME)}

    namespace = {
        "__module__": __name__,
        "feature_names_supported": classmethod(lambda cls: {name}),
        "input_features": lambda self, options, feature_name: {
            Feature(NB_NAME, Options(context={"w": value})) for value in values
        },
        "calculate_feature": classmethod(calculate_feature),
    }
    return type(f"PushingConsumer_{name}", (FeatureGroup,), namespace)


def _push_six(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        WrittenFormConsumer,
        "input_features",
        lambda self, options, feature_name: {Feature(NB_NAME, Options(context={"w": "6"}))},
    )


@pytest.mark.parametrize("kind", [*SKIP_KINDS, "replaces_rows", "root"])
@pytest.mark.parametrize("framework, append", SKIP_FRAMEWORKS, ids=SKIP_FRAMEWORK_IDS)
@pytest.mark.parametrize("shape", ["direct_first", "consumer_first", "two_consumers"])
def test_a_skip_check_group_computes_copies_contradicting_the_name_in_separate_calls(
    shape: str, framework: type[ComputeFramework], append: bool, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLODA_ALLOW_FORWARDED_NAME_MISMATCH", raising=False)
    calls: list[list[str]] = []
    provider = _skip_check_group(kind, append, calls)
    groups: set[type[FeatureGroup]] = {provider}
    if kind != "root":
        groups.add(make_root_fg(f"SkipCheck{kind}", __name__, NB_SOURCE, [1, 2, 3], append_columns=append))
    if shape == "two_consumers":
        groups |= {_pushing_consumer("skip_c6", "6"), _pushing_consumer("skip_c7", "7")}
        requests: list[Feature | str] = ["skip_c6", "skip_c7"]
        expected = {"skip_c6": [[1, 2, 3]], "skip_c7": [[1, 2, 3]]}
    else:
        _push_six(monkeypatch)
        groups.add(WrittenFormConsumer)
        requests = [Feature(NB_NAME), "written_form_consumer"]
        if shape == "consumer_first":
            requests.reverse()
        expected = {NB_NAME: [[1, 2, 3]], "written_form_consumer": [[1, 2, 3]]}

    results = _run(requests, groups, [framework])

    assert sorted(calls) == [[NB_NAME], [NB_NAME]]
    assert _columns(results) == expected


@pytest.mark.parametrize("kind", SKIP_KINDS)
@pytest.mark.parametrize("order", ["name_first", "contradicting_first"])
def test_direct_requests_of_a_skip_check_group_contradicting_the_name_are_refused(
    order: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLODA_ALLOW_FORWARDED_NAME_MISMATCH", raising=False)
    calls: list[list[str]] = []
    provider = _skip_check_group(kind, False, calls)
    source = make_root_fg(f"SkipCheckDirect{kind}", __name__, NB_SOURCE, [1, 2, 3])
    requests: list[Feature | str] = [Feature(NB_NAME), Feature(NB_NAME, Options(context={"w": "6"}))]
    if order == "contradicting_first":
        requests.reverse()

    with pytest.raises(ColumnCollisionError) as excinfo:
        _run(requests, {provider, source}, [PythonDictFramework])

    assert excinfo.value.option_keys == ("w",)
    assert "contradicts" in str(excinfo.value)
    assert NB_NAME in str(excinfo.value)
    assert calls == []


@pytest.mark.parametrize("kind", SKIP_KINDS)
def test_one_consumer_reading_both_contradicting_copies_of_a_skip_check_group_is_refused(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLODA_ALLOW_FORWARDED_NAME_MISMATCH", raising=False)
    calls: list[list[str]] = []
    provider = _skip_check_group(kind, False, calls)
    source = make_root_fg(f"SkipCheckBoth{kind}", __name__, NB_SOURCE, [1, 2, 3])
    consumer = _pushing_consumer("skip_both", "6", "7")

    with pytest.raises(ColumnCollisionError) as excinfo:
        _run(["skip_both"], {provider, source, consumer}, [PythonDictFramework])

    assert excinfo.value.option_keys == ("w",)
    assert calls == []


@pytest.mark.parametrize("kind", SKIP_KINDS)
def test_a_skip_check_group_keeps_a_direct_request_and_a_consumer_input_agreeing_in_another_form_merged(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLODA_ALLOW_FORWARDED_NAME_MISMATCH", raising=False)
    calls: list[list[str]] = []
    provider = _skip_check_group(kind, False, calls)
    source = make_root_fg(f"SkipCheckAgree{kind}", __name__, NB_SOURCE, [1, 2, 3])
    consumer = _pushing_consumer("skip_five", "5")
    requests: list[Feature | str] = [Feature(NB_NAME), "skip_five"]

    results = _run(requests, {provider, source, consumer}, [PythonDictFramework])

    assert calls == [[NB_NAME]]
    assert _columns(results) == {NB_NAME: [[1, 2, 3]], "skip_five": [[1, 2, 3]]}


@pytest.mark.parametrize("framework, append", SKIP_FRAMEWORKS, ids=SKIP_FRAMEWORK_IDS)
def test_another_name_of_a_skip_check_group_computes_next_to_contradicting_copies(
    framework: type[ComputeFramework], append: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLODA_ALLOW_FORWARDED_NAME_MISMATCH", raising=False)
    _push_six(monkeypatch)
    calls: list[list[str]] = []
    provider = _skip_check_group("skip_check_mixin", append, calls)
    source = make_root_fg("SkipCheckOther", __name__, NB_SOURCE, [1, 2, 3], append_columns=append)
    requests: list[Feature | str] = [Feature(NB_NAME), "written_form_consumer", Feature(NB_OTHER)]

    results = _run(requests, {provider, source, WrittenFormConsumer}, [framework])

    assert sorted(calls) == [[NB_NAME], [NB_NAME], [NB_OTHER]]
    assert len(results) == 3
    assert _columns(results) == {
        NB_NAME: [[1, 2, 3]],
        NB_OTHER: [[1, 2, 3]],
        "written_form_consumer": [[1, 2, 3]],
    }


@pytest.mark.parametrize("direct_first", [True, False], ids=["direct_first", "consumer_first"])
def test_a_typed_direct_request_merges_with_an_untyped_written_form_input(direct_first: bool) -> None:
    calls: list[list[str]] = []
    provider = make_name_bound_fg(
        "SplitKeyWrittenTyped",
        __name__,
        "splitkc",
        ("w",),
        converters={"w": int},
        capture="[0-9]",
        input_column=NB_SOURCE,
        calls=calls,
    )
    source = make_root_fg("SplitKeyWrittenTyped", __name__, NB_SOURCE, [1, 2, 3])
    requests: list[Feature | str] = [Feature.int64_of(NB_NAME), Feature("written_form_consumer")]
    if not direct_first:
        requests.reverse()

    _run(requests, {provider, source, WrittenFormConsumer}, [PythonDictFramework])

    assert calls == [[NB_NAME]]


GAP_SOURCES = ("gap_src_a", "gap_src_b")
GAP_MID = "gap_mid"
GAP_CONSUMERS = {"gap_consumer_a": (1, GAP_SOURCES[0]), "gap_consumer_b": (2, GAP_SOURCES[1])}
GAP_MARKED: set[str] = set()


class GapSourceRoot(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(GAP_SOURCES)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {name: [10] for name in GAP_SOURCES}


class GapMid(FeatureGroup):
    PROPERTY_MAPPING = {
        "level": PropertySpec("The level.", context=True),
        "src": PropertySpec("The input name.", context=True),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {GAP_MID}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(options.get("src"))}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        options = next(iter(features.features)).options
        return {GAP_MID: [value + int(options.get("level")) for value in _values(data, options.get("src"))]}


class GapConsumer(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(GAP_CONSUMERS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        level, src = GAP_CONSUMERS[str(feature_name)]
        marked: set[str] = {"level"} if str(feature_name) in GAP_MARKED else set()
        return {Feature(GAP_MID, Options(context={"level": level, "src": src}), split_context_keys=marked)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {str(feature.name): _values(data, GAP_MID) for feature in features.features}


def _gap_requests(key_form: str, request_form: str, monkeypatch: pytest.MonkeyPatch) -> list[Feature | str]:
    names: list[Feature | str] = list(GAP_CONSUMERS)
    marked = {"marked": set(names), "marked_one": set(names[:1])}.get(key_form, set())
    monkeypatch.setattr(f"{__name__}.GAP_MARKED", marked if request_form == "consumer" else set())
    if request_form == "direct":
        return [
            Feature(
                GAP_MID,
                Options(context={"level": level, "src": src}),
                split_context_keys={"level"} if name in marked else set(),
            )
            for name, (level, src) in GAP_CONSUMERS.items()
        ]
    if key_form == "pushed":
        return [
            Feature(
                name,
                Options(context={"level": level}, propagate_context_keys=frozenset({"level"})),
            )
            for name, (level, _) in GAP_CONSUMERS.items()
        ]
    return names


def _assert_refused_context_copies(error: ColumnCollisionError) -> None:
    assert error.reason == "context"
    assert "level" in error.option_keys
    message = str(error)
    assert "is reached twice with differing values for context key" in message
    assert "into one frame" in message
    assert "group options" in message


@pytest.mark.parametrize("request_form", ["direct", "consumer"])
def test_plain_context_copies_reading_different_inputs_in_one_frame_are_refused(
    request_form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = _gap_requests("plain", request_form, monkeypatch)

    with pytest.raises(ColumnCollisionError) as excinfo:
        _run(requests, {GapSourceRoot, GapMid, GapConsumer}, [PythonDictFramework])

    _assert_refused_context_copies(excinfo.value)
    assert tuple(excinfo.value.inputs) == GAP_SOURCES
    assert len(excinfo.value.resolving_paths) == 2


@pytest.mark.parametrize(
    "key_form, request_form",
    [
        ("declared", "direct"),
        ("declared", "consumer"),
        ("marked", "direct"),
        ("marked", "consumer"),
        ("marked_one", "direct"),
        ("marked_one", "consumer"),
        ("pushed", "consumer"),
    ],
)
def test_split_context_copies_reading_different_inputs_in_one_frame_fork_with_right_values(
    key_form: str, request_form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests = _gap_requests(key_form, request_form, monkeypatch)

    mid = _declare_split_key(GapMid, "level", context=True) if key_form == "declared" else GapMid

    results = _run(requests, {GapSourceRoot, mid, GapConsumer}, [PythonDictFramework])

    if request_form == "direct":
        assert _columns(results) == {GAP_MID: [[11], [12]]}
    else:
        assert _columns(results) == {"gap_consumer_a": [[11]], "gap_consumer_b": [[12]]}


class GapJoinedSource(DataCreatorFeatureGroup):
    """A second source, joined to GapSourceRoot for the input gap_joined."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"gap_id_b", "gap_other"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"gap_id_b": [1], "gap_other": [20]}


class GapKeyedSource(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"gap_id_a", "gap_keyed"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"gap_id_a": [1], "gap_keyed": [10]}


class GapWideMid(GapMid):
    """GapMid reading every column named in the comma separated src."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(name) for name in options.get("src").split(",")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        options = next(iter(features.features)).options
        first = options.get("src").split(",")[0]
        return {GAP_MID: [value + int(options.get("level")) for value in _values(data, first)]}


def test_plain_context_copies_reading_different_sources_into_one_frame_are_refused() -> None:
    requests: list[Feature | str] = [
        Feature(GAP_MID, Options(context={"level": level, "src": src}))
        for level, src in ((1, "gap_keyed"), (2, "gap_keyed,gap_other"))
    ]
    link = Link.inner(JoinSpec(GapKeyedSource, "gap_id_a"), JoinSpec(GapJoinedSource, "gap_id_b"))

    with pytest.raises(ColumnCollisionError) as excinfo:
        mloda.run_all(
            requests,
            links={link},
            compute_frameworks=[PythonDictFramework],
            plugin_collector=PluginCollector.enabled_feature_groups({GapKeyedSource, GapJoinedSource, GapWideMid}),
        )

    _assert_refused_context_copies(excinfo.value)


RM_BOTH = "rm_both"
RM_BOTH_PIN: str | None = None


class ReplacingBothConsumer(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {RM_BOTH}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(RM_MID, Options(context={"level": level}), compute_framework=RM_BOTH_PIN) for level in (1, 2)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {RM_BOTH: [1]}


@pytest.mark.parametrize("across_frameworks", [False, True], ids=["one-framework", "two-frameworks"])
def test_one_consumer_reading_both_split_copies_of_a_replaces_rows_input_is_refused(
    across_frameworks: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    mid = _declare_split_key(ReplacingMid, "level", context=True)
    groups: set[type[FeatureGroup]] = {ReplacingBaseRoot, mid, ReplacingBothConsumer}
    request = Feature(RM_BOTH)
    frameworks: list[type[ComputeFramework]] = [PythonDictFramework]
    if across_frameworks:
        monkeypatch.setattr(f"{__name__}.RM_BOTH_PIN", PythonDictFramework.get_class_name())
        request = Feature(RM_BOTH, compute_framework=PyArrowTable.get_class_name())
        frameworks = [PythonDictFramework, PyArrowTable]

    with pytest.raises(ValueError, match="which are on different frames"):
        _run([request], groups, frameworks)
