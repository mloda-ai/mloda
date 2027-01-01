"""Filters are probed per feature but attached per FeatureSet, so a decline is silently widened.
The scope stays per FeatureSet; the divergence must be reported as a WARNING, once, per probed feature.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, ClassVar

import pytest

from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.provider import DataCreatorFeatureGroup, property_spec
from mloda.user import (
    DataType,
    Feature,
    FeatureName,
    FilterType,
    GlobalFilter,
    JoinSpec,
    Link,
    Options,
    PluginCollector,
    mloda,
)
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework


EP_LOGGER_NAME = "mloda.core.prepare.execution_plan"

# The fsp_ prefix keeps every feature name unique to this module.
FSP_DECLINE = "fsp_decline_feat"  # probing this feature makes the group decline the filter
FSP_ACCEPT = "fsp_accept_feat"  # probing this feature makes the group accept the filter
FSP_FILTER = "fsp_filter_feat"  # the filter feature whose match hook answers per probing feature
FSP_SAME = "fsp_same_feat"  # requested twice, once per mode: one name, two features, one set
FSP_UNIFORM_A = "fsp_uniform_a_feat"  # two different names, identical options, both accepting
FSP_UNIFORM_B = "fsp_uniform_b_feat"
FSP_MODE_KEY = "fsp_mode"  # "a" declines, "b" accepts

SERVED_FSP_NAMES = (FSP_DECLINE, FSP_ACCEPT, FSP_SAME, FSP_UNIFORM_A, FSP_UNIFORM_B)
ALL_FSP_NAMES = SERVED_FSP_NAMES + (FSP_FILTER,)


def _sentinel(features: FeatureSet) -> dict[str, list[int]]:
    """One row per served feature carrying the number of filters the set was handed (-1 for None)."""
    delivered = -1 if features.filters is None else len(features.filters)
    return {str(feature.name): [delivered] for feature in features.features}


def _make_fg(capture: list[tuple[Feature, ...]] | None = None, declare_mode_key: bool = False) -> type[FeatureGroup]:
    """A throwaway root group whose filter-feature match depends on the probing feature's mode."""

    class FspScopeFG(DataCreatorFeatureGroup):
        PROPERTY_MAPPING = {FSP_MODE_KEY: property_spec(FSP_MODE_KEY, context=True)} if declare_mode_key else {}

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return set(ALL_FSP_NAMES)

        @classmethod
        def match_feature_group_criteria(
            cls,
            feature_name: FeatureName | str,
            options: Options,
            data_access_collection: DataAccessCollection | None = None,
        ) -> bool:
            if str(feature_name) == FSP_FILTER:
                # identify_matched_filters enriched the filter feature with the probing feature's options.
                return bool(options.get(FSP_MODE_KEY) == "b")
            return str(feature_name) in SERVED_FSP_NAMES

        @classmethod
        def final_filters(cls) -> bool:
            # The payload is a sentinel, not filterable data.
            return False

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            if capture is not None:
                capture.append(tuple(features.features))
            return _sentinel(features)

    return FspScopeFG


def _filter_on_fsp() -> GlobalFilter:
    """A GlobalFilter carrying one filter on the filter feature."""
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature(FSP_FILTER), FilterType.EQUAL, {"value": 1})
    return global_filter


def _options(mode: str, in_group: bool = False) -> Options:
    """The deciding option, either as a plain context option or as a group option."""
    return Options(group={FSP_MODE_KEY: mode}) if in_group else Options(context={FSP_MODE_KEY: mode})


def _mode_pair(in_group: bool) -> list[Feature | str]:
    """The declining and the accepting feature, two names, one mode each."""
    return [Feature(FSP_DECLINE, _options("a", in_group)), Feature(FSP_ACCEPT, _options("b", in_group))]


@dataclass(frozen=True)
class _RunSnapshot:
    """Plain-data readout of one run. Holds no reference to the throwaway group."""

    sentinels: dict[str, int]
    warnings: tuple[str, ...]
    probe_entries: dict[str, tuple[int, ...]]
    set_shapes: tuple[tuple[str, ...], ...]


def _sentinels(results: list[Any], columns: tuple[str, ...]) -> dict[str, int]:
    """Map each requested column to the sentinel reported by the frame carrying it."""
    found = {column: frame[column][0] for frame in results for column in columns if column in frame}
    missing = [column for column in columns if column not in found]
    assert not missing, f"no result frame carries {missing}: {results!r}"
    return found


def _fsp_records(caplog: pytest.LogCaptureFixture) -> tuple[tuple[int, str], ...]:
    """Level and message of every execution-plan record naming one of this module's features."""
    return tuple(
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.name == EP_LOGGER_NAME and any(name in record.getMessage() for name in ALL_FSP_NAMES)
    )


def _fsp_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    """WARNINGs the execution plan emitted about this module's feature names."""
    return tuple(message for level, message in _fsp_records(caplog) if level == logging.WARNING)


def _probe_entries(global_filter: GlobalFilter) -> dict[str, tuple[int, ...]]:
    """Per probed feature name, the sorted match counts of its probe entries."""
    entries: dict[str, list[int]] = {}
    # The key holds the feature group class: read the name only, never bind the class.
    for key, matched in global_filter.probes.items():
        entries.setdefault(str(key[1]), []).append(len(matched))
    return {name: tuple(sorted(counts)) for name, counts in entries.items()}


def _set_shapes(captured: list[tuple[Feature, ...]]) -> tuple[tuple[str, ...], ...]:
    """The served feature names of every planned FeatureSet, one sorted tuple per set."""
    served = (tuple(sorted(str(feature.name) for feature in features)) for features in captured)
    return tuple(sorted(served))


def _run(
    features: list[Feature | str],
    columns: tuple[str, ...],
    global_filter: GlobalFilter,
    caplog: pytest.LogCaptureFixture,
    declare_mode_key: bool = False,
) -> _RunSnapshot:
    """Run the features in one session and collect the readout as plain data.

    Everything referencing the throwaway group is dropped before returning, so a failing assert
    cannot pin it into a traceback and trip the no-leak fixture.
    """
    caplog.clear()
    captured: list[tuple[Feature, ...]] = []
    fg = _make_fg(captured, declare_mode_key)
    collector = PluginCollector.enabled_feature_groups({fg})

    with caplog.at_level(logging.WARNING, logger=EP_LOGGER_NAME):
        session = mloda.prepare(
            features,
            compute_frameworks=[PythonDictFramework],
            plugin_collector=collector,
            global_filter=global_filter,
        )
        results = session.run()

    assert session.global_filter is not None
    snapshot = _RunSnapshot(
        sentinels=_sentinels(results, columns),
        warnings=_fsp_warnings(caplog),
        probe_entries=_probe_entries(session.global_filter),
        set_shapes=_set_shapes(captured),
    )
    # Records carry args that can hold the throwaway class.
    caplog.clear()
    del fg, collector, results, captured, session
    return snapshot


def test_the_declining_feature_is_filtered_anyway(caplog: pytest.LogCaptureFixture) -> None:
    """The shared FeatureSet gets the filter, so the declining feature is filtered too."""
    snapshot = _run(_mode_pair(False), (FSP_DECLINE, FSP_ACCEPT), _filter_on_fsp(), caplog)

    assert snapshot.sentinels[FSP_ACCEPT] == 1, f"the accepting feature must get its one filter: {snapshot!r}"
    assert snapshot.sentinels[FSP_DECLINE] == 1, (
        f"the decline does not suppress the filter on the shared feature set: {snapshot!r}"
    )


def test_the_divergence_is_reported_as_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """One WARNING names the declining feature and the filter."""
    snapshot = _run(_mode_pair(False), (FSP_DECLINE, FSP_ACCEPT), _filter_on_fsp(), caplog)

    assert len(snapshot.warnings) == 1, f"exactly one WARNING must report the divergence, got: {snapshot.warnings}"
    message = snapshot.warnings[0]
    assert FSP_DECLINE in message, f"the warning must name the declining feature: {message}"
    assert FSP_FILTER in message, f"the warning must name the filter feature: {message}"


def test_every_probe_is_recorded_including_the_empty_one(caplog: pytest.LogCaptureFixture) -> None:
    """Empty probe results are recorded too, not just the matches."""
    snapshot = _run(_mode_pair(False), (FSP_DECLINE, FSP_ACCEPT), _filter_on_fsp(), caplog)

    assert snapshot.probe_entries.get(FSP_DECLINE) == (0,), (
        f"the declining probe must be recorded as empty: {snapshot!r}"
    )
    assert snapshot.probe_entries.get(FSP_ACCEPT) == (1,), f"the accepting probe must record its filter: {snapshot!r}"


@pytest.mark.parametrize("declare_mode_key", [False, True], ids=["undeclared", "declared"])
def test_two_features_of_one_name_with_differing_context_are_rejected(
    caplog: pytest.LogCaptureFixture, declare_mode_key: bool
) -> None:
    """One name requested with two context modes is rejected, declared key or not."""
    same_name: list[Feature | str] = [Feature(FSP_SAME, _options("a")), Feature(FSP_SAME, _options("b"))]
    with pytest.raises(ValueError, match=rf"{FSP_SAME}.*{FSP_MODE_KEY}"):
        _run(same_name, (FSP_SAME,), _filter_on_fsp(), caplog, declare_mode_key=declare_mode_key)


def _cross_run_warnings(caplog: pytest.LogCaptureFixture) -> tuple[tuple[str, ...], tuple[str, ...], int, int]:
    """Two runs of one name over a reused GlobalFilter: run 1 accepts, run 2 declines.

    Returns both runs' divergence warnings and the match counts of each plan's own filter copy.
    """
    caplog.clear()
    fg = _make_fg()
    collector = PluginCollector.enabled_feature_groups({fg})
    global_filter = _filter_on_fsp()

    with caplog.at_level(logging.WARNING, logger=EP_LOGGER_NAME):
        first_session = mloda.prepare(
            [Feature(FSP_SAME, _options("b"))],
            compute_frameworks=[PythonDictFramework],
            plugin_collector=collector,
            global_filter=global_filter,
        )
        first_session.run()
        first = _fsp_warnings(caplog)
        caplog.clear()
        second_session = mloda.prepare(
            [Feature(FSP_SAME, _options("a"))],
            compute_frameworks=[PythonDictFramework],
            plugin_collector=collector,
            global_filter=global_filter,
        )
        second_session.run()
        second = _fsp_warnings(caplog)

    assert first_session.global_filter is not None
    assert second_session.global_filter is not None
    first_matches = len(first_session.global_filter.matched_filter_uuids)
    second_matches = len(second_session.global_filter.matched_filter_uuids)
    caplog.clear()
    del fg, collector, global_filter, first_session, second_session
    return first, second, first_matches, second_matches


def test_a_reused_filter_gives_a_later_decline_its_own_fresh_match_state(caplog: pytest.LogCaptureFixture) -> None:
    """Each plan copies the filter: the later decline attaches no stale filter, so no divergence is reported."""
    first, second, first_matches, second_matches = _cross_run_warnings(caplog)

    assert first == (), f"the accepting run must not warn: {first}"
    assert first_matches == 1, f"the accepting plan must record its match: {first_matches}"
    assert second_matches == 0, f"the declining plan must not inherit the earlier match: {second_matches}"
    assert second == (), f"nothing stale is attached to the declining run, so it must not warn: {second}"


def test_a_filterless_run_records_no_probes(caplog: pytest.LogCaptureFixture) -> None:
    """An empty GlobalFilter has nothing to probe, so the ledger stays empty."""
    snapshot = _run(_mode_pair(False), (FSP_DECLINE, FSP_ACCEPT), GlobalFilter(), caplog)

    assert snapshot.sentinels == {FSP_DECLINE: -1, FSP_ACCEPT: -1}, f"no filter can be delivered: {snapshot!r}"
    assert snapshot.probe_entries == {}, f"a run without filters must record no probe: {snapshot.probe_entries}"


def _repeated_report_levels(caplog: pytest.LogCaptureFixture) -> tuple[tuple[int, str], ...]:
    """Divergence reports for one feature planned into two feature sets.

    A genuine two-FeatureSet plan is not reachable within the timeout, so one real run populates the
    GlobalFilter and the plan step is then replayed twice over the diverging set.
    """
    caplog.clear()
    captured: list[tuple[Feature, ...]] = []
    fg = _make_fg(captured)
    collector = PluginCollector.enabled_feature_groups({fg})
    global_filter = _filter_on_fsp()

    with caplog.at_level(logging.DEBUG, logger=EP_LOGGER_NAME):
        session = mloda.prepare(
            _mode_pair(False),
            compute_frameworks=[PythonDictFramework],
            plugin_collector=collector,
            global_filter=global_filter,
        )
        session.run()
        assert session.global_filter is not None

        diverging = [features for features in captured if any(str(feature.name) == FSP_DECLINE for feature in features)]
        assert len(diverging) == 1, f"the run must plan exactly one set holding the declining feature: {diverging!r}"

        plan = ExecutionPlan(global_filter=session.global_filter)
        caplog.clear()
        plan.add_single_filters_to_feature_set(fg, FeatureSet(diverging[0]))
        plan.add_single_filters_to_feature_set(fg, FeatureSet(diverging[0]))
        records = _fsp_records(caplog)

    caplog.clear()
    del fg, collector, global_filter, session, captured, diverging, plan
    return records


def test_the_divergence_report_does_not_repeat(caplog: pytest.LogCaptureFixture) -> None:
    """The same divergence warns once, then drops to DEBUG."""
    records = _repeated_report_levels(caplog)

    levels = tuple(level for level, _ in records)
    assert levels == (logging.WARNING, logging.DEBUG), f"first report WARNING, repeat DEBUG, got: {records}"


def test_a_group_option_splits_the_sets_and_spares_the_declining_feature(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """As a group option the mode splits the feature sets, so only one is filtered."""
    snapshot = _run(_mode_pair(True), (FSP_DECLINE, FSP_ACCEPT), _filter_on_fsp(), caplog)

    assert snapshot.sentinels[FSP_ACCEPT] == 1, f"the accepting feature set must get its one filter: {snapshot!r}"
    assert snapshot.sentinels[FSP_DECLINE] == 0, (
        f"the declining feature set must get an empty filter set, not the filter: {snapshot!r}"
    )
    assert len(snapshot.set_shapes) == 2, f"the group option must split the sets: {snapshot.set_shapes}"
    assert snapshot.warnings == (), f"a single-feature set cannot diverge from itself: {snapshot.warnings}"


def test_the_uniform_case_warns_about_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """Two names with identical options share one set and both match, so nothing is reported."""
    uniform: list[Feature | str] = [Feature(FSP_UNIFORM_A, _options("b")), Feature(FSP_UNIFORM_B, _options("b"))]
    snapshot = _run(uniform, (FSP_UNIFORM_A, FSP_UNIFORM_B), _filter_on_fsp(), caplog)

    assert len(snapshot.set_shapes) == 1, f"both names must share one feature set: {snapshot.set_shapes}"
    assert snapshot.sentinels == {FSP_UNIFORM_A: 1, FSP_UNIFORM_B: 1}, (
        f"both features of the uniform set must get the one filter: {snapshot!r}"
    )
    assert snapshot.warnings == (), f"a uniform feature set must not warn: {snapshot.warnings}"


# End-to-end scope pin through engine._add_filter_feature: real rows, one filter scoped to one of two groups.
FSP_SCOPED_TARGET = "fsp_scoped_target_feat"  # served by the scope-named group; its rows get filtered
FSP_OTHER_TARGET = "fsp_other_target_feat"  # served by the sibling group; its rows must stay complete
FSP_SHARED_FILTER = "fsp_shared_filter_feat"  # both groups can serve the filter feature, only the scope decides
FSP_SCOPED_CLASS_NAME = "FspScopedTargetFG"

FSP_ALL_ROWS = [10, 20, 30]
FSP_KEPT_ROWS = [10, 30]
FSP_FILTER_ROWS = [1, 0, 1]  # equal(value=1) keeps rows 0 and 2


def _target_rows(features: FeatureSet) -> dict[str, list[int]]:
    """Fixed rows per served feature; the shared filter column decides which rows survive."""
    rows = {FSP_SCOPED_TARGET: FSP_ALL_ROWS, FSP_OTHER_TARGET: FSP_ALL_ROWS, FSP_SHARED_FILTER: FSP_FILTER_ROWS}
    return {str(feature.name): list(rows[str(feature.name)]) for feature in features.features}


def _make_scoped_target_pair() -> tuple[type[FeatureGroup], type[FeatureGroup]]:
    """Two throwaway root groups: each serves its own target and can serve the shared filter feature."""

    class FspScopedTargetFG(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {FSP_SCOPED_TARGET, FSP_SHARED_FILTER}

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            return _target_rows(features)

    class FspOtherTargetFG(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {FSP_OTHER_TARGET, FSP_SHARED_FILTER}

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            return _target_rows(features)

    return FspScopedTargetFG, FspOtherTargetFG


def _drive_scoped_filter_run() -> dict[str, list[int]]:
    """Run both targets with one filter string-scoped to the first group; plain column data comes back."""
    fg_scoped, fg_other = _make_scoped_target_pair()
    collector = PluginCollector.enabled_feature_groups({fg_scoped, fg_other})
    global_filter = GlobalFilter()
    global_filter.add_filter(
        Feature(FSP_SHARED_FILTER, feature_group=FSP_SCOPED_CLASS_NAME), FilterType.EQUAL, {"value": 1}
    )
    requested: list[Feature | str] = [FSP_SCOPED_TARGET, FSP_OTHER_TARGET]

    results = mloda.run_all(
        requested,
        compute_frameworks=[PythonDictFramework],
        plugin_collector=collector,
        global_filter=global_filter,
    )

    columns = {
        column: list(frame[column])
        for frame in results
        for column in (FSP_SCOPED_TARGET, FSP_OTHER_TARGET)
        if column in frame
    }
    del fg_scoped, fg_other, collector, global_filter, results
    return columns


def test_a_scoped_filter_filters_only_the_scope_named_groups_output() -> None:
    """Through the public API: the scoped group's rows are eliminated, the sibling group's rows stay complete."""
    columns = _drive_scoped_filter_run()

    assert set(columns) == {FSP_SCOPED_TARGET, FSP_OTHER_TARGET}, f"both targets must come back: {columns}"
    assert columns[FSP_SCOPED_TARGET] == FSP_KEPT_ROWS, (
        f"the group inside the scope must have its rows filtered: {columns}"
    )
    assert columns[FSP_OTHER_TARGET] == FSP_ALL_ROWS, f"the group outside the scope must keep every row: {columns}"


# A filter feature pinned to a framework, attached to two FeatureSets: the shared SingleFilter is frozen twice.
FSP_PIN_FILTER = "fsp_pin_filter_feat"
FSP_PIN_X = "fsp_pin_x_feat"
FSP_PIN_Y = "fsp_pin_y_feat"
FSP_PIN_KEY = "fsp_pin_split"


def _make_pin_fg() -> type[FeatureGroup]:
    """A throwaway root group that accepts the filter feature for every probing feature."""

    class FspPinFG(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {FSP_PIN_X, FSP_PIN_Y, FSP_PIN_FILTER}

        @classmethod
        def final_filters(cls) -> bool:
            return False

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            return _sentinel(features)

    return FspPinFG


def test_a_pinned_filter_feature_attached_to_two_feature_sets_still_prepares() -> None:
    fg = _make_pin_fg()
    collector = PluginCollector.enabled_feature_groups({fg})
    global_filter = GlobalFilter()
    global_filter.add_filter(
        Feature(name=FSP_PIN_FILTER, compute_framework="PythonDictFramework"), FilterType.EQUAL, {"value": 1}
    )

    session = mloda.prepare(
        [
            Feature(FSP_PIN_X, Options(group={FSP_PIN_KEY: "x"})),
            Feature(FSP_PIN_Y, Options(group={FSP_PIN_KEY: "y"})),
        ],
        compute_frameworks=[PythonDictFramework],
        plugin_collector=collector,
        global_filter=global_filter,
    )
    results = session.run()

    assert _sentinels(list(results), (FSP_PIN_X, FSP_PIN_Y)) == {FSP_PIN_X: 1, FSP_PIN_Y: 1}
    del fg, collector, global_filter, session, results


# A group whose features read different sources runs one call per source set, each with its own filter column.
FSP_KEEP = "fsp_keep_feat"  # the filter column, computed by the split group itself
FSP_OUT_A = "fsp_out_a_feat"
FSP_OUT_B = "fsp_out_b_feat"
FSP_OUT_AB = "fsp_out_ab_feat"
_FSP_SPLIT_INPUTS = {
    FSP_OUT_A: ("fsp_a_val",),
    FSP_OUT_B: ("fsp_b_val",),
    FSP_OUT_AB: ("fsp_a_val", "fsp_b_val", "fsp_b_flag"),
}


class FspSplitSourceA(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fsp_a_id", "fsp_a_val"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"fsp_a_id": [1, 2, 3, 4], "fsp_a_val": [1, 2, 3, 4]}


class FspSplitSourceB(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fsp_b_id", "fsp_b_val", "fsp_b_flag"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"fsp_b_id": [1, 2, 3, 5], "fsp_b_val": [10, 20, 30, 50], "fsp_b_flag": [1, 1, 0, 1]}


class FspSplitFG(FeatureGroup):
    """The filter column reads keep_inputs; without any it drops the values 2 and 30 of the frame it is on.

    Inputs of a filter column are read only when the column is requested too.
    """

    keep_inputs: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {*_FSP_SPLIT_INPUTS, FSP_KEEP}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        columns = self.keep_inputs if str(feature_name) == FSP_KEEP else _FSP_SPLIT_INPUTS[str(feature_name)]
        return {Feature(column) for column in columns} or None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        columns = {}
        for name in (str(name) for name in features.get_all_names()):
            if name == FSP_KEEP and cls.keep_inputs:
                columns[name] = data[cls.keep_inputs[0]]
            elif name == FSP_KEEP:
                source = data["fsp_a_val"] if "fsp_a_val" in data.columns else data["fsp_b_val"]
                columns[name] = (~source.isin([2, 30])).astype(int)
            else:
                columns[name] = data[_FSP_SPLIT_INPUTS[name][0]]
                if name == FSP_OUT_AB:
                    columns[name] = columns[name] + data["fsp_b_val"]
        return data.assign(**columns)


def _run_split_filtered(
    names: list[str],
    links: set[Link] | None = None,
    request_type: DataType | None = None,
    filter_type: DataType | None = None,
) -> dict[str, list[int]]:
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature(FSP_KEEP, data_type=filter_type), FilterType.EQUAL, {"value": 1})

    results = mloda.run_all(
        [Feature(name, data_type=request_type) for name in names],
        links=links,
        compute_frameworks=[PandasDataFrame],
        plugin_collector=PluginCollector.enabled_feature_groups({FspSplitSourceA, FspSplitSourceB, FspSplitFG}),
        global_filter=global_filter,
    )
    return {name: sorted(frame[name].tolist()) for frame in results for name in names if name in frame.columns}


def _fsp_split_link() -> set[Link]:
    return {Link.inner(JoinSpec(FspSplitSourceA, "fsp_a_id"), JoinSpec(FspSplitSourceB, "fsp_b_id"))}


@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
@pytest.mark.parametrize(
    "request_type, filter_type",
    [(None, None), (DataType.INT64, DataType.DOUBLE)],
    ids=["untyped", "filter_of_another_type"],
)
def test_each_call_of_a_split_group_filters_by_its_own_filter_column(
    reverse: bool, request_type: DataType | None, filter_type: DataType | None
) -> None:
    names = [FSP_OUT_A, FSP_OUT_B]

    values = _run_split_filtered(names[::-1] if reverse else names, request_type=request_type, filter_type=filter_type)

    assert values == {FSP_OUT_A: [1, 3, 4], FSP_OUT_B: [10, 20, 50]}


@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
def test_a_feature_that_cannot_make_the_filter_column_runs_with_one_that_can(
    monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    monkeypatch.setattr(FspSplitFG, "keep_inputs", ("fsp_b_flag",))
    names = [FSP_OUT_A, FSP_OUT_AB, FSP_KEEP]

    values = _run_split_filtered(names[::-1] if reverse else names, _fsp_split_link())

    # The join holds the ids 1, 2, 3 and the flag drops id 3; alone, the column keeps the ids 1, 2, 5 of its source.
    assert values == {FSP_OUT_A: [1, 2], FSP_OUT_AB: [11, 22], FSP_KEEP: [1, 1, 1]}


def test_a_filter_column_that_no_call_of_the_feature_can_make_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(FspSplitFG, "keep_inputs", ("fsp_b_flag",))

    with pytest.raises(ValueError) as exc_info:
        _run_split_filtered([FSP_OUT_A, FSP_OUT_B, FSP_KEEP], _fsp_split_link())

    message = str(exc_info.value)
    for fragment in ["FspSplitFG", FSP_OUT_A, FSP_KEEP, "global filter"]:
        assert fragment in message


@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
def test_a_split_group_whose_requested_member_holds_the_filter_column_leaves_no_call_unfiltered(
    monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    monkeypatch.setattr(FspSplitFG, "keep_inputs", ("fsp_a_val",))
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature(FSP_KEEP), FilterType.EQUAL, {"value": 1})
    requests = [
        Feature(FSP_OUT_A, data_type=DataType.DOUBLE),
        Feature(FSP_KEEP, data_type=DataType.INT64),
        Feature(FSP_OUT_B, data_type=DataType.INT64),
    ]

    # The call of FSP_OUT_B reads the other source, so it cannot make the column and is refused.
    with pytest.raises(ValueError) as exc_info:
        mloda.run_all(
            requests[::-1] if reverse else requests,
            links=_fsp_split_link(),
            compute_frameworks=[PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups({FspSplitSourceA, FspSplitSourceB, FspSplitFG}),
            global_filter=global_filter,
        )

    message = str(exc_info.value)
    for fragment in ["FspSplitFG", FSP_OUT_B, FSP_KEEP, "global filter"]:
        assert fragment in message


FSP_PART_A = "fsp_part_a_feat"
FSP_PART_B = "fsp_part_b_feat"
_FSP_PART_INPUTS = {FSP_PART_A: "fsp_a_val", FSP_PART_B: "fsp_b_val"}


class FspSplitPartsFG(FeatureGroup):
    """Split group with a "flag" part per feature."""

    OUTPUT_PARTS = ("flag",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_FSP_PART_INPUTS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(_FSP_PART_INPUTS[str(feature_name)])}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        columns = {}
        # A filter column handed to the other call is made from that call's source.
        source = data["fsp_a_val"] if "fsp_a_val" in data.columns else data["fsp_b_val"]
        for name in (str(name) for name in features.get_all_names()):
            base = name.split("~")[0]
            columns[base] = source
            columns[f"{base}~flag"] = (~source.isin([2, 30])).astype(int)
        return data.assign(**columns)


@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
def test_a_split_group_filtered_on_a_part_of_one_feature_filters_that_features_call(reverse: bool) -> None:
    names = [FSP_PART_A, FSP_PART_B]
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature(f"{FSP_PART_A}~flag"), FilterType.EQUAL, {"value": 1})

    results = mloda.run_all(
        [Feature(name, data_type=DataType.INT64) for name in (names[::-1] if reverse else names)],
        compute_frameworks=[PandasDataFrame],
        plugin_collector=PluginCollector.enabled_feature_groups({FspSplitSourceA, FspSplitSourceB, FspSplitPartsFG}),
        global_filter=global_filter,
    )

    values = {name: frame[name].tolist() for frame in results for name in names if name in frame.columns}
    assert values == {FSP_PART_A: [1, 3, 4], FSP_PART_B: [10, 20, 50]}


FSP_COPY_A = "fsp_copy_a_feat"
FSP_COPY_B = "fsp_copy_b_feat"
FSP_COPY_KEEP = "fsp_copy_keep_feat"  # the filter column
_FSP_COPY_INPUTS = {FSP_COPY_A: "fsp_a_val", FSP_COPY_B: "fsp_b_val"}


class FspSplitCopyFG(FeatureGroup):
    """Split group with parts "x" and "y"; the filter column drops the values 2 and 30 of its call's source."""

    OUTPUT_PARTS = ("x", "y")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {*_FSP_COPY_INPUTS, FSP_COPY_KEEP}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        column = _FSP_COPY_INPUTS.get(str(feature_name))
        return None if column is None else {Feature(column)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        columns = {}
        for feature in features.features:
            name = str(feature.name)
            if name == FSP_COPY_KEEP:
                source = data["fsp_a_val"] if "fsp_a_val" in data.columns else data["fsp_b_val"]
                columns[name] = (~source.isin([2, 30])).astype(int)
                continue
            value = data[_FSP_COPY_INPUTS[name]]
            if not feature.parts_only:
                columns[name] = value
            for part in feature.requested_parts:
                columns[f"{name}~{part}"] = value
        return data.assign(**columns)


@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
@pytest.mark.parametrize("filter_type", [None, DataType.DOUBLE], ids=["untyped_filter", "typed_filter"])
def test_a_typed_group_that_gets_the_filter_column_and_splits_by_sources_filters_every_call(
    filter_type: DataType | None, reverse: bool
) -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature(FSP_COPY_KEEP, data_type=filter_type), FilterType.EQUAL, {"value": 1})
    requests = [
        Feature(f"{FSP_COPY_A}~x", data_type=DataType.DOUBLE),
        Feature(f"{FSP_COPY_A}~y", data_type=DataType.INT64),
        Feature(FSP_COPY_B, data_type=DataType.INT64),
    ]

    results = mloda.run_all(
        requests[::-1] if reverse else requests,
        compute_frameworks=[PandasDataFrame],
        plugin_collector=PluginCollector.enabled_feature_groups({FspSplitSourceA, FspSplitSourceB, FspSplitCopyFG}),
        global_filter=global_filter,
    )

    names = [f"{FSP_COPY_A}~x", f"{FSP_COPY_A}~y", FSP_COPY_B]
    values = {name: frame[name].tolist() for frame in results for name in names if name in frame.columns}
    assert values == {names[0]: [1, 3, 4], names[1]: [1, 3, 4], names[2]: [10, 20, 50]}


FSP_TARGET = "fsp_target_feat"
FSP_FLAGGED = "fsp_flagged_feat"  # the filter column, also requested
_FSP_FLAG_INPUTS = {FSP_TARGET: "fsp_flag_src", FSP_FLAGGED: "fsp_flag"}


class FspFlagSource(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_FSP_FLAG_INPUTS.values())

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        columns = {"fsp_flag_src": [1, 2, 3], "fsp_flag": [1, 0, 1]}
        # Only the requested columns, so an input that is never read is missing from the frame.
        return {name: columns[name] for name in features.get_all_names()}


class FspFlaggedFG(FeatureGroup):
    """Each feature copies its own source column."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_FSP_FLAG_INPUTS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(_FSP_FLAG_INPUTS[str(feature_name)])}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = [str(name) for name in features.get_all_names()]
        return data.assign(**{name: data[_FSP_FLAG_INPUTS[name]] for name in names})


@pytest.mark.parametrize("reverse", [False, True], ids=["target_first", "filter_column_first"])
def test_a_filter_column_that_is_also_requested_gives_the_same_values_in_both_orders(reverse: bool) -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature(FSP_FLAGGED), FilterType.EQUAL, {"value": 1})
    names = [FSP_TARGET, FSP_FLAGGED]

    results = mloda.run_all(
        [Feature(name) for name in (names[::-1] if reverse else names)],
        compute_frameworks=[PandasDataFrame],
        plugin_collector=PluginCollector.enabled_feature_groups({FspFlagSource, FspFlaggedFG}),
        global_filter=global_filter,
    )

    values = {name: frame[name].tolist() for frame in results for name in names if name in frame.columns}
    assert values == {FSP_TARGET: [1, 3], FSP_FLAGGED: [1, 1]}
