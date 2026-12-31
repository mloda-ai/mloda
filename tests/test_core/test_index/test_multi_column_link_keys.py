"""A multi-column link key, and an as-of time column, must be asked for even when the consumer does not name them.

Sources here return only the requested columns, so a column the planner never asks for is missing at join time.
"""

from __future__ import annotations

from typing import Any

from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import Feature, FeatureName, Index, JoinSpec, Link, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (  # noqa: F401
    PythonDictFramework,
)
from tests.helpers.frame_records import records_from_frame


_LEFT_KEYS: dict[str, list[Any]] = {"mclk_ca": [1, 2], "mclk_cb": [10, 20], "mclk_lv": ["L1", "L2"]}
_RIGHT_KEYS: dict[str, list[Any]] = {"mclk_ca": [1, 2], "mclk_cb": [10, 20], "mclk_rv": ["R1", "R2"]}
_LEFT_RAW: dict[str, list[Any]] = {"mclk_lca": [1, 2], "mclk_lcb": [1, 11], "mclk_llv": ["L1", "L2"]}
_RIGHT_RAW: dict[str, list[Any]] = {"mclk_rca": [1, 2], "mclk_rcb": [19, 29], "mclk_rrv": ["R1", "R2"]}
_ASOF_LEFT: dict[str, list[Any]] = {"mclk_k": [1, 1], "mclk_lt": [10, 20], "mclk_lv": ["L1", "L2"]}
_ASOF_RIGHT: dict[str, list[Any]] = {"mclk_k": [1, 1], "mclk_rt": [5, 18], "mclk_rv": ["R1", "R2"]}
_ASOF_KEY_LEFT: dict[str, list[Any]] = {"mclk_bk": [1, 1], "mclk_blt": [10, 20]}
_ASOF_KEY_RIGHT: dict[str, list[Any]] = {"mclk_brk": [1, 1], "mclk_brt": [5, 18]}


def _requested(table: dict[str, list[Any]], features: FeatureSet) -> dict[str, list[Any]]:
    names = {str(name) for name in features.get_all_names()}
    return {column: list(values) for column, values in table.items() if column in names}


def _run(feature: str, groups: set[type[FeatureGroup]], link: Link) -> list[dict[str, Any]]:
    result = mloda.run_all(
        [Feature(feature)],
        links={link},
        compute_frameworks=["PythonDictFramework"],
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
    )
    assert len(result) == 1
    return records_from_frame(result[0])


class MclkLeftSource(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_LEFT_KEYS)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _requested(_LEFT_KEYS, features)


class MclkRightSource(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_RIGHT_KEYS)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _requested(_RIGHT_KEYS, features)


class MclkIndexedLeftSource(MclkLeftSource):
    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("mclk_ca", "mclk_cb"))]


class MclkIndexedRightSource(MclkRightSource):
    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("mclk_ca", "mclk_cb"))]


class MclkJoin(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("mclk_lv"), Feature("mclk_rv")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        rows = records_from_frame(data)
        return {"MclkJoin": [f"{row['mclk_lv']}|{row['mclk_rv']}" for row in rows]}


class MclkIndexedJoin(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("mclk_lv"), Feature("mclk_rv")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        rows = records_from_frame(data)
        return {"MclkIndexedJoin": [f"{row['mclk_lv']}|{row['mclk_rv']}" for row in rows]}


class MclkSingleLeft(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"mclk_ca", "mclk_lv"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _requested({"mclk_ca": [1, 2], "mclk_lv": ["L1", "L2"]}, features)


class MclkSingleRight(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"mclk_ca", "mclk_rv"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _requested({"mclk_ca": [1, 2], "mclk_rv": ["R1", "R2"]}, features)


class MclkSingleJoin(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("mclk_lv"), Feature("mclk_rv")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        rows = records_from_frame(data)
        return {"MclkSingleJoin": [f"{row['mclk_lv']}|{row['mclk_rv']}" for row in rows]}


class MclkWholeLeft(DataCreatorFeatureGroup):
    """Returns the whole table, so an unrequested raw key column still reaches the computing group."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_LEFT_RAW)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {column: list(values) for column, values in _LEFT_RAW.items()}


class MclkWholeRight(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_RIGHT_RAW)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {column: list(values) for column, values in _RIGHT_RAW.items()}


def _computed_side(
    data: Any,
    features: FeatureSet,
    raw_ca: str,
    raw_cb: str,
    raw_value: str,
    value_column: str,
    computed_cb: Any,
) -> dict[str, list[Any]]:
    """Emit join keys; a key the planner never asks for stays the raw source value."""
    requested = {str(name) for name in features.get_all_names()}
    rows = records_from_frame(data)
    raw_cb_values = [row[raw_cb] for row in rows]
    return {
        "mclk_ca": [row[raw_ca] for row in rows],
        "mclk_cb": [computed_cb(value) for value in raw_cb_values] if "mclk_cb" in requested else raw_cb_values,
        value_column: [row[raw_value] for row in rows],
    }


class MclkComputedLeft(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"mclk_ca", "mclk_cb", "mclk_lv"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("mclk_lca"), Feature("mclk_lcb"), Feature("mclk_llv")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _computed_side(data, features, "mclk_lca", "mclk_lcb", "mclk_llv", "mclk_lv", lambda value: value + 9)


class MclkComputedRight(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"mclk_ca", "mclk_cb", "mclk_rv"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("mclk_rca"), Feature("mclk_rcb"), Feature("mclk_rrv")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _computed_side(data, features, "mclk_rca", "mclk_rcb", "mclk_rrv", "mclk_rv", lambda value: value - 9)


class MclkComputedJoin(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("mclk_lv"), Feature("mclk_rv")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        rows = records_from_frame(data)
        return {"MclkComputedJoin": [f"{row['mclk_lv']}|{row['mclk_rv']}" for row in rows]}


class MclkAsofLeft(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_ASOF_LEFT)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _requested(_ASOF_LEFT, features)


class MclkAsofRight(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_ASOF_RIGHT)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _requested(_ASOF_RIGHT, features)


class MclkAsofJoin(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("mclk_lv"), Feature("mclk_rv")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        rows = records_from_frame(data)
        return {"MclkAsofJoin": [f"{row['mclk_lv']}|{row['mclk_rv']}" for row in rows]}


def test_multi_column_key_is_requested_when_the_source_returns_only_asked_columns() -> None:
    link = Link.inner(
        JoinSpec(MclkLeftSource, ("mclk_ca", "mclk_cb")),
        JoinSpec(MclkRightSource, ("mclk_ca", "mclk_cb")),
    )
    rows = _run("MclkJoin", {MclkLeftSource, MclkRightSource, MclkJoin}, link)
    assert sorted(row["MclkJoin"] for row in rows) == ["L1|R1", "L2|R2"]


def test_multi_column_key_is_requested_for_a_group_that_declares_index_columns() -> None:
    link = Link.inner(
        JoinSpec(MclkIndexedLeftSource, ("mclk_ca", "mclk_cb")),
        JoinSpec(MclkIndexedRightSource, ("mclk_ca", "mclk_cb")),
    )
    rows = _run(
        "MclkIndexedJoin",
        {MclkIndexedLeftSource, MclkIndexedRightSource, MclkIndexedJoin},
        link,
    )
    assert sorted(row["MclkIndexedJoin"] for row in rows) == ["L1|R1", "L2|R2"]


def test_single_column_key_still_joins_when_the_source_returns_only_asked_columns() -> None:
    link = Link.inner(JoinSpec(MclkSingleLeft, "mclk_ca"), JoinSpec(MclkSingleRight, "mclk_ca"))
    rows = _run("MclkSingleJoin", {MclkSingleLeft, MclkSingleRight, MclkSingleJoin}, link)
    assert sorted(row["MclkSingleJoin"] for row in rows) == ["L1|R1", "L2|R2"]


def test_both_computed_key_columns_are_planned_when_the_source_returns_the_whole_table() -> None:
    link = Link.inner(
        JoinSpec(MclkComputedLeft, ("mclk_ca", "mclk_cb")),
        JoinSpec(MclkComputedRight, ("mclk_ca", "mclk_cb")),
    )
    rows = _run(
        "MclkComputedJoin",
        {MclkWholeLeft, MclkWholeRight, MclkComputedLeft, MclkComputedRight, MclkComputedJoin},
        link,
    )
    assert sorted(row["MclkComputedJoin"] for row in rows) == ["L1|R1", "L2|R2"]


class MclkAsofKeyLeft(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_ASOF_KEY_LEFT)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _requested(_ASOF_KEY_LEFT, features)


class MclkAsofKeyRight(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_ASOF_KEY_RIGHT)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _requested(_ASOF_KEY_RIGHT, features)


class MclkAsofKeyJoin(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("mclk_bk"), Feature("mclk_brk")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        rows = records_from_frame(data)
        return {"MclkAsofKeyJoin": [f"{row['mclk_blt']}|{row['mclk_brt']}" for row in rows]}


def test_asof_time_columns_are_requested_when_the_source_returns_only_asked_columns() -> None:
    link = Link.asof(
        JoinSpec(MclkAsofLeft, "mclk_k"),
        JoinSpec(MclkAsofRight, "mclk_k"),
        left_time_column="mclk_lt",
        right_time_column="mclk_rt",
        direction="backward",
    )
    rows = _run("MclkAsofJoin", {MclkAsofLeft, MclkAsofRight, MclkAsofJoin}, link)
    assert sorted(row["MclkAsofJoin"] for row in rows) == ["L1|R1", "L2|R2"]


def test_asof_time_column_is_requested_when_the_side_feature_is_the_by_key() -> None:
    link = Link.asof(
        JoinSpec(MclkAsofKeyLeft, "mclk_bk"),
        JoinSpec(MclkAsofKeyRight, "mclk_brk"),
        left_time_column="mclk_blt",
        right_time_column="mclk_brt",
        direction="backward",
    )
    rows = _run(
        "MclkAsofKeyJoin",
        {MclkAsofKeyLeft, MclkAsofKeyRight, MclkAsofKeyJoin},
        link,
    )
    assert sorted(row["MclkAsofKeyJoin"] for row in rows) == ["10|5", "20|18"]
