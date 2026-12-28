"""End-to-end integration coverage for ``Link.star`` through the real mloda engine.

These tests build a genuine star topology (one hub feature group plus multiple
spoke feature groups, all sharing a single ``"row_id"`` index column) and run the
result through ``mloda.run_all`` on the pandas compute framework. Unlike the unit
tests for ``Link.star`` (which only inspect the returned ``Link`` set), these
exercise the joins the engine actually performs and assert on concrete joined
cell values.
"""

import re
from typing import Any, ClassVar

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.provider import ComputeFramework, FeatureGroup, FeatureSet, DataCreatorFeatureGroup
from mloda.user import (
    Feature,
    FeatureName,
    Index,
    Link,
    JoinSpec,
    JoinType,
    Options,
    ParallelizationMode,
    PluginCollector,
    mloda,
)

import mloda_plugins.compute_framework.base_implementations.pandas.pandas_pyarrow_transformer  # noqa: F401
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame  # noqa: F401
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable


# === Fully-matching star topology (all FGs expose row_id [1, 2, 3]) ===


class StarHubFG(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"row_id", "hub_value"}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("row_id",))]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"row_id": [1, 2, 3], "hub_value": ["h1", "h2", "h3"]}


class StarSpokeAFG(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"row_id", "spoke_a_value"}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("row_id",))]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"row_id": [1, 2, 3], "spoke_a_value": [10, 20, 30]}


class StarSpokeBFG(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"row_id", "spoke_b_value"}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("row_id",))]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"row_id": [1, 2, 3], "spoke_b_value": ["x", "y", "z"]}


class StarConsumerFG(FeatureGroup):
    """Downstream consumer that combines the hub column with both spoke columns.

    Requesting all three features forces the engine to materialise the star join
    before this group runs, so the merged frame is what ``calculate_feature`` sees.
    """

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(name="hub_value"),
            Feature(name="spoke_a_value"),
            Feature(name="spoke_b_value"),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data[cls.get_class_name()] = (
            data["hub_value"] + "|" + data["spoke_a_value"].astype(str) + "|" + data["spoke_b_value"]
        )
        return data


# === Partial star topology (spoke B is missing row_id 3) to observe LEFT vs INNER ===


class StarLeftHubFG(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"row_id", "left_hub_value"}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("row_id",))]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"row_id": [1, 2, 3], "left_hub_value": ["h1", "h2", "h3"]}


class StarLeftSpokeAFG(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"row_id", "left_spoke_a_value"}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("row_id",))]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"row_id": [1, 2, 3], "left_spoke_a_value": [10, 20, 30]}


class StarLeftSpokeBFG(DataCreatorFeatureGroup):
    """Spoke B is intentionally missing row_id 3 so INNER drops it and LEFT keeps it."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"row_id", "left_spoke_b_value"}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("row_id",))]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"row_id": [1, 2], "left_spoke_b_value": ["x", "y"]}


class StarLeftConsumerFG(FeatureGroup):
    """Consumer for the partial topology.

    It requests all three features (so both spoke joins run) but only combines the
    always-present hub and spoke-A columns, avoiding NaN concatenation on the row
    that spoke B does not supply.
    """

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(name="left_hub_value"),
            Feature(name="left_spoke_a_value"),
            Feature(name="left_spoke_b_value"),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data[cls.get_class_name()] = data["left_hub_value"] + "|" + data["left_spoke_a_value"].astype(str)
        return data


# === Outer star topology (spoke has a row_id the hub lacks) to observe OUTER vs INNER ===


class StarOuterHubFG(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"row_id", "outer_hub_value"}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("row_id",))]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"row_id": [1, 2, 3], "outer_hub_value": ["h1", "h2", "h3"]}


class StarOuterSpokeAFG(DataCreatorFeatureGroup):
    """Spoke carries row_id 4 (which the hub lacks) and lacks row_id 1 (which the hub has)."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"row_id", "outer_spoke_a_value"}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("row_id",))]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"row_id": [2, 3, 4], "outer_spoke_a_value": [20, 30, 40]}


class StarOuterConsumerFG(FeatureGroup):
    """Consumer for the outer topology.

    It requests both features (so the join runs) but only passes the join key
    ``row_id`` through, so no possibly-null column is string-concatenated.
    """

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(name="outer_hub_value"),
            Feature(name="outer_spoke_a_value"),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data[cls.get_class_name()] = data["row_id"]
        return data


class TestLinkStarIntegration:
    def test_default_inner_star_end_to_end(self, flight_server: Any) -> None:
        """Default inner ``Link.star`` produces a 3-row merged frame with exact combined values."""
        links = Link.star(StarHubFG, StarSpokeAFG, StarSpokeBFG, index_column="row_id")

        result = mloda.run_all(
            [Feature(name=StarConsumerFG.get_class_name())],
            links=links,
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {StarHubFG, StarSpokeAFG, StarSpokeBFG, StarConsumerFG}
            ),
            flight_server=flight_server,
        )

        assert len(result) == 1
        res = result[0]
        assert len(res) == 3
        column = StarConsumerFG.get_class_name()
        assert column in res.columns
        assert set(res[column].values) == {"h1|10|x", "h2|20|y", "h3|30|z"}

    def test_star_matches_manual_inner_links(self, flight_server: Any) -> None:
        """``Link.star`` is a faithful drop-in for a hand-built loop of ``Link.inner`` links."""
        star_links = Link.star(StarHubFG, StarSpokeAFG, StarSpokeBFG, index_column="row_id")
        manual_links = {
            Link.inner(JoinSpec(StarHubFG, Index(("row_id",))), JoinSpec(StarSpokeAFG, Index(("row_id",)))),
            Link.inner(JoinSpec(StarHubFG, Index(("row_id",))), JoinSpec(StarSpokeBFG, Index(("row_id",)))),
        }

        collector = PluginCollector.enabled_feature_groups({StarHubFG, StarSpokeAFG, StarSpokeBFG, StarConsumerFG})
        column = StarConsumerFG.get_class_name()

        star_result = mloda.run_all(
            [Feature(name=column)],
            links=star_links,
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=collector,
            flight_server=flight_server,
        )
        manual_result = mloda.run_all(
            [Feature(name=column)],
            links=manual_links,
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=collector,
            flight_server=flight_server,
        )

        assert len(star_result) == 1
        assert len(manual_result) == 1
        star_values = sorted(star_result[0][column].values)
        manual_values = sorted(manual_result[0][column].values)
        assert star_values == manual_values
        assert star_values == ["h1|10|x", "h2|20|y", "h3|30|z"]

    def test_left_star_preserves_hub_rows(self, flight_server: Any) -> None:
        """A LEFT ``Link.star`` keeps every hub row while an inner star drops the unmatched one."""
        left_links = Link.star(
            StarLeftHubFG,
            StarLeftSpokeAFG,
            StarLeftSpokeBFG,
            index_column="row_id",
            jointype=JoinType.LEFT,
        )
        inner_links = Link.star(
            StarLeftHubFG,
            StarLeftSpokeAFG,
            StarLeftSpokeBFG,
            index_column="row_id",
        )

        collector = PluginCollector.enabled_feature_groups(
            {StarLeftHubFG, StarLeftSpokeAFG, StarLeftSpokeBFG, StarLeftConsumerFG}
        )
        column = StarLeftConsumerFG.get_class_name()

        left_result = mloda.run_all(
            [Feature(name=column)],
            links=left_links,
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=collector,
            flight_server=flight_server,
        )
        inner_result = mloda.run_all(
            [Feature(name=column)],
            links=inner_links,
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=collector,
            flight_server=flight_server,
        )

        assert len(left_result) == 1
        left_res = left_result[0]
        # LEFT star keeps all three hub rows (row_id 3 has no spoke-B match).
        assert len(left_res) == 3
        assert set(left_res[column].values) == {"h1|10", "h2|20", "h3|30"}

        # INNER star on the same data drops the unmatched hub row: observable contrast.
        assert len(inner_result) == 1
        inner_res = inner_result[0]
        assert len(inner_res) == 2
        assert set(inner_res[column].values) == {"h1|10", "h2|20"}

    def test_manual_left_links_keeping_the_hub_match_a_left_star(self, flight_server: Any) -> None:
        """Hand-built hub-kept left links return what the LEFT ``Link.star`` returns."""
        index = Index(("row_id",))
        star_links = Link.star(
            StarLeftHubFG, StarLeftSpokeAFG, StarLeftSpokeBFG, index_column="row_id", jointype=JoinType.LEFT
        )
        manual_links = {
            Link.left(JoinSpec(StarLeftHubFG, index), JoinSpec(StarLeftSpokeAFG, index)),
            Link.left(JoinSpec(StarLeftHubFG, index), JoinSpec(StarLeftSpokeBFG, index)),
        }
        collector = PluginCollector.enabled_feature_groups(
            {StarLeftHubFG, StarLeftSpokeAFG, StarLeftSpokeBFG, StarLeftConsumerFG}
        )
        column = StarLeftConsumerFG.get_class_name()

        results = [
            mloda.run_all(
                [Feature(name=column)],
                links=links,
                compute_frameworks=["PandasDataFrame"],
                plugin_collector=collector,
                flight_server=flight_server,
            )
            for links in (star_links, manual_links)
        ]

        assert [len(result) for result in results] == [1, 1]
        star_values, manual_values = (sorted(result[0][column].values) for result in results)
        assert manual_values == star_values == ["h1|10", "h2|20", "h3|30"]

    def test_outer_star_keeps_unmatched_spoke_row(self, flight_server: Any) -> None:
        """An OUTER ``Link.star`` keeps the spoke row_id the hub lacks; an inner star drops it."""
        outer_links = Link.star(
            StarOuterHubFG,
            StarOuterSpokeAFG,
            index_column="row_id",
            jointype=JoinType.OUTER,
        )
        inner_links = Link.star(
            StarOuterHubFG,
            StarOuterSpokeAFG,
            index_column="row_id",
        )

        collector = PluginCollector.enabled_feature_groups({StarOuterHubFG, StarOuterSpokeAFG, StarOuterConsumerFG})
        column = StarOuterConsumerFG.get_class_name()

        outer_result = mloda.run_all(
            [Feature(name=column)],
            links=outer_links,
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=collector,
            flight_server=flight_server,
        )
        inner_result = mloda.run_all(
            [Feature(name=column)],
            links=inner_links,
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=collector,
            flight_server=flight_server,
        )

        # OUTER keeps the full union of row_ids: hub-only (1), matched (2, 3) and spoke-only (4).
        assert len(outer_result) == 1
        outer_ids = {int(v) for v in outer_result[0][column].values}
        assert outer_ids == {1, 2, 3, 4}
        assert 4 in outer_ids

        # INNER keeps only the matched row_ids, dropping the spoke-only row 4: observable contrast.
        assert len(inner_result) == 1
        inner_ids = {int(v) for v in inner_result[0][column].values}
        assert inner_ids == {2, 3}
        assert 4 not in inner_ids


# === Hub on the right of both links: two joins share only their source side ===

HUB_RIGHT_INDEX = Index(("idx",))
_HR_A_ROWS = {"x": 1, "y": 2, "z": 3, "w": 4}
_HR_C_ROWS = {"y": 7, "z": 8, "w": 9, "q": 10}
_HR_B_ROWS = {"x": 10, "y": 20, "z": 30, "v": 50, "u": 60}


def _hub_right_group(
    name: str,
    column: str,
    rows: dict[str, int],
    framework: type[ComputeFramework],
    note: str | None = None,
    key: str = "idx",
) -> type[FeatureGroup]:
    def feature_names_supported(cls: Any) -> set[str]:
        return {column}

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        extra = {} if note is None else {"note": [f"{note}_{idx}" for idx in rows]}
        return {key: list(rows), column: list(rows.values()), **extra}

    def compute_framework_rule(cls: Any) -> set[type[ComputeFramework]]:
        return {framework}

    namespace = {
        "__module__": __name__,
        "feature_names_supported": classmethod(feature_names_supported),
        "calculate_feature": classmethod(calculate_feature),
        "compute_framework_rule": classmethod(compute_framework_rule),
    }
    return type(name, (DataCreatorFeatureGroup,), namespace)


HubRightA = _hub_right_group("HubRightA", "hr_a", _HR_A_ROWS, PyArrowTable)
HubRightB = _hub_right_group("HubRightB", "hr_b", _HR_B_ROWS, PyArrowTable)
HubRightCArrow = _hub_right_group("HubRightCArrow", "hr_c", _HR_C_ROWS, PyArrowTable)
HubRightCPandas = _hub_right_group("HubRightCPandas", "hr_c", _HR_C_ROWS, PandasDataFrame)


class HubRightConsumer(FeatureGroup):
    """Sums a, c and b per row, treating a missing value as 0."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hr_a"), Feature("hr_c"), Feature("hr_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        total = pc.fill_null(data["hr_a"], 0)
        for column in ("hr_c", "hr_b"):
            total = pc.add(total, pc.fill_null(data[column], 0))
        return data.append_column(cls.get_class_name(), total)

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


def _hub_right_run(
    link_factory: Any,
    spoke_c: type[FeatureGroup],
    mode: ParallelizationMode,
    flight_server: Any = None,
    *,
    spoke_a: type[FeatureGroup] = HubRightA,
    hub: type[FeatureGroup] = HubRightB,
) -> list[int]:
    links = {
        link_factory(JoinSpec(spoke_a, HUB_RIGHT_INDEX), JoinSpec(hub, HUB_RIGHT_INDEX)),
        link_factory(JoinSpec(spoke_c, HUB_RIGHT_INDEX), JoinSpec(hub, HUB_RIGHT_INDEX)),
    }
    results = mloda.run_all(
        [Feature(name=HubRightConsumer.get_class_name())],
        links=links,
        compute_frameworks=[PyArrowTable, PandasDataFrame],
        parallelization_modes={mode},
        plugin_collector=PluginCollector.enabled_feature_groups({spoke_a, hub, spoke_c, HubRightConsumer}),
        flight_server=flight_server,
    )
    column = HubRightConsumer.get_class_name()
    return [sorted(r[column].to_pylist()) for r in results if column in r.column_names][0]


_HUB_RIGHT_INNER_EXPECTED = [29, 41]
_HUB_RIGHT_OUTER_EXPECTED = [10, 11, 13, 29, 41, 50, 60]
# The failure is a race, so a single THREADING run can pass by luck.
_THREADING_REPEATS = 4


HubRightNoteA = _hub_right_group("HubRightNoteA", "hr_a", _HR_A_ROWS, PyArrowTable, note="a")
HubRightNoteB = _hub_right_group("HubRightNoteB", "hr_b", _HR_B_ROWS, PyArrowTable, note="b")
HubRightNoteC = _hub_right_group("HubRightNoteC", "hr_c", _HR_C_ROWS, PyArrowTable, note="c")


def test_joining_sources_that_share_an_undeclared_column_returns_the_read_columns() -> None:
    rows = _hub_right_run(Link.inner, HubRightNoteC, ParallelizationMode.SYNC, spoke_a=HubRightNoteA, hub=HubRightNoteB)

    assert rows == _HUB_RIGHT_INNER_EXPECTED


class TestHubOnTheRightOfBothLinks:
    @pytest.mark.parametrize(
        "link_factory, expected, spoke_c, mode",
        [
            pytest.param(
                Link.inner, _HUB_RIGHT_INNER_EXPECTED, spoke_c, mode, id=f"inner-{spoke_id}-{mode.name.lower()}"
            )
            for spoke_c, spoke_id in ((HubRightCArrow, "one_framework"), (HubRightCPandas, "spokes_differ"))
            for mode in (ParallelizationMode.SYNC, ParallelizationMode.THREADING)
        ]
        + [
            pytest.param(
                Link.outer,
                _HUB_RIGHT_OUTER_EXPECTED,
                HubRightCArrow,
                ParallelizationMode.THREADING,
                id="outer-one_framework-threading",
            )
        ],
    )
    def test_two_links_sharing_the_right_side_return_their_rows(
        self, link_factory: Any, expected: list[int], spoke_c: type[FeatureGroup], mode: ParallelizationMode
    ) -> None:
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            assert _hub_right_run(link_factory, spoke_c, mode) == expected

    @pytest.mark.timeout(60)
    def test_two_inner_links_sharing_the_right_side_return_the_matched_rows_with_multiprocessing(
        self, flight_server: Any
    ) -> None:
        rows = _hub_right_run(Link.inner, HubRightCArrow, ParallelizationMode.MULTIPROCESSING, flight_server)

        assert rows == _HUB_RIGHT_INNER_EXPECTED


class HubRightPairConsumer(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hr_a"), Feature("hr_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(cls.get_class_name(), pc.add(data["hr_a"], data["hr_b"]))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class HubRightPairChild(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(HubRightPairConsumer.get_class_name())}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(cls.get_class_name(), pc.add(data[HubRightPairConsumer.get_class_name()], 1))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


def test_one_join_feeding_a_consumer_and_its_child_runs_with_threading() -> None:
    child = HubRightPairChild.get_class_name()
    for _ in range(_THREADING_REPEATS):
        results = mloda.run_all(
            [Feature(name=child), Feature(name=HubRightPairConsumer.get_class_name())],
            links={Link.inner(JoinSpec(HubRightA, HUB_RIGHT_INDEX), JoinSpec(HubRightB, HUB_RIGHT_INDEX))},
            compute_frameworks=[PyArrowTable],
            parallelization_modes={ParallelizationMode.THREADING},
            plugin_collector=PluginCollector.enabled_feature_groups(
                {HubRightA, HubRightB, HubRightPairConsumer, HubRightPairChild}
            ),
        )

        values = [sorted(r[child].to_pylist()) for r in results if child in r.column_names]
        assert values == [[12, 23, 34]]


# === Two consumers each reading one spoke of the same star ===


class HubRightCPairConsumer(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hr_c"), Feature("hr_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(cls.get_class_name(), pc.add(data["hr_c"], data["hr_b"]))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class HubRightB2(FeatureGroup):
    """Feature derived from hr_b on PyArrow."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hr_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(cls.get_class_name(), pc.multiply(data["hr_b"], 100))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class HubRightCDerivedConsumer(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hr_c"), Feature(HubRightB2.get_class_name())}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        total = pc.add(data["hr_c"], data[HubRightB2.get_class_name()])
        return data.append_column(cls.get_class_name(), total)

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


def _rows(results: list[Any], name: str, nullable: bool = False) -> list[Any]:
    """Sorted values of the one result holding `name`; nulls sort last when `nullable`."""
    (values,) = [
        r[name].to_pylist() if isinstance(r, pa.Table) else r[name].tolist()
        for r in results
        if name in (r.column_names if isinstance(r, pa.Table) else r.columns)
    ]
    return sorted(values, key=lambda v: (v is None, 0 if v is None else v)) if nullable else sorted(values)


def _two_consumers_run(
    links: set[Link],
    spoke_c: type[FeatureGroup],
    y_consumer: type[FeatureGroup],
    mode: ParallelizationMode,
    flight_server: Any = None,
    extra: set[type[FeatureGroup]] | None = None,
    x_consumer: type[FeatureGroup] = HubRightPairConsumer,
    nullable: bool = False,
) -> dict[str, list[Any]]:
    groups: set[type[FeatureGroup]] = {HubRightA, HubRightB, spoke_c, x_consumer, y_consumer}
    groups |= extra or set()
    results = mloda.run_all(
        [Feature(name=x_consumer.get_class_name()), Feature(name=y_consumer.get_class_name())],
        links=links,
        compute_frameworks=[PyArrowTable, PandasDataFrame],
        parallelization_modes={mode},
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
        flight_server=flight_server,
    )
    names = (x_consumer.get_class_name(), y_consumer.get_class_name())
    return {n: _rows(results, n, nullable) for n in names}


def _star_links(
    spoke_c: type[FeatureGroup],
    hub_right: bool,
    hub_c: type[FeatureGroup] = HubRightB,
    c_link: Any = Link.inner,
) -> set[Link]:
    a, b, c = (
        JoinSpec(HubRightA, HUB_RIGHT_INDEX),
        JoinSpec(HubRightB, HUB_RIGHT_INDEX),
        JoinSpec(spoke_c, HUB_RIGHT_INDEX),
    )
    c_hub = JoinSpec(hub_c, HUB_RIGHT_INDEX)
    if hub_right:
        return {Link.inner(a, b), c_link(c, c_hub)}
    return {Link.inner(b, a), c_link(c_hub, c)}


_X_EXPECTED = [11, 22, 33]
_Y_EXPECTED = [27, 38]
_SPOKES = [HubRightCArrow, HubRightCPandas]
_SPOKE_IDS = ["one_framework", "spokes_differ"]
_ORIENTATION_IDS = ["spokes_left", "hub_left"]


class TestTwoConsumersReadingDifferentSpokes:
    @pytest.mark.parametrize(
        "spoke_c, hub_right, mode",
        [
            pytest.param(
                spoke_c,
                hub_right,
                mode,
                id=f"{spoke_id}-{'spokes_left' if hub_right else 'hub_left'}-{mode.name.lower()}",
            )
            for spoke_c, spoke_id in ((HubRightCArrow, "one_framework"), (HubRightCPandas, "spokes_differ"))
            for hub_right in (True, False)
            for mode in (ParallelizationMode.SYNC, ParallelizationMode.THREADING)
        ],
    )
    def test_each_consumer_gets_only_its_own_join_rows(
        self, spoke_c: type[FeatureGroup], hub_right: bool, mode: ParallelizationMode
    ) -> None:
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            got = _two_consumers_run(_star_links(spoke_c, hub_right), spoke_c, HubRightCPairConsumer, mode)

            assert got[HubRightPairConsumer.get_class_name()] == _X_EXPECTED
            assert got[HubRightCPairConsumer.get_class_name()] == _Y_EXPECTED

    @pytest.mark.timeout(60)
    def test_each_consumer_gets_only_its_own_join_rows_with_multiprocessing(self, flight_server: Any) -> None:
        got = _two_consumers_run(
            _star_links(HubRightCArrow, True),
            HubRightCArrow,
            HubRightCPairConsumer,
            ParallelizationMode.MULTIPROCESSING,
            flight_server,
        )

        assert got[HubRightPairConsumer.get_class_name()] == _X_EXPECTED
        assert got[HubRightCPairConsumer.get_class_name()] == _Y_EXPECTED

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    def test_a_consumer_joining_a_derived_frame_leaves_the_other_consumer_rows_intact(
        self, mode: ParallelizationMode
    ) -> None:
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            got = _two_consumers_run(
                _star_links(HubRightCArrow, True, HubRightB2),
                HubRightCArrow,
                HubRightCDerivedConsumer,
                mode,
                extra={HubRightB2},
            )

            assert got[HubRightPairConsumer.get_class_name()] == _X_EXPECTED
            assert got[HubRightCDerivedConsumer.get_class_name()] == [2007, 3008]


_PARTIAL_AND_FULL_COLUMNS = {"PartialStarSum": ["hr_a", "hr_b"], "FullStarSum": ["hr_a", "hr_b", "hr_c"]}


class StarSums(FeatureGroup):
    """Each feature in `columns` sums its inputs, a missing value as 0; `replaces` also drops the smallest row."""

    columns: ClassVar[dict[str, list[str]]] = {}
    framework: ClassVar[type[ComputeFramework]] = PyArrowTable
    replaces: ClassVar[bool] = False
    keys: ClassVar[list[Index] | None] = None

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(cls.columns)

    @classmethod
    def replaces_rows(cls) -> bool:
        return cls.replaces

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return cls.keys

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(c) for c in self.columns[str(feature_name)]}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        pandas = isinstance(data, pd.DataFrame)
        table = pa.Table.from_pandas(data, preserve_index=False) if pandas else data
        names = list(features.get_all_names())
        for name in names:
            total = pc.fill_null(table[cls.columns[name][0]], 0)
            for column in cls.columns[name][1:]:
                total = pc.add(total, pc.fill_null(table[column], 0))
            table = table.append_column(name, total)
        if cls.replaces:
            kept = table[min(names)]
            table = table.select(names).filter(pc.greater(kept, pc.min(kept)))
        return table.to_pandas() if pandas else table

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {cls.framework}


class PartialAndFullStarSums(StarSums):
    """One group serving a feature that reads part of the star and one that reads all of it."""

    columns = _PARTIAL_AND_FULL_COLUMNS


class StarSumsG(StarSums):
    """Columns are set per test."""


class StarSumsH(StarSums):
    """A second group, columns set per test."""


class StarSumsI(StarSums):
    """A third group, columns set per test."""


def _partial_and_full_run(hub_right: bool, mode: ParallelizationMode, flight_server: Any = None) -> None:
    groups: set[type[FeatureGroup]] = {HubRightA, HubRightB, HubRightCArrow, PartialAndFullStarSums}
    results = mloda.run_all(
        [Feature(name=name) for name in _PARTIAL_AND_FULL_COLUMNS],
        links=_star_links(HubRightCArrow, hub_right),
        compute_frameworks=[PyArrowTable],
        parallelization_modes={mode},
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
        flight_server=flight_server,
    )

    assert _rows(results, "PartialStarSum") == _X_EXPECTED
    assert _rows(results, "FullStarSum") == _HUB_RIGHT_INNER_EXPECTED


class LatePlannedDoubled(FeatureGroup):
    """hr_b times 100, one level below the root."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"late_doubled"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hr_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column("late_doubled", pc.multiply(data["hr_b"], 100))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class LatePlannedRows(FeatureGroup):
    """Keeps the rows above 1500 and returns them as late_x and late_y."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"late_x", "late_y"}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("late_doubled")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        kept = data.filter(pc.greater(data["late_doubled"], 1500))["late_doubled"]
        columns = {"late_x": kept, "late_y": pc.add(kept, 1)}
        return pa.table({name: columns[name] for name in features.get_all_names()})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


_EARLY_AND_LATE_INPUTS = {"reads_root": "hr_a", "reads_late_x": "late_x", "reads_late_y": "late_y"}


class EarlyAndLateReader(FeatureGroup):
    """reads_root sits one level below the roots, the other two below a row-replacing group."""

    calls: ClassVar[list[list[str]]] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_EARLY_AND_LATE_INPUTS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(_EARLY_AND_LATE_INPUTS[str(feature_name)])}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = sorted(str(name) for name in features.get_all_names())
        cls.calls.append(names)
        for name in names:
            data = data.append_column(name, data[_EARLY_AND_LATE_INPUTS[name]])
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


def _sum_group(
    name: str, columns: tuple[str, ...], factor: int = 1, framework: type[ComputeFramework] = PyArrowTable
) -> type[FeatureGroup]:
    """A group named `name` holding the row sum of `columns` times `factor`."""

    def input_features(self: Any, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(column) for column in columns}

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        if isinstance(data, pa.Table):
            total = data[columns[0]]
            for column in columns[1:]:
                total = pc.add(total, data[column])
            return data.append_column(name, pc.multiply(total, factor))
        data[name] = data[list(columns)].sum(axis=1) * factor
        return data

    def compute_framework_rule(cls: Any) -> set[type[ComputeFramework]]:
        return {framework}

    namespace = {
        "__module__": __name__,
        "input_features": input_features,
        "calculate_feature": classmethod(calculate_feature),
        "compute_framework_rule": classmethod(compute_framework_rule),
    }
    return type(name, (FeatureGroup,), namespace)


HubRightA2 = _sum_group("HubRightA2", ("hr_a",), 100)
HubRightA3 = _sum_group("HubRightA3", ("HubRightA2",), 2)
HubRightCArrow2 = _sum_group("HubRightCArrow2", ("hr_c",), 100)
HubRightCPandas2 = _sum_group("HubRightCPandas2", ("hr_c",), 100, PandasDataFrame)

_FULL = ("hr_a", "hr_c", "hr_b")
FullReadsA2 = _sum_group("FullReadsA2", (*_FULL, "HubRightA2"))
FullReadsA3 = _sum_group("FullReadsA3", (*_FULL, "HubRightA3"))
FullReadsB2 = _sum_group("FullReadsB2", (*_FULL, "HubRightB2"))
FullReadsCArrow2 = _sum_group("FullReadsCArrow2", (*_FULL, "HubRightCArrow2"))
FullReadsCPandas2 = _sum_group("FullReadsCPandas2", (*_FULL, "HubRightCPandas2"))
PairReadsA2 = _sum_group("PairReadsA2", ("hr_a", "hr_b", "HubRightA2"))
PairReadsB2 = _sum_group("PairReadsB2", ("hr_a", "hr_b", "HubRightB2"))

# spoke c, derived groups, x reader, its rows, y reader, its rows
_ARROW_B_CASE = pytest.param(
    HubRightCArrow,
    {HubRightB2},
    HubRightPairConsumer,
    _X_EXPECTED,
    FullReadsB2,
    [2029, 3041],
    id="arrow-full_reads_b",
)
_ARROW_PAIR_B_CASE = pytest.param(
    HubRightCArrow,
    {HubRightB2},
    PairReadsB2,
    [1011, 2022, 3033],
    FullReadsB2,
    [2029, 3041],
    id="arrow-both_read_b",
)
# The y reader has a single join, so its copy crosses frameworks.
_PANDAS_SINGLE_JOIN_CASE = pytest.param(
    HubRightCPandas,
    {HubRightB2},
    HubRightPairConsumer,
    _X_EXPECTED,
    HubRightCDerivedConsumer,
    [2007, 3008],
    id="pandas-single_join_reads_b",
)
_DERIVED_CASES = [
    pytest.param(
        HubRightCArrow,
        {HubRightA2},
        HubRightPairConsumer,
        _X_EXPECTED,
        FullReadsA2,
        [229, 341],
        id="arrow-full_reads_a",
    ),
    _ARROW_B_CASE,
    pytest.param(
        HubRightCArrow,
        {HubRightCArrow2},
        HubRightPairConsumer,
        _X_EXPECTED,
        FullReadsCArrow2,
        [729, 841],
        id="arrow-full_reads_c",
    ),
    pytest.param(
        HubRightCPandas,
        {HubRightB2},
        HubRightPairConsumer,
        _X_EXPECTED,
        FullReadsB2,
        [2029, 3041],
        id="pandas-full_reads_b",
    ),
    pytest.param(
        HubRightCPandas,
        {HubRightCPandas2},
        HubRightPairConsumer,
        _X_EXPECTED,
        FullReadsCPandas2,
        [729, 841],
        id="pandas-full_reads_c",
    ),
    pytest.param(
        HubRightCArrow,
        {HubRightA2},
        PairReadsA2,
        [111, 222, 333],
        FullReadsA2,
        [229, 341],
        id="arrow-both_read_a",
    ),
    _ARROW_PAIR_B_CASE,
    _PANDAS_SINGLE_JOIN_CASE,
]

ChainR0 = _hub_right_group("ChainR0", "v0", _HR_A_ROWS, PyArrowTable, key="k0")
ChainR1 = _hub_right_group("ChainR1", "v1", _HR_B_ROWS, PyArrowTable, key="k1")
ChainR2 = _hub_right_group("ChainR2", "v2", _HR_C_ROWS, PyArrowTable, key="k2")
ChainM0 = _sum_group("ChainM0", ("v0",), 100)
ChainS0 = _sum_group("ChainS0", ("v0", "v1"))
ChainS1 = _sum_group("ChainS1", ("ChainM0", "v0", "v1", "v2"))
ChainFull = _sum_group("ChainFull", ("v0", "v1", "v2"))
ChainX0 = _sum_group("ChainX0", ("v0",), 100, PandasDataFrame)
ChainReadsX0 = _sum_group("ChainReadsX0", ("v0", "ChainX0"))

HubRightB3 = _sum_group("HubRightB3", ("HubRightB2",), 2)
HubRightAPandas2 = _sum_group("HubRightAPandas2", ("hr_a",), 100, PandasDataFrame)
PairReadsAPandas2 = _sum_group("PairReadsAPandas2", ("hr_b", "HubRightAPandas2"))
FullReadsB3 = _sum_group("FullReadsB3", ("HubRightB3", "hr_c", "hr_a"))


_KEYED_INPUTS = {"idx": ["hr_a"], "keyed_a": ["hr_a"], "keyed_ab": ["hr_a", "hr_b"]}


class KeyedSides(FeatureGroup):
    """keyed_a reads one side, keyed_ab a join; idx is the group's own link key."""

    calls: ClassVar[list[list[str]]] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(_KEYED_INPUTS)

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [HUB_RIGHT_INDEX]

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(column) for column in _KEYED_INPUTS[str(feature_name)]}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = sorted(str(name) for name in features.get_all_names())
        cls.calls.append(names)
        columns = {}
        for name in names:
            if name != "idx":
                total = data[_KEYED_INPUTS[name][0]]
                for column in _KEYED_INPUTS[name][1:]:
                    total = pc.add(total, data[column])
                columns[name] = total
        if cls.replaces_rows():
            return pa.table({name: data["idx"] if name == "idx" else columns[name] for name in names})
        for name, values in columns.items():
            data = data.append_column(name, values)
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class KeyedSidesReplacing(KeyedSides):
    @classmethod
    def replaces_rows(cls) -> bool:
        return True


class KeyedReader(FeatureGroup):
    """Sums its inputs over the join of KeyedSides with hr_c."""

    inputs: ClassVar[tuple[str, ...]] = ()

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name) for name in self.inputs}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        total = data[cls.inputs[0]]
        for column in cls.inputs[1:]:
            total = pc.add(total, data[column])
        return data.append_column(cls.get_class_name(), total)

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


_JOIN_COPY_SUMS = {"sum_abc": ["hr_b", "hr_a", "hr_c"], "sum_ab": ["hr_a", "hr_b"]}


class JoinCopySums(StarSums):
    """Static columns: a worker process does not see patched ones."""

    columns = _JOIN_COPY_SUMS


class JoinCopyReader(StarSums):
    """Reads sum_ab from another group."""

    columns = {"reads_sum_ab": ["sum_ab"]}


def _hub_links(factory: Any, chain: bool = False) -> set[Link]:
    """Links A-B and A-C, or A-B and B-C for a chain."""
    a, b, c = (JoinSpec(g, HUB_RIGHT_INDEX) for g in (HubRightA, HubRightB, HubRightCArrow))
    return {factory(a, b), factory(b if chain else a, c)}


def _star_sums_request(
    monkeypatch: pytest.MonkeyPatch,
    g: dict[str, list[str]],
    h: dict[str, list[str]],
    requested: list[str],
    links: set[Link],
) -> dict[str, Any]:
    """Arguments of a request over StarSumsG and StarSumsH with these columns."""
    monkeypatch.setattr(StarSumsG, "columns", g)
    monkeypatch.setattr(StarSumsH, "columns", h)
    groups: set[type[FeatureGroup]] = {HubRightA, HubRightB, HubRightCArrow, StarSumsG, StarSumsH}
    return {
        "features": [Feature(name=name) for name in requested],
        "links": links,
        "compute_frameworks": [PyArrowTable],
        "plugin_collector": PluginCollector.enabled_feature_groups(groups),
    }


_ABC = ["hr_a", "hr_b", "hr_c"]
# join: (sum_abc, {reader inputs beside sum_ab: reader})
_JOIN_COPY_EXPECTED: dict[str, tuple[list[int], dict[int, list[int]]]] = {
    "inner": ([29, 41], {0: [11, 22, 33], 1: [12, 24, 36]}),
    "left": ([11, 13, 29, 41], {0: [4, 11, 22, 33], 1: [8, 12, 24, 36]}),
}


# Pairwise joins keep different ids: AB {1, 2, 4}, AC {1, 2, 6}, BC {1, 2, 3}, all three {1, 2}.
_XY_IDS = {"a": [1, 2, 4, 6], "b": [4, 3, 2, 1, 5], "c": [3, 2, 1, 7, 6]}
# Column value is id times this, so a sum shows which columns and which rows went in.
_XY_SCALE = {"ax": 1, "ay": 10, "bx": 100, "by": 1000, "cx": 10000, "cy": 100000}


class XyRoot(DataCreatorFeatureGroup):
    """A source with its own key and two columns."""

    side: ClassVar[str] = ""
    framework: ClassVar[type[ComputeFramework]] = PandasDataFrame

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {f"id_{cls.side}", f"{cls.side}x", f"{cls.side}y"} if cls.side else set()

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        ids = _XY_IDS[cls.side]
        columns = {name: [i * _XY_SCALE[name] for i in ids] for name in (f"{cls.side}x", f"{cls.side}y")}
        return {f"id_{cls.side}": ids, **columns}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {cls.framework}


class XyA(XyRoot):
    side = "a"


class XyB(XyRoot):
    side = "b"


class XyC(XyRoot):
    side = "c"
    framework = PyArrowTable


_XY_KEYS: dict[type[FeatureGroup], str] = {XyA: "id_a", XyB: "id_b", XyC: "id_c", StarSumsG: "p_k"}


def _xy_links(*links: tuple[Any, type[FeatureGroup], type[FeatureGroup]]) -> set[Link]:
    return {factory(JoinSpec(left, _XY_KEYS[left]), JoinSpec(right, _XY_KEYS[right])) for factory, left, right in links}


def _xy_request(
    monkeypatch: pytest.MonkeyPatch,
    setup: dict[type[StarSums], dict[str, Any]],
    links: set[Link],
    requested: list[str],
    c_framework: type[ComputeFramework],
) -> dict[str, Any]:
    """Arguments of a request over the Xy roots; groups are on Pandas unless their setup says otherwise."""
    monkeypatch.setattr(XyC, "framework", c_framework)
    for group, attributes in setup.items():
        for name, value in ({"framework": PandasDataFrame} | attributes).items():
            monkeypatch.setattr(group, name, value)
    return {
        "features": [Feature(name=name) for name in requested],
        "links": links,
        "compute_frameworks": [PandasDataFrame, PyArrowTable],
        "plugin_collector": PluginCollector.enabled_feature_groups({XyA, XyB, XyC, *setup}),
    }


_AC_BC = _xy_links((Link.inner, XyA, XyC), (Link.inner, XyB, XyC))
_AB_AC = _xy_links((Link.inner, XyA, XyB), (Link.inner, XyA, XyC))
_ABC_P = {"p0": ["ay", "by", "cx"], "p1": ["by", "cx", "cy"]}


class XyPandasSums(StarSums):
    """Static columns: a worker process does not see patched ones."""

    columns = {"p0": ["ax"], "p1": ["ax", "bx"]}
    framework = PandasDataFrame


class XyArrowReader(StarSums):
    """Reads both calls of XyPandasSums on PyArrow."""

    columns = {"q0": ["p0", "p1"]}


class TestAConsumerReadingPartOfAStar:
    @pytest.mark.parametrize("extra", [[], ["hr_a"]], ids=["parent_only", "parent_and_root"])
    @pytest.mark.parametrize("other_group", [False, True], ids=["same_group", "other_group"])
    @pytest.mark.parametrize("factory", [Link.inner, Link.left], ids=["inner", "left"])
    def test_a_reader_of_a_feature_on_its_own_join_copy_computes(
        self, factory: Any, other_group: bool, extra: list[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reader = {"reads_sum_ab": ["sum_ab", *extra]}
        request = _star_sums_request(
            monkeypatch,
            _JOIN_COPY_SUMS if other_group else _JOIN_COPY_SUMS | reader,
            reader if other_group else {},
            ["reads_sum_ab", "sum_abc"],
            _hub_links(factory),
        )

        results = mloda.run_all(**request)

        full, readers = _JOIN_COPY_EXPECTED[factory.__name__]
        assert _rows(results, "sum_abc") == full
        assert _rows(results, "reads_sum_ab") == readers[len(extra)]

    @pytest.mark.timeout(60)
    def test_a_reader_of_a_feature_on_its_own_join_copy_computes_with_multiprocessing(self, flight_server: Any) -> None:
        results = mloda.run_all(
            [Feature(name="reads_sum_ab"), Feature(name="sum_abc")],
            links=_hub_links(Link.inner),
            compute_frameworks=[PyArrowTable],
            parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            plugin_collector=PluginCollector.enabled_feature_groups(
                {HubRightA, HubRightB, HubRightCArrow, JoinCopySums, JoinCopyReader}
            ),
            flight_server=flight_server,
        )

        full, readers = _JOIN_COPY_EXPECTED["inner"]
        assert _rows(results, "sum_abc") == full
        assert _rows(results, "reads_sum_ab") == readers[0]

    @pytest.mark.parametrize(
        "factory, g, h, requested, expected",
        [
            pytest.param(
                Link.outer,
                {"sum_ab": ["hr_a", "hr_b"], "only_b": ["hr_b"], "c_on_b": ["hr_c", "only_b"]},
                {},
                ["c_on_b", "only_b", "sum_ab"],
                {
                    "sum_ab": [4, 11, 22, 33, 50, 60],
                    "only_b": [10, 20, 30, 50, 60],
                    "c_on_b": [9, 10, 10, 27, 38, 50, 60],
                },
                id="outer_chain",
            ),
            pytest.param(
                Link.inner,
                {"only_b": ["hr_b"], "c_on_b": ["hr_c", "only_b"]},
                {"b_a_c": ["only_b", "hr_a", "hr_c"]},
                ["b_a_c", "c_on_b"],
                {"b_a_c": [29, 41], "c_on_b": [27, 38]},
                id="copy_feeding_another_join",
            ),
        ],
    )
    def test_a_join_copy_is_taken_after_the_columns_its_readers_need(
        self,
        factory: Any,
        g: dict[str, list[str]],
        h: dict[str, list[str]],
        requested: list[str],
        expected: dict[str, list[int]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        request = _star_sums_request(monkeypatch, g, h, requested, _hub_links(factory, chain=True))

        results = mloda.run_all(**request)

        assert {name: _rows(results, name) for name in expected} == expected

    @pytest.mark.parametrize("other_group", [False, True], ids=["same_group", "other_group"])
    @pytest.mark.parametrize(
        "chain, x, y",
        [
            pytest.param(False, ["hr_a", "hr_b"], _ABC, id="nested_star"),
            pytest.param(True, ["hr_a", "hr_b"], ["hr_b", "hr_c"], id="chain"),
        ],
    )
    def test_a_reader_of_two_calls_on_different_joins_is_refused_until_their_inputs_match(
        self, chain: bool, x: list[str], y: list[str], other_group: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def request(sum_x: list[str], sum_y: list[str]) -> dict[str, Any]:
            g = {"sum_x": sum_x, "sum_y": sum_y}
            reader = {"reads_xy": ["sum_x", "sum_y"]}
            return _star_sums_request(
                monkeypatch,
                g if other_group else g | reader,
                reader if other_group else {},
                ["reads_xy"],
                _hub_links(Link.inner, chain),
            )

        with pytest.raises(ValueError) as excinfo:
            mloda.prepare(**request(x, y))

        message = str(excinfo.value)
        reader_group = StarSumsH if other_group else StarSumsG
        groups = (reader_group, StarSumsG, HubRightA, HubRightB, HubRightCArrow)
        for name in ("reads_xy", "sum_x", "sum_y", *(group.get_class_name() for group in groups)):
            assert re.search(rf"\b{name}\b", message), name
        assert re.search(r"declare the same inputs on both features", message)

        results = mloda.run_all(**request(_ABC, _ABC))

        assert _rows(results, "reads_xy") == [58, 82]

    @pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
    @pytest.mark.parametrize(
        "setup, links, c_framework, expected",
        [
            pytest.param(
                {StarSumsG: {"columns": _ABC_P}},
                _AC_BC,
                PandasDataFrame,
                {"p0": [11010, 22020], "p1": [111000, 222000, 333000]},
                id="one_link_for_two_calls",
            ),
            pytest.param(
                {
                    StarSumsG: {"columns": {"p0": ["bx"], "p2": ["ax", "bx", "cy"]}},
                    StarSumsH: {"columns": {"q0": ["cy", "p0", "p2"]}},
                    StarSumsI: {"columns": {"s1": ["ax", "cx", "cy"]}},
                },
                _xy_links((Link.inner, XyC, XyA), (Link.inner, XyB, XyA)),
                PandasDataFrame,
                {"q0": [200201, 400402], "s1": [110001, 220002, 660006]},
                id="reader_moves_to_its_parents_copy",
            ),
            pytest.param(
                {StarSumsG: {"columns": _ABC_P}, StarSumsH: {"columns": {"q0": ["p1"]}, "replaces": True}},
                _AC_BC,
                PandasDataFrame,
                {"p0": [11010, 22020], "q0": [222000, 333000]},
                id="replacing_reader",
            ),
            pytest.param(
                {StarSumsG: {"columns": {"p0": ["ay", "cx"], "p1": ["ay", "bx"]}}},
                _AB_AC,
                PyArrowTable,
                {"p0": [10010, 20020, 60060], "p1": [110, 220, 440]},
                id="mixed_frameworks",
            ),
            pytest.param(
                {
                    StarSumsG: {"columns": XyPandasSums.columns},
                    StarSumsH: {"columns": XyArrowReader.columns, "framework": PyArrowTable},
                },
                _AB_AC,
                PyArrowTable,
                {"q0": [102, 204, 408]},
                id="reader_on_another_framework",
            ),
            pytest.param(
                {
                    StarSumsG: {"columns": XyPandasSums.columns},
                    StarSumsH: {"columns": XyArrowReader.columns, "framework": PyArrowTable},
                },
                _AB_AC,
                PyArrowTable,
                {"q0": [102, 204, 408], "p0": [1, 2, 4, 6], "p1": [101, 202, 404]},
                id="reader_on_another_framework_and_its_inputs",
            ),
        ],
    )
    def test_calls_on_different_joins_keep_their_own_rows(
        self,
        setup: dict[type[StarSums], dict[str, Any]],
        links: set[Link],
        c_framework: type[ComputeFramework],
        expected: dict[str, list[int]],
        reverse: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        requested = list(expected)[::-1] if reverse else list(expected)

        results = mloda.run_all(**_xy_request(monkeypatch, setup, links, requested, c_framework))

        assert {name: _rows(results, name) for name in expected} == expected

    @pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
    def test_a_side_on_its_own_table_is_read_before_the_join_that_uses_it(
        self, reverse: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        setup: dict[type[StarSums], dict[str, Any]] = {
            StarSumsG: {
                "columns": {"p0": ["by", "cx"], "p_k": ["id_c"]},
                "replaces": True,
                "keys": [Index(("p_k",))],
            },
            StarSumsH: {"columns": {"q0": ["bx", "p0"], "q1": ["p0"]}},
        }
        links = _xy_links((Link.left, XyB, StarSumsG), (Link.inner, XyB, XyC))
        requested = ["q1", "q0"] if reverse else ["q0", "q1"]

        results = mloda.run_all(**_xy_request(monkeypatch, setup, links, requested, PandasDataFrame))

        # P drops the row of id 1, and q1 reads P alone.
        assert _rows(results, "q1") == [22000, 33000]

    @pytest.mark.timeout(60)
    def test_a_reader_on_another_framework_computes_with_multiprocessing(self, flight_server: Any) -> None:
        results = mloda.run_all(
            [Feature(name=name) for name in ("q0", "p0", "p1")],
            links=_AB_AC,
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            plugin_collector=PluginCollector.enabled_feature_groups({XyA, XyB, XyC, XyPandasSums, XyArrowReader}),
            flight_server=flight_server,
        )

        assert _rows(results, "q0") == [102, 204, 408]
        assert _rows(results, "p0") == [1, 2, 4, 6]
        assert _rows(results, "p1") == [101, 202, 404]

    def test_a_reader_on_another_framework_of_two_calls_on_different_joins_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        setup: dict[type[StarSums], dict[str, Any]] = {
            StarSumsG: {"columns": {"p0": ["ax", "bx"], "p1": ["ax", "cx"]}},
            StarSumsH: {"columns": XyArrowReader.columns, "framework": PyArrowTable},
        }

        with pytest.raises(ValueError) as excinfo:
            mloda.prepare(**_xy_request(monkeypatch, setup, _AB_AC, ["q0"], PyArrowTable))

        message = str(excinfo.value)
        groups = (StarSumsG, StarSumsH, XyA, XyB, XyC)
        for name in ("q0", "p0", "p1", *(group.get_class_name() for group in groups)):
            assert re.search(rf"\b{name}\b", message), name
        assert re.search(r"declare the same inputs on both features", message)

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    def test_a_partial_and_a_full_star_feature_of_one_group_each_get_their_own_rows(
        self, hub_right: bool, mode: ParallelizationMode
    ) -> None:
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            _partial_and_full_run(hub_right, mode)

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    def test_a_partial_and_a_full_star_feature_of_one_group_each_get_their_own_rows_with_multiprocessing(
        self, hub_right: bool, flight_server: Any
    ) -> None:
        _partial_and_full_run(hub_right, ParallelizationMode.MULTIPROCESSING, flight_server)

    @pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
    def test_a_group_planned_before_one_of_its_sources_still_splits(
        self, monkeypatch: pytest.MonkeyPatch, reverse: bool
    ) -> None:
        monkeypatch.setattr(EarlyAndLateReader, "calls", [])
        groups: set[type[FeatureGroup]] = {HubRightA, HubRightB, LatePlannedDoubled, LatePlannedRows}
        names = list(_EARLY_AND_LATE_INPUTS)

        results = mloda.run_all(
            [Feature(name=name) for name in (names[::-1] if reverse else names)],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({*groups, EarlyAndLateReader}),
        )

        assert sorted(EarlyAndLateReader.calls) == [["reads_late_x", "reads_late_y"], ["reads_root"]]
        assert _rows(results, "reads_root") == [1, 2, 3, 4]
        assert _rows(results, "reads_late_x") == [2000, 3000, 5000, 6000]
        assert _rows(results, "reads_late_y") == [2001, 3001, 5001, 6001]

    @pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
    @pytest.mark.parametrize("key_requested", [False, True], ids=["key_injected", "key_requested"])
    @pytest.mark.parametrize(
        "group, inputs, expected",
        [
            # The two calls of an appending group are one join side.
            pytest.param(KeyedSides, ("keyed_a", "keyed_ab", "hr_c"), [31, 44], id="appending_reads_both_calls"),
            # keyed_ab is computed by the second call, which has to return the key of the join.
            pytest.param(KeyedSidesReplacing, ("keyed_ab", "hr_c"), [29, 41], id="replacing_reads_second_call"),
        ],
    )
    def test_a_link_naming_a_group_that_runs_in_two_calls(
        self,
        group: type[KeyedSides],
        inputs: tuple[str, ...],
        expected: list[int],
        key_requested: bool,
        reverse: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(KeyedSides, "calls", [])
        monkeypatch.setattr(KeyedReader, "inputs", inputs)
        links = {
            Link.inner(JoinSpec(HubRightA, HUB_RIGHT_INDEX), JoinSpec(HubRightB, HUB_RIGHT_INDEX)),
            Link.inner(JoinSpec(group, HUB_RIGHT_INDEX), JoinSpec(HubRightCArrow, HUB_RIGHT_INDEX)),
        }
        names = [KeyedReader.get_class_name(), "keyed_a", "keyed_ab"] + (["idx"] if key_requested else [])

        results = mloda.run_all(
            [Feature(name=name) for name in (names[::-1] if reverse else names)],
            links=links,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {HubRightA, HubRightB, HubRightCArrow, group, KeyedReader}
            ),
        )

        assert sorted(KeyedSides.calls) == [["idx", "keyed_a"], ["idx", "keyed_ab"]]
        assert _rows(results, KeyedReader.get_class_name()) == expected
        assert _rows(results, "keyed_a") == [1, 2, 3, 4]
        assert _rows(results, "keyed_ab") == [11, 22, 33]
        if key_requested:
            assert _rows(results, "idx") == ["w", "x", "y", "z"]

    @pytest.mark.parametrize("group", [KeyedSides, KeyedSidesReplacing], ids=["appending", "replacing"])
    @pytest.mark.parametrize("key_requested", [True, False], ids=["key_requested", "key_injected"])
    def test_a_requested_link_key_is_not_copied_into_a_call_without_its_sources(
        self, group: type[KeyedSides], key_requested: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The key reads hr_a, which the call of keyed_b does not have.
        monkeypatch.setitem(_KEYED_INPUTS, "keyed_b", ["hr_b"])
        monkeypatch.setattr(KeyedSides, "calls", [])
        monkeypatch.setattr(KeyedReader, "inputs", ("keyed_a", "hr_c"))
        links = {
            Link.inner(JoinSpec(HubRightA, HUB_RIGHT_INDEX), JoinSpec(HubRightB, HUB_RIGHT_INDEX)),
            Link.inner(JoinSpec(group, HUB_RIGHT_INDEX), JoinSpec(HubRightCArrow, HUB_RIGHT_INDEX)),
        }

        names = [KeyedReader.get_class_name(), "keyed_a", "keyed_b"] + (["idx"] if key_requested else [])

        results = mloda.run_all(
            [Feature(name=name) for name in names],
            links=links,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {HubRightA, HubRightB, HubRightCArrow, group, KeyedReader}
            ),
        )

        assert sorted(KeyedSides.calls) == [["idx", "keyed_a"], ["keyed_b"]]
        assert _rows(results, KeyedReader.get_class_name()) == [9, 11, 13]
        assert _rows(results, "keyed_b") == [10, 20, 30, 50, 60]
        if key_requested:
            assert _rows(results, "idx") == ["w", "x", "y", "z"]

    @pytest.mark.parametrize("linked_role", ["x", "y"], ids=["link_names_keyed_a", "link_names_keyed_ab"])
    def test_a_discriminator_link_on_one_of_two_calls_sharing_a_source_computes(
        self, linked_role: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        roles = {"keyed_a": "x", "keyed_ab": "y"}

        def feature(name: str) -> Feature:
            return Feature(name, Options(context={"role": roles[name]}) if name in roles else None)

        def input_features(self: KeyedReader, options: Options, feature_name: FeatureName) -> set[Feature]:
            return {feature(name) for name in self.inputs}

        monkeypatch.setattr(KeyedSides, "calls", [])
        monkeypatch.setattr(KeyedReader, "inputs", ("keyed_a", "keyed_ab", "hr_c"))
        monkeypatch.setattr(KeyedReader, "input_features", input_features)
        links = {
            Link.inner(JoinSpec(HubRightA, HUB_RIGHT_INDEX), JoinSpec(HubRightB, HUB_RIGHT_INDEX)),
            Link.inner(
                JoinSpec(KeyedSides, HUB_RIGHT_INDEX),
                JoinSpec(HubRightCArrow, HUB_RIGHT_INDEX),
                left_discriminator={"role": linked_role},
            ),
        }

        results = mloda.run_all(
            [Feature(name=KeyedReader.get_class_name()), feature("keyed_a"), feature("keyed_ab")],
            links=links,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {HubRightA, HubRightB, HubRightCArrow, KeyedSides, KeyedReader}
            ),
        )

        assert _rows(results, KeyedReader.get_class_name()) == [31, 44]

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    @pytest.mark.parametrize("spoke_c", _SPOKES, ids=_SPOKE_IDS)
    def test_a_consumer_missing_a_join_of_the_star_gets_its_own_rows(
        self, spoke_c: type[FeatureGroup], hub_right: bool, mode: ParallelizationMode
    ) -> None:
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            got = _two_consumers_run(_star_links(spoke_c, hub_right), spoke_c, HubRightConsumer, mode)

            assert got[HubRightPairConsumer.get_class_name()] == _X_EXPECTED
            assert got[HubRightConsumer.get_class_name()] == _HUB_RIGHT_INNER_EXPECTED

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    @pytest.mark.parametrize("spoke_c", _SPOKES, ids=_SPOKE_IDS)
    def test_a_consumer_missing_a_join_of_the_star_gets_its_own_rows_with_multiprocessing(
        self, spoke_c: type[FeatureGroup], hub_right: bool, flight_server: Any
    ) -> None:
        got = _two_consumers_run(
            _star_links(spoke_c, hub_right),
            spoke_c,
            HubRightConsumer,
            ParallelizationMode.MULTIPROCESSING,
            flight_server,
        )

        assert got[HubRightPairConsumer.get_class_name()] == _X_EXPECTED
        assert got[HubRightConsumer.get_class_name()] == _HUB_RIGHT_INNER_EXPECTED

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    def test_a_consumer_missing_an_outer_join_of_the_star_gets_its_own_rows(
        self, hub_right: bool, mode: ParallelizationMode
    ) -> None:
        a, b, c = (JoinSpec(g, HUB_RIGHT_INDEX) for g in (HubRightA, HubRightB, HubRightCArrow))
        links = {Link.outer(a, b), Link.outer(c, b)} if hub_right else {Link.outer(b, a), Link.outer(b, c)}
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            got = _two_consumers_run(links, HubRightCArrow, HubRightConsumer, mode, nullable=True)

            pair = got[HubRightPairConsumer.get_class_name()]
            assert [v for v in pair if v is not None] == _X_EXPECTED
            assert pair.count(None) == 3
            assert got[HubRightConsumer.get_class_name()] == _HUB_RIGHT_OUTER_EXPECTED

    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    def test_three_consumers_reading_different_parts_of_a_star_each_get_their_own_rows(self, hub_right: bool) -> None:
        consumers = [HubRightPairConsumer, HubRightConsumer, HubRightCPairConsumer]
        groups: set[type[FeatureGroup]] = {HubRightA, HubRightB, HubRightCArrow, *consumers}

        results = mloda.run_all(
            [Feature(name=consumer.get_class_name()) for consumer in consumers],
            links=_star_links(HubRightCArrow, hub_right),
            compute_frameworks=[PyArrowTable, PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=PluginCollector.enabled_feature_groups(groups),
        )

        expected = {
            HubRightPairConsumer: _X_EXPECTED,
            HubRightConsumer: _HUB_RIGHT_INNER_EXPECTED,
            HubRightCPairConsumer: _Y_EXPECTED,
        }
        for consumer, rows in expected.items():
            assert _rows(results, consumer.get_class_name()) == rows

    def test_two_consumers_reading_part_of_a_star_plan_separate_joins_and_a_private_hop(self) -> None:
        links = _star_links(HubRightCArrow, True)
        ab = next(
            link for link in links if link.right_feature_group is HubRightB and link.left_feature_group is HubRightA
        )
        cb = next(link for link in links if link is not ab)
        consumers = [HubRightPairConsumer, HubRightConsumer]
        groups: set[type[FeatureGroup]] = {HubRightA, HubRightB, HubRightCArrow, *consumers}
        session = mloda.prepare(
            [Feature(name=consumer.get_class_name()) for consumer in consumers],
            links=links,
            compute_frameworks=[PyArrowTable],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=PluginCollector.enabled_feature_groups(groups),
        )

        assert session.engine is not None
        plan = session.engine.execution_planner
        joins = [step for step in plan if isinstance(step, JoinStep)]
        ab_tokens = [step.uuid for step in joins if step.link.uuid == ab.uuid]
        cb_tokens = [step.uuid for step in joins if step.link.uuid == cb.uuid]
        consumers_of = {record.token: record.consumers for record in plan.planned_records}

        assert len(ab_tokens) == 2
        assert not consumers_of[ab_tokens[0]] & consumers_of[ab_tokens[1]]
        assert len(cb_tokens) == 1
        hops = [step for step in plan if isinstance(step, TransformFrameworkStep) and step.private_copy]
        assert any(cb_tokens[0] in hop.copy_readers for hop in hops)
        assert not any(cb_tokens[0] in step.children_if_root for step in plan if isinstance(step, FeatureGroupStep))

    @pytest.mark.timeout(60)
    def test_a_consumer_missing_a_join_that_keeps_the_shared_group_gets_its_own_rows_with_multiprocessing(
        self, flight_server: Any
    ) -> None:
        got = _two_consumers_run(
            _star_links(HubRightCArrow, True, c_link=Link.right),
            HubRightCArrow,
            HubRightConsumer,
            ParallelizationMode.MULTIPROCESSING,
            flight_server,
        )

        assert got[HubRightPairConsumer.get_class_name()] == [11, 22, 33]
        assert got[HubRightConsumer.get_class_name()] == [11, 29, 41]

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    @pytest.mark.parametrize("spoke_c", _SPOKES, ids=_SPOKE_IDS)
    def test_a_consumer_missing_a_join_that_keeps_the_shared_group_gets_its_own_rows(
        self, spoke_c: type[FeatureGroup], hub_right: bool, mode: ParallelizationMode
    ) -> None:
        c_link = Link.right if hub_right else Link.left
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            got = _two_consumers_run(_star_links(spoke_c, hub_right, c_link=c_link), spoke_c, HubRightConsumer, mode)

            assert got[HubRightPairConsumer.get_class_name()] == [11, 22, 33]
            assert got[HubRightConsumer.get_class_name()] == [11, 29, 41]

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    @pytest.mark.parametrize("spoke_c, extra, x_reader, x_rows, y_reader, y_rows", _DERIVED_CASES)
    def test_readers_of_derived_inputs_get_their_own_rows(
        self,
        spoke_c: type[FeatureGroup],
        extra: set[type[FeatureGroup]],
        x_reader: type[FeatureGroup],
        x_rows: list[int],
        y_reader: type[FeatureGroup],
        y_rows: list[int],
        hub_right: bool,
        mode: ParallelizationMode,
    ) -> None:
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            got = _two_consumers_run(
                _star_links(spoke_c, hub_right), spoke_c, y_reader, mode, extra=extra, x_consumer=x_reader
            )

            assert got[x_reader.get_class_name()] == x_rows
            assert got[y_reader.get_class_name()] == y_rows

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize(
        "spoke_c, extra, x_reader, x_rows, y_reader, y_rows",
        [_ARROW_B_CASE, _ARROW_PAIR_B_CASE, _PANDAS_SINGLE_JOIN_CASE],
    )
    def test_readers_of_derived_inputs_get_their_own_rows_with_multiprocessing(
        self,
        spoke_c: type[FeatureGroup],
        extra: set[type[FeatureGroup]],
        x_reader: type[FeatureGroup],
        x_rows: list[int],
        y_reader: type[FeatureGroup],
        y_rows: list[int],
        flight_server: Any,
    ) -> None:
        got = _two_consumers_run(
            _star_links(spoke_c, True),
            spoke_c,
            y_reader,
            ParallelizationMode.MULTIPROCESSING,
            flight_server,
            extra=extra,
            x_consumer=x_reader,
        )

        assert got[x_reader.get_class_name()] == x_rows
        assert got[y_reader.get_class_name()] == y_rows

    def test_readers_of_a_link_chain_with_differently_named_keys_get_their_own_rows(self) -> None:
        r0, r1, r2 = (JoinSpec(g, Index((k,))) for g, k in ((ChainR0, "k0"), (ChainR1, "k1"), (ChainR2, "k2")))

        got = _two_consumers_run(
            {Link.inner(r0, r1), Link.inner(r1, r2)},
            ChainR2,
            ChainS1,
            ParallelizationMode.SYNC,
            extra={ChainR0, ChainR1, ChainM0},
            x_consumer=ChainS0,
        )

        assert got[ChainS0.get_class_name()] == [11, 22, 33]
        assert got[ChainS1.get_class_name()] == [229, 341]

    def test_two_full_readers_of_different_derived_inputs_and_a_partial_reader_get_their_own_rows(self) -> None:
        consumers: list[type[FeatureGroup]] = [HubRightPairConsumer, FullReadsA3, FullReadsB2]
        groups: set[type[FeatureGroup]] = {
            HubRightA,
            HubRightB,
            HubRightCArrow,
            HubRightA2,
            HubRightA3,
            HubRightB2,
            *consumers,
        }

        results = mloda.run_all(
            [Feature(name=consumer.get_class_name()) for consumer in consumers],
            links=_star_links(HubRightCArrow, True),
            compute_frameworks=[PyArrowTable, PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=PluginCollector.enabled_feature_groups(groups),
        )

        assert _rows(results, HubRightPairConsumer.get_class_name()) == _X_EXPECTED
        assert _rows(results, FullReadsA3.get_class_name()) == [429, 641]
        assert _rows(results, FullReadsB2.get_class_name()) == [2029, 3041]

    def test_a_join_free_reader_of_a_pandas_input_next_to_chain_readers_gets_every_row(self) -> None:
        r0, r1, r2 = (JoinSpec(g, Index((k,))) for g, k in ((ChainR0, "k0"), (ChainR1, "k1"), (ChainR2, "k2")))
        consumers: list[type[FeatureGroup]] = [ChainFull, ChainS0, ChainReadsX0]
        groups: set[type[FeatureGroup]] = {ChainR0, ChainR1, ChainR2, ChainX0, *consumers}

        results = mloda.run_all(
            [Feature(name=consumer.get_class_name()) for consumer in consumers],
            links={Link.inner(r0, r1), Link.inner(r1, r2)},
            compute_frameworks=[PyArrowTable, PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=PluginCollector.enabled_feature_groups(groups),
        )

        assert _rows(results, ChainFull.get_class_name()) == [29, 41]
        assert _rows(results, ChainS0.get_class_name()) == [11, 22, 33]
        assert _rows(results, ChainReadsX0.get_class_name()) == [101, 202, 303, 404]

    def test_a_reader_with_an_input_outside_the_copied_frame_gets_its_own_rows(self) -> None:
        readers = [(PairReadsAPandas2, [110, 220, 330]), (FullReadsB3, [4009, 6011])]
        # The failure depends on step order, so a single run can pass by luck.
        for _ in range(_THREADING_REPEATS):
            for (x_reader, x_rows), (y_reader, y_rows) in (readers, readers[::-1]):
                got = _two_consumers_run(
                    _star_links(HubRightCPandas, True),
                    HubRightCPandas,
                    y_reader,
                    ParallelizationMode.SYNC,
                    extra={HubRightB2, HubRightB3, HubRightAPandas2},
                    x_consumer=x_reader,
                )

                assert got[x_reader.get_class_name()] == x_rows
                assert got[y_reader.get_class_name()] == y_rows


class OnlyB(FeatureGroup):
    """Reads hr_b only, so it needs no join."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hr_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(cls.get_class_name(), data["hr_b"])

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class OnlyBPandas(FeatureGroup):
    """Reads hr_b only, on pandas."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hr_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data[cls.get_class_name()] = data["hr_b"]
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class TestAStepReadingAJoinSideWithoutALink:
    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    @pytest.mark.parametrize("shape", ["one_join", "star"])
    @pytest.mark.parametrize("bystander", [OnlyB, OnlyBPandas], ids=["pyarrow", "pandas"])
    @pytest.mark.parametrize("bystander_first", [True, False], ids=["bystander_first", "joiner_first"])
    def test_a_step_reading_a_side_frame_keeps_all_its_rows(
        self,
        bystander_first: bool,
        bystander: type[FeatureGroup],
        shape: str,
        hub_right: bool,
        mode: ParallelizationMode,
    ) -> None:
        a, b = JoinSpec(HubRightA, HUB_RIGHT_INDEX), JoinSpec(HubRightB, HUB_RIGHT_INDEX)
        consumer: type[FeatureGroup]
        if shape == "one_join":
            links = {Link.inner(a, b) if hub_right else Link.inner(b, a)}
            consumer, expected = HubRightPairConsumer, _X_EXPECTED
        else:
            links = _star_links(HubRightCArrow, hub_right)
            consumer, expected = HubRightConsumer, _HUB_RIGHT_INNER_EXPECTED
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            first, second = (bystander, consumer) if bystander_first else (consumer, bystander)
            got = _two_consumers_run(links, HubRightCArrow, second, mode, x_consumer=first)

            assert got[bystander.get_class_name()] == [10, 20, 30, 50, 60]
            assert got[consumer.get_class_name()] == expected


HubRightD = _hub_right_group("HubRightD", "hr_d", {"x": 100, "v": 200, "q": 300}, PyArrowTable)


class HubRightDPairConsumer(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hr_d"), Feature("hr_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(cls.get_class_name(), pc.add(data["hr_d"], data["hr_b"]))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class TestStarNextToARivalGroup:
    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    @pytest.mark.parametrize("spoke_c", _SPOKES, ids=_SPOKE_IDS)
    def test_a_star_and_a_rival_join_of_the_same_group_each_get_their_own_rows(
        self, hub_right: bool, spoke_c: type[FeatureGroup], mode: ParallelizationMode
    ) -> None:
        a, b, c, d = (JoinSpec(g, HUB_RIGHT_INDEX) for g in (HubRightA, HubRightB, spoke_c, HubRightD))
        if hub_right:
            links = {Link.inner(a, b), Link.inner(c, b), Link.inner(d, b)}
        else:
            links = {Link.inner(b, a), Link.inner(b, c), Link.inner(b, d)}
        repeats = _THREADING_REPEATS if mode == ParallelizationMode.THREADING else 1
        for _ in range(repeats):
            got = _two_consumers_run(
                links, spoke_c, HubRightDPairConsumer, mode, x_consumer=HubRightConsumer, extra={HubRightD}
            )

            assert got[HubRightConsumer.get_class_name()] == _HUB_RIGHT_INNER_EXPECTED
            assert got[HubRightDPairConsumer.get_class_name()] == [110, 250]

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("hub_right", [True, False], ids=_ORIENTATION_IDS)
    def test_a_star_and_a_rival_join_of_the_same_group_each_get_their_own_rows_with_multiprocessing(
        self, hub_right: bool, flight_server: Any
    ) -> None:
        a, b, c, d = (JoinSpec(g, HUB_RIGHT_INDEX) for g in (HubRightA, HubRightB, HubRightCArrow, HubRightD))
        if hub_right:
            links = {Link.inner(a, b), Link.inner(c, b), Link.inner(d, b)}
        else:
            links = {Link.inner(b, a), Link.inner(b, c), Link.inner(b, d)}

        got = _two_consumers_run(
            links,
            HubRightCArrow,
            HubRightDPairConsumer,
            ParallelizationMode.MULTIPROCESSING,
            flight_server,
            x_consumer=HubRightConsumer,
            extra={HubRightD},
        )

        assert got[HubRightConsumer.get_class_name()] == _HUB_RIGHT_INNER_EXPECTED
        assert got[HubRightDPairConsumer.get_class_name()] == [110, 250]
