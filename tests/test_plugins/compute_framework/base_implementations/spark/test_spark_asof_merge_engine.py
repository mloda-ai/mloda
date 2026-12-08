"""
Spark ASOF Merge Engine Tests

This module tests the ASOF (point-in-time) merge implementation of the Spark
merge engine.

Requirements:
- PySpark must be installed (pip install pyspark)
- Java 17+ must be installed and JAVA_HOME environment variable must be set

The shared ASOF scenarios run through AsofMergeEngineSuite; the tests below are Spark specific.
They use the shared session-scoped SparkSession fixture to avoid Java gateway conflicts.
"""

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
import pytest

from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import FrameworkAdapter, SparkAdapter
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.provider import Cause
from mloda.user import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
from mloda_plugins.compute_framework.base_implementations.spark.spark_merge_engine import (
    SparkMergeEngine,
    spark_name_fold,
)

from tests.test_plugins.compute_framework.base_implementations.spark.conftest import (
    PYSPARK_AVAILABLE,
    SKIP_REASON,
)

import logging

logger = logging.getLogger(__name__)

_I, _S, _D = DataType.INT64, DataType.STRING, DataType.DOUBLE


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason=SKIP_REASON or "PySpark is not available")
class TestSparkAsofMergeEngine:
    def test_nearest_raises_value_error(self, spark_session: Any) -> None:
        """direction='nearest' is unsupported and must raise ValueError mentioning nearest."""
        left_data = spark_session.createDataFrame([{"k": 1, "t": 10, "lv": 100}])
        right_data = spark_session.createDataFrame([{"k": 1, "t": 5, "rv": 1}])

        engine = SparkMergeEngine(spark_session)
        with pytest.raises(ValueError, match="nearest"):
            engine.merge(
                left_data,
                right_data,
                make_merge_link(
                    JoinType.ASOF,
                    Index(("k",)),
                    Index(("k",)),
                    AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="nearest"),
                ),
            )

    @pytest.mark.parametrize(
        "extra",
        [
            "_mloda_lid",
            "_MLODA_LID",
            "_mloda_lid0__",
            "_MLODA_LID0__",
            "_mloda_rn0__",
            "_MLODA_RN0__",
            "_mloda_lıd0__",
            "_mloda_r_rv",
            "_mloda_r0_rv",
        ],
    )
    def test_left_column_named_like_internal_helper_is_kept(self, spark_session: Any, extra: str) -> None:
        left_data = spark_session.createDataFrame(
            [{"k": 1, "t": 10, "lv": 100, extra: "a"}, {"k": 1, "t": 20, "lv": 200, extra: "b"}]
        )
        right_data = spark_session.createDataFrame([{"k": 1, "t": 5, "rv": 1}, {"k": 1, "t": 15, "rv": 2}])

        result = SparkMergeEngine(spark_session).merge(
            left_data,
            right_data,
            make_merge_link(
                JoinType.ASOF,
                Index(("k",)),
                Index(("k",)),
                AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward"),
            ),
        )

        rows = {r["t"]: (r[extra], r["rv"]) for r in result.collect()}
        assert rows == {10: ("a", 1), 20: ("b", 2)}

    @pytest.mark.parametrize("extra", ["_mloda_r_rv", "_mloda_r0_rv"])
    def test_right_column_named_like_renamed_column_keeps_positional_values(
        self, spark_session: Any, extra: str
    ) -> None:
        left_data = spark_session.createDataFrame([{"k": 1, "t": 10, "lv": 100}])
        right_data = spark_session.createDataFrame([(1, 5, 7, 8)], ["k", "t", "rv", extra])

        result = SparkMergeEngine(spark_session).merge(
            left_data,
            right_data,
            make_merge_link(
                JoinType.ASOF,
                Index(("k",)),
                Index(("k",)),
                AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward"),
            ),
        )

        rows = result.collect()
        assert len(rows) == 1
        assert rows[0]["rv"] == 7
        assert rows[0][extra] == 8

    def test_right_column_case_folds_into_rename_prefix_keeps_values(self, spark_session: Any) -> None:
        left_data = spark_session.createDataFrame([(1, 10, 100, "left")], ["k", "t", "lv", "_mloda_r0_é"])
        right_data = spark_session.createDataFrame([(1, 5, "right")], ["k", "t", "É"])

        result = SparkMergeEngine(spark_session).merge(
            left_data,
            right_data,
            make_merge_link(
                JoinType.ASOF,
                Index(("k",)),
                Index(("k",)),
                AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward"),
            ),
        )

        rows = result.collect()
        assert len(rows) == 1
        assert rows[0]["_mloda_r0_é"] == "left"
        assert rows[0]["É"] == "right"

    @pytest.mark.parametrize("left_name,right_name", [("val", "Val"), ("é", "É")])
    def test_case_only_output_collision_raises(self, spark_session: Any, left_name: str, right_name: str) -> None:
        left_data = spark_session.createDataFrame([{"k": 1, "t": 10, left_name: 1}])
        right_data = spark_session.createDataFrame([{"k": 1, "t": 5, right_name: 2}])

        with pytest.raises(ValueError, match="rename"):
            SparkMergeEngine(spark_session).merge(
                left_data,
                right_data,
                make_merge_link(
                    JoinType.ASOF,
                    Index(("k",)),
                    Index(("k",)),
                    AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward"),
                ),
            )

    def test_case_only_output_collision_kept_when_case_sensitive(self, spark_case_sensitive: Any) -> None:
        spark = spark_case_sensitive
        left_data = spark.createDataFrame([{"k": 1, "t": 10, "val": 1}])
        right_data = spark.createDataFrame([{"k": 1, "t": 5, "Val": 2}])

        result = SparkMergeEngine(spark).merge(
            left_data,
            right_data,
            make_merge_link(
                JoinType.ASOF,
                Index(("k",)),
                Index(("k",)),
                AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward"),
            ),
        )

        rows = result.collect()
        assert len(rows) == 1
        assert {"val", "Val"} <= set(result.columns)
        assert rows[0]["val"] == 1
        assert rows[0]["Val"] == 2


class TestSparkNameFold:
    """spark_name_fold reads spark.sql.caseSensitive; testable with a stub, no session needed."""

    @staticmethod
    def _stub(value: Any) -> Any:
        conf = SimpleNamespace(get=lambda key, *a: value)
        return SimpleNamespace(sparkSession=SimpleNamespace(conf=conf))

    def test_case_insensitive_folds_to_lower(self) -> None:
        assert spark_name_fold(self._stub("false"))("ValÉ") == "valé"

    @pytest.mark.parametrize("value", ["true", "TRUE", " true "])
    def test_case_sensitive_is_identity(self, value: str) -> None:
        assert spark_name_fold(self._stub(value))("ValÉ") == "ValÉ"


class TestSparkAsofMergeEngineSuite(AsofMergeEngineSuite):
    adapter_class = SparkAdapter
    switched_off = {"test_timedelta_tolerance_duration": Cause.NOT_IMPLEMENTED}

    @pytest.mark.skip(reason="Spark does not treat a day-time interval column as an ordered as-of time column")
    def test_timedelta_tolerance_duration(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...

    @pytest.mark.parametrize(
        ("left_t", "right_t"),
        [
            pytest.param(
                ["2025-03-09T02:30:00", "2025-03-09T04:00:00"],
                ["2025-03-09T01:30:00", "2025-03-09T03:30:00"],
                id="wall_across_the_new_york_gap",
            ),
            pytest.param(["2025-03-09", "2025-03-11"], ["2025-03-08", "2025-03-10"], id="date"),
            pytest.param(
                ["2025-03-09T12:00:00+02:00", "2025-03-09T13:00:00+02:00"],
                ["2025-03-09T09:30:00Z", "2025-03-09T10:30:00Z"],
                id="instant_offsets",
            ),
        ],
    )
    def test_coerce_under_a_non_utc_session_zone_keeps_the_text_and_the_order(
        self,
        adapter: FrameworkAdapter,
        merge_engine: Any,
        spark_non_utc_timezone: Any,
        left_t: list[str],
        right_t: list[str],
    ) -> None:
        """The session zone changes neither the parsed order nor the text kept in the result."""
        left = self.frame(
            adapter, "zone_left", TypedTestData({"k": (_S, ["a", "a"]), "t": (_S, left_t), "lv": (_I, [1, 2])})
        )
        right = self.frame(
            adapter, "zone_right", TypedTestData({"k": (_S, ["a", "a"]), "t": (_S, right_t), "rv": (_D, [1.0, 2.0])})
        )
        cfg = AsOfJoinConfig(
            left_time_column="t", right_time_column="t", direction="backward", coerce_time_columns=True
        )

        rows = self.rows(
            adapter, merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        )
        rows.sort(key=lambda r: r["lv"])

        assert [r["rv"] for r in rows] == [1.0, 2.0]
        assert [r["t"] for r in rows] == left_t
        assert set(rows[0]) == {"k", "t", "lv", "rv"}

    @pytest.fixture
    def adapter(self, spark_session: Any) -> Iterator[FrameworkAdapter]:
        """SparkAdapter borrows the active session, so spark_session must exist first."""
        spark_adapter = self.adapter_class()
        with spark_adapter:
            yield spark_adapter
