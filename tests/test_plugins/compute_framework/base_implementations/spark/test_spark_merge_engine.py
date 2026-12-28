"""
Spark Merge Engine Tests

This module contains comprehensive tests for the Spark merge engine implementation.

Requirements:
- PySpark must be installed (pip install pyspark)
- Java 17+ must be installed and JAVA_HOME environment variable must be set

Environment Setup:
- JAVA_HOME: Must point to a valid Java installation

Test Coverage:
- Join types and multi-index through the shared MergeEngineSuite host
- Column conflict handling
- Join logic with same and different column names

The tests use a shared SparkSession fixture to avoid Java gateway conflicts and
ensure proper resource management across all test methods.
"""

from collections.abc import Iterator
from typing import Any
import pytest
from mloda._testing.compute_framework.merge_suite import MergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import FrameworkAdapter, SparkAdapter
from mloda.user import Index, JoinType
from mloda_plugins.compute_framework.base_implementations.spark.spark_merge_engine import SparkMergeEngine

# Import shared fixtures and availability flags from conftest.py
from tests.test_plugins.compute_framework.base_implementations.spark.conftest import (
    PYSPARK_AVAILABLE,
    SKIP_REASON,
)

import logging

logger = logging.getLogger(__name__)


def _frame(spark: Any, names: list[str], *rows: tuple[int | None, ...]) -> Any:
    """Integer frame whose names may repeat or hold dots."""
    schema = ", ".join(f"c{i} bigint" for i in range(len(names)))
    return spark.createDataFrame(list(rows), schema).toDF(*names)


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason=SKIP_REASON or "PySpark is not available")
class TestSparkMergeEngine:
    def test_check_import(self) -> None:
        """Test that check_import works correctly."""
        merge_engine = SparkMergeEngine()
        # Should not raise an exception if PySpark is available
        merge_engine.check_import()

    def test_merge_append(self, spark_session: Any) -> None:
        """Test append (union all) functionality."""
        left_data = spark_session.createDataFrame([{"idx": 1, "col1": "a"}, {"idx": 3, "col1": "b"}])
        right_data = spark_session.createDataFrame([{"idx": 1, "col2": "x"}, {"idx": 2, "col2": "z"}])
        idx = Index(("idx",))

        merge_engine = SparkMergeEngine(spark_session)
        result = merge_engine.merge_append(left_data, right_data, idx, idx)

        assert result is not None
        result_count = result.count()
        assert result_count == 4  # 2 + 2 rows

    def test_merge_union(self, spark_session: Any) -> None:
        """Test union (with deduplication) functionality."""
        left_data = spark_session.createDataFrame([{"idx": 1, "col1": "a"}, {"idx": 3, "col1": "b"}])
        right_data = spark_session.createDataFrame([{"idx": 1, "col2": "x"}, {"idx": 2, "col2": "z"}])
        idx = Index(("idx",))

        merge_engine = SparkMergeEngine(spark_session)
        result = merge_engine.merge_union(left_data, right_data, idx, idx)

        assert result is not None
        result_count = result.count()
        # Should be <= 4 due to deduplication
        assert result_count <= 4

    def test_join_logic_same_column_names(self, spark_session: Any) -> None:
        """Test join logic when both tables have the same column name."""
        left_data = spark_session.createDataFrame([{"idx": 1, "col1": "a"}, {"idx": 3, "col1": "b"}])
        right_data = spark_session.createDataFrame([{"idx": 1, "col2": "x"}, {"idx": 2, "col2": "z"}])
        idx = Index(("idx",))

        merge_engine = SparkMergeEngine(spark_session)
        result = merge_engine._join_logic("inner", left_data, right_data, idx, idx)

        assert result is not None
        assert result.count() == 1

    def test_join_logic_different_column_names(self, spark_session: Any) -> None:
        """Test join logic when tables have different column names."""
        # Create data with different index column names
        left_data_diff = spark_session.createDataFrame([{"left_idx": 1, "col1": "a"}, {"left_idx": 3, "col1": "b"}])
        right_data_diff = spark_session.createDataFrame([{"right_idx": 1, "col2": "x"}, {"right_idx": 2, "col2": "z"}])

        left_idx = Index(("left_idx",))
        right_idx = Index(("right_idx",))

        merge_engine = SparkMergeEngine(spark_session)
        result = merge_engine._join_logic("inner", left_data_diff, right_data_diff, left_idx, right_idx)

        assert result is not None
        assert result.count() == 1

    def test_merge_swapped_key_names_of_differing_types(self, spark_session: Any) -> None:
        """An outer join keeps the left columns and their types when a swapped name differs in type."""
        left = spark_session.createDataFrame([(1, "x", 1), (2, "y", 2)], "a bigint, b string, x bigint")
        right = spark_session.createDataFrame([(2, "y", 2), (3, "z", 3)], "b bigint, a string, y bigint")
        link = make_merge_link(JoinType.OUTER, Index(("a", "b")), Index(("b", "a")))

        result = SparkMergeEngine(spark_session).merge(left, right, link)

        assert result.columns == ["a", "b", "x", "y"]
        assert dict(result.dtypes)["a"] == "bigint"
        assert dict(result.dtypes)["b"] == "string"
        assert sorted((tuple(row) for row in result.collect()), key=lambda row: row[3] or 0) == [
            (1, "x", 1, None),
            (2, "y", 2, 2),
            (None, None, None, 3),
        ]

    def test_merge_swapped_key_names_of_mixed_numeric_types(self, spark_session: Any) -> None:
        """A right-only row of an outer join is filled from the right across bigint and double."""
        left = spark_session.createDataFrame([(1, 1.0, 1), (2, 2.0, 2)], "a bigint, b double, x bigint")
        right = spark_session.createDataFrame([(2, 2.0, 2), (3, 4.0, 3)], "b bigint, a double, y bigint")
        link = make_merge_link(JoinType.OUTER, Index(("a", "b")), Index(("b", "a")))

        result = SparkMergeEngine(spark_session).merge(left, right, link)

        assert result.columns == ["a", "b", "x", "y"]
        assert sorted((tuple(row) for row in result.collect()), key=lambda row: row[3] or 0) == [
            (1.0, 1.0, 1, None),
            (2.0, 2.0, 2, 2),
            (4.0, 3.0, None, 3),
        ]

    def test_merge_equal_indexes_with_a_repeated_name(self, spark_session: Any) -> None:
        left = spark_session.createDataFrame([(1, 10), (2, 20)], "k bigint, lv bigint")
        right = spark_session.createDataFrame([(1, 30), (3, 40)], "k bigint, rv bigint")
        link = make_merge_link(JoinType.OUTER, Index(("k", "k")), Index(("k", "k")))

        result = SparkMergeEngine(spark_session).merge(left, right, link)

        assert result.columns == ["k", "lv", "rv"]
        assert sorted(tuple(row) for row in result.collect()) == [(1, 10, 30), (2, 20, None), (3, None, 40)]

    @pytest.mark.parametrize(
        ("left_names", "right_names", "right_keys"),
        [
            (["a", "b", "v"], ["a", "b", "v"], ("a", "b")),
            (["a", "b", "v"], ["c", "d", "v"], ("c", "d")),
            (["a", "b", "v"], ["c", "d", "a"], ("c", "d")),
            (["a", "b", "v", "v"], ["c", "d", "w"], ("c", "d")),
        ],
        ids=["equal_indexes", "shared_payload", "left_key_as_right_payload", "repeated_payload"],
    )
    def test_merge_keeps_shared_names_from_both_sides(
        self, spark_session: Any, left_names: list[str], right_names: list[str], right_keys: tuple[str, str]
    ) -> None:
        left_row = (1, 2, *range(10, 8 + len(left_names)))
        right_row = (1, 2, *range(20, 18 + len(right_names)))
        left = _frame(spark_session, left_names, left_row)
        right = _frame(spark_session, right_names, right_row)
        link = make_merge_link(JoinType.INNER, Index(("a", "b")), Index(right_keys))

        result = SparkMergeEngine(spark_session).merge(left, right, link)

        expected = list(zip(left_names, left_row))
        # Equal key names come back once.
        skipped = 2 if right_keys == ("a", "b") else 0
        expected += list(zip(right_names, right_row))[skipped:]
        assert [sorted(zip(result.columns, row)) for row in result.collect()] == [sorted(expected)]

    @pytest.mark.parametrize(
        ("left_keys", "right_keys", "columns", "rows"),
        [
            (
                ("parent",),
                ("child",),
                ["child", "parent", "grp", "parent", "grp"],
                [(1, 2, 7, 3, 7), (2, 3, 7, None, 7)],
            ),
            (
                ("parent", "grp"),
                ("child", "grp"),
                ["child", "parent", "grp", "parent"],
                [(1, 2, 7, 3), (2, 3, 7, None)],
            ),
        ],
        ids=["single_key", "multi_key"],
    )
    def test_merge_same_lineage_on_differing_key_names(
        self,
        spark_session: Any,
        left_keys: tuple[str, ...],
        right_keys: tuple[str, ...],
        columns: list[str],
        rows: list[tuple[int | None, ...]],
    ) -> None:
        data = _frame(spark_session, ["child", "parent", "grp"], (1, 2, 7), (2, 3, 7), (3, None, 7))
        link = make_merge_link(JoinType.INNER, Index(left_keys), Index(right_keys))

        result = SparkMergeEngine(spark_session).merge(data, data, link)

        assert result.columns == columns
        assert sorted(tuple(row) for row in result.collect()) == rows

    @pytest.mark.parametrize(
        ("left_names", "right_names", "left_keys", "right_keys"),
        [
            (["k.a", "k`b", "lv"], ["r.a", "r`b", "rv"], ("k.a", "k`b"), ("r.a", "r`b")),
            (["k.a", "k`b", "lv"], ["k.a", "k`b", "rv"], ("k.a", "k`b"), ("k.a", "k`b")),
            (["Id", "B", "lv"], ["RID", "rb", "rv"], ("id", "b"), ("rid", "RB")),
            (["key", "b", "KEY"], ["c", "d", "rv"], ("key", "b"), ("c", "d")),
        ],
        ids=["dot_and_backtick", "dot_and_backtick_equal_indexes", "case_folded", "exact_name_wins"],
    )
    def test_merge_multi_key_binds_key_names(
        self,
        spark_session: Any,
        left_names: list[str],
        right_names: list[str],
        left_keys: tuple[str, str],
        right_keys: tuple[str, str],
    ) -> None:
        left = _frame(spark_session, left_names, (1, 2, 10), (3, 4, 30))
        right = _frame(spark_session, right_names, (1, 2, 20), (3, 5, 40))
        link = make_merge_link(JoinType.INNER, Index(left_keys), Index(right_keys))

        result = SparkMergeEngine(spark_session).merge(left, right, link)

        right_values = [20] if left_keys == right_keys else [1, 2, 20]
        assert [sorted(row) for row in result.collect()] == [sorted([1, 2, 10, *right_values])]

    @pytest.mark.parametrize(
        ("left_names", "right_names", "left_keys", "right_keys", "key", "side"),
        [
            (["a", "b"], ["c", "d"], ("a", "nokey"), ("c", "d"), "nokey", "left"),
            (["a", "b"], ["c", "d"], ("a", "b"), ("c", "nokey"), "nokey", "right"),
            (["Dup", "DUP", "b"], ["c", "d"], ("dup", "b"), ("c", "d"), "dup", "left"),
            (["a", "b"], ["Dup", "DUP", "d"], ("a", "b"), ("dup", "d"), "dup", "right"),
        ],
        ids=["missing_left", "missing_right", "ambiguous_left", "ambiguous_right"],
    )
    def test_merge_multi_key_unresolved_key_raises(
        self,
        spark_session: Any,
        left_names: list[str],
        right_names: list[str],
        left_keys: tuple[str, str],
        right_keys: tuple[str, str],
        key: str,
        side: str,
    ) -> None:
        left = _frame(spark_session, left_names, tuple(range(len(left_names))))
        right = _frame(spark_session, right_names, tuple(range(len(right_names))))
        link = make_merge_link(JoinType.INNER, Index(left_keys), Index(right_keys))

        with pytest.raises(ValueError, match=rf"(?is)(?=.*\b{key}\b)(?=.*\b{side}\b)"):
            SparkMergeEngine(spark_session).merge(left, right, link)

    def test_merge_multi_key_case_difference_is_missing_when_case_sensitive(self, spark_case_sensitive: Any) -> None:
        left = _frame(spark_case_sensitive, ["ID", "b"], (1, 2))
        right = _frame(spark_case_sensitive, ["c", "d"], (1, 2))
        link = make_merge_link(JoinType.INNER, Index(("id", "b")), Index(("c", "d")))

        with pytest.raises(ValueError, match=r"(?is)(?=.*\bid\b)(?=.*\bleft\b)"):
            SparkMergeEngine(spark_case_sensitive).merge(left, right, link)


class TestSparkMergeEngineSuite(MergeEngineSuite):
    adapter_class = SparkAdapter
    pins_shared_keys = True

    @pytest.fixture
    def adapter(self, spark_session: Any) -> Iterator[FrameworkAdapter]:
        """SparkAdapter borrows the active session, so spark_session must exist first."""
        spark_adapter = self.adapter_class()
        with spark_adapter:
            yield spark_adapter
