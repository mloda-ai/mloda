from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from typing import Any
import pytest

from mloda._testing.compute_framework.merge_suite import MergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import PolarsAdapter
from mloda.provider import Cause
from mloda.user import JoinType
from mloda.user import Index
from mloda_plugins.compute_framework.base_implementations.polars.polars_merge_engine import PolarsMergeEngine
from mloda_plugins.compute_framework.base_implementations.polars.polars_lazy_merge_engine import PolarsLazyMergeEngine

import logging

logger = logging.getLogger(__name__)

try:
    import polars as pl
except ImportError:
    logger.warning("Polars is not installed. Some tests will be skipped.")
    pl = None  # type: ignore


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
class TestPolarsMergeEngine:
    """Unit tests for the PolarsMergeEngine class."""

    @pytest.fixture
    def left_data(self) -> Any:
        """Create sample left dataset."""
        return pl.DataFrame({"idx": [1, 3], "col1": ["a", "b"]})

    @pytest.fixture
    def right_data(self) -> Any:
        """Create sample right dataset."""
        return pl.DataFrame({"idx": [1, 2], "col2": ["x", "z"]})

    def test_check_import(self) -> None:
        """Test that check_import passes without errors."""
        engine = PolarsMergeEngine()
        engine.check_import()  # Should not raise any exception

    def test_merge_inner(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test inner join."""
        engine = PolarsMergeEngine()
        result = engine.merge_inner(left_data, right_data, index_obj, index_obj)

        expected = pl.DataFrame({"idx": [1], "col1": ["a"], "col2": ["x"]})
        assert result.equals(expected)

    def test_merge_left(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test left join."""
        engine = PolarsMergeEngine()
        result = engine.merge_left(left_data, right_data, index_obj, index_obj)

        expected = pl.DataFrame({"idx": [1, 3], "col1": ["a", "b"], "col2": ["x", None]})
        assert result.equals(expected)

    def test_merge_right(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test right join."""
        engine = PolarsMergeEngine()
        result = engine.merge_right(left_data, right_data, index_obj, index_obj)

        expected = pl.DataFrame({"idx": [1, 2], "col1": ["a", None], "col2": ["x", "z"]})
        assert result.equals(expected)

    def test_merge_full_outer(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test outer join."""
        engine = PolarsMergeEngine()
        result = engine.merge_full_outer(left_data, right_data, index_obj, index_obj)

        # Sort by idx for consistent comparison
        result_sorted = result.sort("idx")
        expected = pl.DataFrame({"idx": [1, 2, 3], "col1": ["a", None, "b"], "col2": ["x", "z", None]})
        assert result_sorted.equals(expected)

    def test_merge_append(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test append operation."""
        engine = PolarsMergeEngine()
        result = engine.merge_append(left_data, right_data, index_obj, index_obj)

        expected = pl.concat([left_data, right_data], how="diagonal")
        assert result.equals(expected)

    def test_merge_union(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test union operation (removes duplicates)."""
        engine = PolarsMergeEngine()
        result = engine.merge_union(left_data, right_data, index_obj, index_obj)

        expected = pl.concat([left_data, right_data], how="diagonal").unique()
        # Sort both for consistent comparison
        result_sorted = result.sort(["idx", "col1", "col2"])
        expected_sorted = expected.sort(["idx", "col1", "col2"])
        assert result_sorted.equals(expected_sorted)

    def test_merge_with_different_join_columns(self) -> None:
        """Test merge with different column names for join."""
        left_data = pl.DataFrame({"left_id": [1, 2], "col1": ["a", "b"]})
        right_data = pl.DataFrame({"right_id": [1, 3], "col2": ["x", "z"]})

        left_index = Index(("left_id",))
        right_index = Index(("right_id",))

        engine = PolarsMergeEngine()
        result = engine.merge_inner(left_data, right_data, left_index, right_index)

        expected = pl.DataFrame({"left_id": [1], "col1": ["a"], "right_id": [1], "col2": ["x"]})
        assert result.equals(expected)

    def test_merge_left_with_different_join_columns(self) -> None:
        """Left join with different key names must keep both keys with correct null semantics.

        The unmatched left row (left_id=3) has no right match, so right_id must be None.
        The current implementation fabricates right_id by aliasing the left key, wrongly
        producing right_id=3 for that row.
        """
        left_data = pl.DataFrame({"left_id": [1, 3], "col1": ["a", "b"]})
        right_data = pl.DataFrame({"right_id": [1, 2], "col2": ["x", "z"]})

        left_index = Index(("left_id",))
        right_index = Index(("right_id",))

        engine = PolarsMergeEngine()
        result = engine.merge_left(left_data, right_data, left_index, right_index)

        result_sorted = result.sort(["left_id", "right_id"], nulls_last=True)
        expected = pl.DataFrame(
            {
                "left_id": [1, 3],
                "col1": ["a", "b"],
                "right_id": [1, None],
                "col2": ["x", None],
            }
        )
        assert result_sorted.equals(expected)

    def test_merge_right_with_different_join_columns(self) -> None:
        """Right join with different key names must preserve right-only keys.

        The right-only key (right_id=2) has no left match, so left_id/col1 must be None
        while right_id=2 is retained. The current implementation crashes on this join.
        """
        left_data = pl.DataFrame({"left_id": [1, 3], "col1": ["a", "b"]})
        right_data = pl.DataFrame({"right_id": [1, 2], "col2": ["x", "z"]})

        left_index = Index(("left_id",))
        right_index = Index(("right_id",))

        engine = PolarsMergeEngine()
        result = engine.merge_right(left_data, right_data, left_index, right_index)

        result_sorted = result.sort(["left_id", "right_id"], nulls_last=True)
        expected = pl.DataFrame(
            {
                "left_id": [1, None],
                "col1": ["a", None],
                "right_id": [1, 2],
                "col2": ["x", "z"],
            }
        )
        assert result_sorted.equals(expected)

    def test_merge_full_outer_with_different_join_columns(self) -> None:
        """Full outer join with different key names must keep both keys with correct null semantics.

        Result contains an unmatched-left row (right_id=None) and a right-only row
        (left_id=None, right_id=2). The current implementation produces wrong key values.
        """
        left_data = pl.DataFrame({"left_id": [1, 3], "col1": ["a", "b"]})
        right_data = pl.DataFrame({"right_id": [1, 2], "col2": ["x", "z"]})

        left_index = Index(("left_id",))
        right_index = Index(("right_id",))

        engine = PolarsMergeEngine()
        result = engine.merge_full_outer(left_data, right_data, left_index, right_index)

        result_sorted = result.sort(["left_id", "right_id"], nulls_last=True)
        expected = pl.DataFrame(
            {
                "left_id": [1, 3, None],
                "col1": ["a", "b", None],
                "right_id": [1, None, 2],
                "col2": ["x", None, "z"],
            }
        )
        assert result_sorted.equals(expected)

    def test_merge_with_empty_datasets(self, index_obj: Any) -> None:
        """Test merge operations with empty datasets."""
        engine = PolarsMergeEngine()
        empty_df = pl.DataFrame({"idx": [], "col": []})
        non_empty_df = pl.DataFrame({"idx": [1], "col": ["a"]})

        # Empty left
        result = engine.merge_inner(empty_df, non_empty_df, index_obj, index_obj)
        assert len(result) == 0
        assert result.columns == ["idx", "col"]

        # Empty right
        result = engine.merge_inner(non_empty_df, empty_df, index_obj, index_obj)
        assert len(result) == 0
        assert result.columns == ["idx", "col"]

        # Both empty
        result = engine.merge_inner(empty_df, empty_df, index_obj, index_obj)
        assert len(result) == 0
        assert result.columns == ["idx", "col"]

        # Both empty, differing key dtypes: the left dtype wins unless it is Null.
        for left_dtype, right_dtype, key_dtype in (
            (pl.Null, pl.Int64, pl.Int64),
            (pl.Int64, pl.Null, pl.Int64),
            (pl.Int32, pl.Int64, pl.Int32),
        ):
            left = pl.DataFrame(schema={"idx": left_dtype, "lv": pl.String})
            right = pl.DataFrame(schema={"idx": right_dtype, "rv": pl.String})
            result = engine.merge_inner(left, right, index_obj, index_obj)
            assert result.schema == pl.Schema({"idx": key_dtype, "lv": pl.String, "rv": pl.String})
            assert len(result) == 0

        # Both empty, two keys with the Null side differing per key.
        left = pl.DataFrame(schema={"a": pl.Null, "b": pl.Int64})
        right = pl.DataFrame(schema={"a": pl.Int64, "b": pl.Null})
        index = Index(("a", "b"))
        result = engine.merge_inner(left, right, index, index)
        assert result.schema == pl.Schema({"a": pl.Int64, "b": pl.Int64})
        assert len(result) == 0

    def test_merge_left_with_empty_right(self, index_obj: Any) -> None:
        """Left join against an empty right side must keep all left rows, right cols null."""
        left_data = pl.DataFrame({"idx": [1, 2, 3], "col1": ["a", "b", "c"]})
        right_data = pl.DataFrame({"idx": [], "col2": []})

        engine = PolarsMergeEngine()
        result = engine.merge_left(left_data, right_data, index_obj, index_obj)

        assert len(result) == 3
        result_sorted = result.sort("idx")
        assert result_sorted["idx"].to_list() == [1, 2, 3]
        assert result_sorted["col1"].to_list() == ["a", "b", "c"]
        assert result_sorted["col2"].to_list() == [None, None, None]

    def test_merge_right_with_empty_left(self, index_obj: Any) -> None:
        """Right join against an empty left side must keep all right rows, left cols null."""
        left_data = pl.DataFrame({"idx": [], "col1": []})
        right_data = pl.DataFrame({"idx": [1, 2, 3], "col2": ["x", "y", "z"]})

        engine = PolarsMergeEngine()
        result = engine.merge_right(left_data, right_data, index_obj, index_obj)

        assert len(result) == 3
        result_sorted = result.sort("idx")
        assert result_sorted["idx"].to_list() == [1, 2, 3]
        assert result_sorted["col2"].to_list() == ["x", "y", "z"]
        assert result_sorted["col1"].to_list() == [None, None, None]

    def test_merge_full_outer_with_empty_right(self, index_obj: Any) -> None:
        """Full outer join with an empty right side must keep all left rows, right cols null."""
        left_data = pl.DataFrame({"idx": [1, 2, 3], "col1": ["a", "b", "c"]})
        right_data = pl.DataFrame({"idx": [], "col2": []})

        engine = PolarsMergeEngine()
        result = engine.merge_full_outer(left_data, right_data, index_obj, index_obj)

        assert len(result) == 3
        result_sorted = result.sort("idx")
        assert result_sorted["idx"].to_list() == [1, 2, 3]
        assert result_sorted["col1"].to_list() == ["a", "b", "c"]
        assert result_sorted["col2"].to_list() == [None, None, None]

    def test_merge_full_outer_with_empty_left(self, index_obj: Any) -> None:
        """Full outer join with an empty left side must keep all right rows, left cols null."""
        left_data = pl.DataFrame({"idx": [], "col1": []})
        right_data = pl.DataFrame({"idx": [1, 2, 3], "col2": ["x", "y", "z"]})

        engine = PolarsMergeEngine()
        result = engine.merge_full_outer(left_data, right_data, index_obj, index_obj)

        assert len(result) == 3
        result_sorted = result.sort("idx")
        assert result_sorted["idx"].to_list() == [1, 2, 3]
        assert result_sorted["col2"].to_list() == ["x", "y", "z"]
        assert result_sorted["col1"].to_list() == [None, None, None]

    def test_merge_inner_with_untyped_empty_side_returns_all_columns(self, index_obj: Any) -> None:
        """Inner join with an untyped empty side gives 0 rows and the columns of both sides."""
        left_data = pl.DataFrame({"idx": [1, 2, 3], "col1": ["a", "b", "c"]})
        right_data = pl.DataFrame({"idx": [], "col2": []})

        engine = PolarsMergeEngine()

        result = engine.merge_inner(left_data, right_data, index_obj, index_obj)
        assert len(result) == 0
        assert result.columns == ["idx", "col1", "col2"]

        result = engine.merge_inner(right_data, left_data, index_obj, index_obj)
        assert len(result) == 0
        assert result.columns == ["idx", "col2", "col1"]

    def test_merge_with_complex_data(self) -> None:
        """Test merge with more complex data structures."""
        left_data = pl.DataFrame({"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]})

        right_data = pl.DataFrame(
            {"id": [1, 2, 4], "city": ["New York", "London", "Tokyo"], "country": ["USA", "UK", "Japan"]}
        )

        index_obj = Index(("id",))
        engine = PolarsMergeEngine()

        # Test inner join
        result = engine.merge_inner(left_data, right_data, index_obj, index_obj)
        expected = pl.DataFrame(
            {
                "id": [1, 2],
                "name": ["Alice", "Bob"],
                "age": [25, 30],
                "city": ["New York", "London"],
                "country": ["USA", "UK"],
            }
        )
        assert result.equals(expected)

    def test_merge_with_null_values(self) -> None:
        """Test merge operations with null values in join columns."""
        left_data = pl.DataFrame({"id": [1, None], "col1": ["a", "b"]})
        right_data = pl.DataFrame({"id": [1, None], "col2": ["x", "y"]})

        index_obj = Index(("id",))
        engine = PolarsMergeEngine()

        result = engine.merge_inner(left_data, right_data, index_obj, index_obj)
        expected = pl.DataFrame({"id": [1, None], "col1": ["a", "b"], "col2": ["x", "y"]})
        assert result.equals(expected)

    def test_join_logic_integration(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test that join_logic method works correctly."""
        engine = PolarsMergeEngine()

        # Test inner join through join_logic
        result = engine.join_logic("inner", left_data, right_data, index_obj, index_obj, JoinType.INNER)
        expected = pl.DataFrame({"idx": [1], "col1": ["a"], "col2": ["x"]})
        assert result.equals(expected)

    def test_merge_method_integration(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test the main merge method that dispatches to specific join types."""
        engine = PolarsMergeEngine()

        # Test all join types through the main merge method
        result = engine.merge(left_data, right_data, make_merge_link(JoinType.INNER, index_obj, index_obj))
        expected = pl.DataFrame({"idx": [1], "col1": ["a"], "col2": ["x"]})
        assert result.equals(expected)

        result = engine.merge(left_data, right_data, make_merge_link(JoinType.LEFT, index_obj, index_obj))
        expected = pl.DataFrame({"idx": [1, 3], "col1": ["a", "b"], "col2": ["x", None]})
        assert result.equals(expected)

    def test_pl_concat_static_method(self) -> None:
        """Test the static pl_concat method."""
        concat_func = PolarsMergeEngine.pl_concat()

        df1 = pl.DataFrame({"a": [1, 2]})
        df2 = pl.DataFrame({"a": [3, 4]})

        result = concat_func([df1, df2])
        expected = pl.DataFrame({"a": [1, 2, 3, 4]})
        assert result.equals(expected)

    @pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
    @pytest.mark.parametrize("jointype", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER])
    def test_merge_partly_shared_keys_keeps_left_payload(self, jointype: JoinType, lazy: bool) -> None:
        """A shared payload and a left 'k_right' column keep the left values, with no extra suffixed column."""
        left = pl.DataFrame({"k": [1, 2], "l2": [10, 20], "v": [100, 200], "k_right": [7, 8]})
        right = pl.DataFrame({"k": [2, 3], "r2": [20, 30], "v": [900, 901], "v_right_": [70, 80]})
        engine = PolarsLazyMergeEngine() if lazy else PolarsMergeEngine()
        link = make_merge_link(jointype, Index(("k", "l2")), Index(("k", "r2")))

        result = engine.merge(left.lazy() if lazy else left, right.lazy() if lazy else right, link)
        if lazy:
            result = result.collect()

        matched = {"k": 2, "l2": 20, "v": 200, "k_right": 8, "r2": 20, "v_right_": 70}
        left_only = {"k": 1, "l2": 10, "v": 100, "k_right": 7, "r2": None, "v_right_": None}
        right_only = {"k": 3, "l2": None, "v": None, "k_right": None, "r2": 30, "v_right_": 80}
        expected = {
            JoinType.INNER: [matched],
            JoinType.LEFT: [left_only, matched],
            JoinType.RIGHT: [matched, right_only],
            JoinType.OUTER: [left_only, matched, right_only],
        }
        assert result.columns == ["k", "l2", "v", "k_right", "r2", "v_right_"]
        assert sorted(result.to_dicts(), key=lambda row: row["k"]) == expected[jointype]

    @pytest.mark.parametrize("shape", ["swapped", "chained"])
    @pytest.mark.parametrize("jointype", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER])
    def test_merge_swapped_key_names(self, jointype: JoinType, shape: str) -> None:
        """(a, b) = (b, a) or (b, c) returns each name once, filled from the side that has the row."""
        other = "a" if shape == "swapped" else "c"
        left = pl.DataFrame({"a": [1, 2], "b": [10, 20], "x": [1, 2]})
        right = pl.DataFrame({"b": [2, 3], other: [20, 30], "y": [2, 3]})
        link = make_merge_link(jointype, Index(("a", "b")), Index(("b", other)))

        result = PolarsMergeEngine().merge(left, right, link)

        # A right join takes the right values of the shared names.
        if shape == "swapped":
            matched = {"a": 2, "b": 20, "x": 2, "y": 2}
            right_matched = {"a": 20, "b": 2, "x": 2, "y": 2}
            left_only = {"a": 1, "b": 10, "x": 1, "y": None}
            right_only = {"a": 30, "b": 3, "x": None, "y": 3}
        else:
            matched = {"a": 2, "b": 20, "c": 20, "x": 2, "y": 2}
            right_matched = {"a": 2, "b": 2, "c": 20, "x": 2, "y": 2}
            left_only = {"a": 1, "b": 10, "c": None, "x": 1, "y": None}
            right_only = {"a": None, "b": 3, "c": 30, "x": None, "y": 3}
        expected = {
            JoinType.INNER: [matched],
            JoinType.LEFT: [left_only, matched],
            JoinType.RIGHT: [right_matched, right_only],
            JoinType.OUTER: [left_only, matched, right_only],
        }
        assert sorted(result.to_dicts(), key=lambda row: row["y"] or 0) == expected[jointype]

    @pytest.mark.parametrize("multi", [False, True], ids=["single_key", "two_keys"])
    @pytest.mark.parametrize("jointype", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER])
    def test_merge_right_key_named_like_left_payload(self, jointype: JoinType, multi: bool) -> None:
        """The shared name comes back once with the left values."""
        left = pl.DataFrame({"id": [1, 2], "id2": [10, 20], "rk": [100, 200], "lv": ["a", "b"]})
        right = pl.DataFrame({"rk": [2, 3], "rk2": [20, 30], "rv": ["y", "z"]})
        left_index = Index(("id", "id2")) if multi else Index(("id",))
        right_index = Index(("rk", "rk2")) if multi else Index(("rk",))

        result = PolarsMergeEngine().merge(left, right, make_merge_link(jointype, left_index, right_index))

        matched = {"id": 2, "id2": 20, "rk": 200, "lv": "b", "rk2": 20, "rv": "y"}
        left_only = {"id": 1, "id2": 10, "rk": 100, "lv": "a", "rk2": None, "rv": None}
        right_only = {"id": None, "id2": None, "rk": None, "lv": None, "rk2": 30, "rv": "z"}
        expected = {
            JoinType.INNER: [matched],
            JoinType.LEFT: [left_only, matched],
            JoinType.RIGHT: [matched, right_only],
            JoinType.OUTER: [left_only, matched, right_only],
        }
        assert sorted(result.to_dicts(), key=lambda row: row["rv"] or "") == expected[jointype]

    def test_merge_repeated_key_name_on_one_side_returns_each_column_once(self) -> None:
        left = pl.DataFrame({"k": [1, 2], "lv": ["a", "b"]})
        right = pl.DataFrame({"k": [1, 3], "r2": [1, 3], "rv": ["x", "z"]})
        link = make_merge_link(JoinType.OUTER, Index(("k", "k")), Index(("k", "r2")))

        result = PolarsMergeEngine().merge(left, right, link)

        assert sorted(result.to_dicts(), key=lambda row: row["k"]) == [
            {"k": 1, "lv": "a", "r2": 1, "rv": "x"},
            {"k": 2, "lv": "b", "r2": None, "rv": None},
            {"k": 3, "lv": None, "r2": 3, "rv": "z"},
        ]

    @pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
    def test_merge_swapped_key_names_of_differing_types(self, lazy: bool) -> None:
        """An outer join keeps the left columns and their types when a swapped name differs in type."""
        left = pl.DataFrame({"a": [1, 2], "b": ["x", "y"], "x": [1, 2]})
        right = pl.DataFrame({"b": [2, 3], "a": ["y", "z"], "y": [2, 3]})
        engine = PolarsLazyMergeEngine() if lazy else PolarsMergeEngine()
        link = make_merge_link(JoinType.OUTER, Index(("a", "b")), Index(("b", "a")))

        result = engine.merge(left.lazy() if lazy else left, right.lazy() if lazy else right, link)
        if lazy:
            result = result.collect()

        assert result.columns == ["a", "b", "x", "y"]
        assert result.schema["a"] == pl.Int64
        assert result.schema["b"] == pl.String
        assert sorted(result.to_dicts(), key=lambda row: row["y"] or 0) == [
            {"a": 1, "b": "x", "x": 1, "y": None},
            {"a": 2, "b": "y", "x": 2, "y": 2},
            {"a": None, "b": None, "x": None, "y": 3},
        ]


class TestPolarsMergeEngineMultiIndex(MergeEngineSuite):
    """Test PolarsMergeEngine using the shared merge suite."""

    adapter_class = PolarsAdapter
    unsupported_cases = {"join_overflow": (Cause.BACKEND, "Polars raises when a key overflows nanoseconds")}

    @classmethod
    def alignment_overflow_error_types(cls) -> tuple[type[BaseException], ...]:
        return (TimeValueError,)
