from datetime import UTC, datetime
from zoneinfo import ZoneInfo
from typing import Any
import pytest

from mloda._testing.compute_framework.merge_suite import MergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import FrameworkAdapter, PythonDictAdapter
from mloda.provider import Cause
from mloda.user import JoinType
from mloda.user import Index
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_merge_engine import (
    PythonDictMergeEngine,
)


class TestPythonDictMergeEngine:
    """Unit tests for the PythonDictMergeEngine class."""

    @pytest.fixture
    def left_data(self) -> Any:
        """Create sample columnar left dataset."""
        return {"idx": [1, 3], "col1": ["a", "b"]}

    @pytest.fixture
    def right_data(self) -> Any:
        """Create sample columnar right dataset."""
        return {"idx": [1, 2], "col2": ["x", "z"]}

    def test_merge_inner(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test inner join."""
        engine = PythonDictMergeEngine()
        result = engine.merge_inner(left_data, right_data, index_obj, index_obj)

        assert result == {"idx": [1], "col1": ["a"], "col2": ["x"]}

    def test_merge_left(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test left join."""
        engine = PythonDictMergeEngine()
        result = engine.merge_left(left_data, right_data, index_obj, index_obj)

        assert result == {"idx": [1, 3], "col1": ["a", "b"], "col2": ["x", None]}

    def test_merge_right(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test right join."""
        engine = PythonDictMergeEngine()
        result = engine.merge_right(left_data, right_data, index_obj, index_obj)

        assert result == {"idx": [1, 2], "col2": ["x", "z"], "col1": ["a", None]}

    def test_merge_full_outer(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test outer join."""
        engine = PythonDictMergeEngine()
        result = engine.merge_full_outer(left_data, right_data, index_obj, index_obj)

        assert result == {"idx": [1, 3, 2], "col1": ["a", "b", None], "col2": ["x", None, "z"]}

    def test_merge_append(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test append operation (column-wise concatenation with the union of columns)."""
        engine = PythonDictMergeEngine()
        result = engine.merge_append(left_data, right_data, index_obj, index_obj)

        assert result == {
            "idx": [1, 3, 1, 2],
            "col1": ["a", "b", None, None],
            "col2": [None, None, "x", "z"],
        }

    def test_merge_union(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test union operation (dedupes by full row, not by join key)."""
        engine = PythonDictMergeEngine()
        result = engine.merge_union(left_data, right_data, index_obj, index_obj)

        assert result == {"idx": [1, 3, 1, 2], "col1": ["a", "b", None, None], "col2": [None, None, "x", "z"]}

    def test_merge_with_different_join_columns(self) -> None:
        """Test merge with different column names for join."""
        left_data = {"left_id": [1, 2], "col1": ["a", "b"]}
        right_data = {"right_id": [1, 3], "col2": ["x", "z"]}

        left_index = Index(("left_id",))
        right_index = Index(("right_id",))

        engine = PythonDictMergeEngine()
        result = engine.merge_inner(left_data, right_data, left_index, right_index)

        assert result == {"left_id": [1], "col1": ["a"], "right_id": [1], "col2": ["x"]}

    def test_merge_with_empty_datasets(self, index_obj: Any) -> None:
        """Test merge operations with empty datasets (schema-bearing zero-row frames)."""
        engine = PythonDictMergeEngine()

        # Empty left carries its schema; the right side contributes its columns.
        result = engine.merge_inner({"idx": [], "col1": []}, {"idx": [1], "col": ["a"]}, index_obj, index_obj)
        assert result == {"idx": [], "col1": [], "col": []}

        # Empty right.
        result = engine.merge_inner({"idx": [1], "col": ["a"]}, {"idx": [], "col2": []}, index_obj, index_obj)
        assert result == {"idx": [], "col": [], "col2": []}

        # Both empty.
        result = engine.merge_inner({"idx": []}, {"idx": []}, index_obj, index_obj)
        assert result == {"idx": []}

    def test_merge_with_complex_data(self) -> None:
        """Test merge with more complex data structures."""
        left_data = {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 30, 35],
        }

        right_data = {
            "id": [1, 2, 4],
            "city": ["New York", "London", "Tokyo"],
            "country": ["USA", "UK", "Japan"],
        }

        index_obj = Index(("id",))
        engine = PythonDictMergeEngine()

        result = engine.merge_inner(left_data, right_data, index_obj, index_obj)
        assert result == {
            "id": [1, 2],
            "name": ["Alice", "Bob"],
            "age": [25, 30],
            "city": ["New York", "London"],
            "country": ["USA", "UK"],
        }

    def test_merge_with_none_values(self) -> None:
        """Test merge operations with None values in join columns."""
        left_data = {"id": [1, None], "col1": ["a", "b"]}
        right_data = {"id": [1, None], "col2": ["x", "y"]}

        index_obj = Index(("id",))
        engine = PythonDictMergeEngine()

        result = engine.merge_inner(left_data, right_data, index_obj, index_obj)
        assert result == {"id": [1, None], "col1": ["a", "b"], "col2": ["x", "y"]}

    def test_join_logic_integration(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test that join_logic method works correctly."""
        engine = PythonDictMergeEngine()

        result = engine.join_logic("inner", left_data, right_data, index_obj, index_obj)
        assert result == {"idx": [1], "col1": ["a"], "col2": ["x"]}

        with pytest.raises(ValueError, match="Join type unsupported is not supported"):
            engine.join_logic("unsupported", left_data, right_data, index_obj, index_obj)

    def test_merge_method_integration(self, left_data: Any, right_data: Any, index_obj: Any) -> None:
        """Test the main merge method that dispatches to specific join types."""
        engine = PythonDictMergeEngine()

        result = engine.merge(left_data, right_data, make_merge_link(JoinType.INNER, index_obj, index_obj))
        assert result == {"idx": [1], "col1": ["a"], "col2": ["x"]}

        result = engine.merge(left_data, right_data, make_merge_link(JoinType.LEFT, index_obj, index_obj))
        assert result == {"idx": [1, 3], "col1": ["a", "b"], "col2": ["x", None]}


class TestPythonDictEquiJoinTimezoneGuard:
    """Temporal cross-side timezone guard on python_dict equi-joins.

    python_dict's column_semantics reads temporal/tz from the first non-null value's tzinfo.
    PythonDictMergeEngine sets `column_classifier` to it, so an INNER equi-join whose key is tz-aware on one side and tz-naive
    on the other must raise a ValueError naming the timezone mismatch.
    """

    def test_inner_equi_join_both_naive_succeeds(self) -> None:
        """POSITIVE: both-naive datetime keys are legal and join normally."""
        engine = PythonDictMergeEngine()
        idx = Index(("t",))
        left_data = {"t": [datetime(2021, 1, 1, 12, 0)], "lv": ["a"]}
        right_data = {"t": [datetime(2021, 1, 1, 12, 0)], "rv": ["x"]}
        link = make_merge_link(JoinType.INNER, idx, idx)

        result = engine.merge(left_data, right_data, link)
        assert result == {"t": [datetime(2021, 1, 1, 12, 0)], "lv": ["a"], "rv": ["x"]}

    def test_inner_equi_join_string_key_is_legal(self) -> None:
        """POSITIVE: a non-temporal (string) equi-join key stays unaffected by the guard."""
        engine = PythonDictMergeEngine()
        idx = Index(("k",))
        left_data = {"k": ["a"], "lv": [1]}
        right_data = {"k": ["a"], "rv": [2]}
        link = make_merge_link(JoinType.INNER, idx, idx)

        result = engine.merge(left_data, right_data, link)
        assert result == {"k": ["a"], "lv": [1], "rv": [2]}

    def test_outer_join_with_differing_key_names_keeps_original_datetimes(self) -> None:
        """Alignment compares by instant but the output keeps each side's own datetime values and tzinfo."""
        berlin = ZoneInfo("Europe/Berlin")
        matched = datetime(2025, 6, 1, 8, tzinfo=UTC)
        left_only = datetime(2025, 6, 1, 9, tzinfo=UTC).astimezone(berlin)
        right_only = datetime(2025, 6, 1, 12, tzinfo=UTC)
        left_data = {"ts_l": [matched.astimezone(berlin), left_only], "lv": [1, 2]}
        right_data = {"ts_r": [matched, right_only], "rv": [10, 20]}
        link = make_merge_link(JoinType.OUTER, Index(("ts_l",)), Index(("ts_r",)))

        result = PythonDictMergeEngine().merge(left_data, right_data, link)

        rows = {
            (lv, rv): (tl, tr) for tl, tr, lv, rv in zip(result["ts_l"], result["ts_r"], result["lv"], result["rv"])
        }
        assert set(rows) == {(1, 10), (2, None), (None, 20)}
        assert rows[(1, 10)][0] == matched
        assert rows[(1, 10)][0].tzinfo is berlin
        assert rows[(1, 10)][1].tzinfo is UTC
        assert rows[(2, None)] == (left_only, None)
        assert rows[(2, None)][0].tzinfo is berlin
        assert rows[(None, 20)] == (None, right_only)
        assert rows[(None, 20)][1].tzinfo is UTC


class TestPythonDictMergeEngineOneToMany:
    """One-to-many / many-to-many join semantics pinned against pandas/polars.

    Expected values were cross-checked by running the equivalent join through
    PandasMergeEngine. Row order follows the natural nested-loop order: for each
    left row in order, each matching right row in order.
    """

    def test_inner_one_to_many_expands_duplicate_right_keys(self) -> None:
        """Inner join must emit one row per (left, matching-right) pair, not collapse to the last right row."""
        engine = PythonDictMergeEngine()
        idx = Index(("user_id",))
        left = {"user_id": [1, 2], "name": ["ann", "bob"]}
        right = {"user_id": [1, 1, 2, 2], "amount": [10, 20, 30, 40]}

        result = engine.merge_inner(left, right, idx, idx)

        assert result == {
            "user_id": [1, 1, 2, 2],
            "name": ["ann", "ann", "bob", "bob"],
            "amount": [10, 20, 30, 40],
        }

    def test_left_one_to_many_expands_and_null_fills_unmatched(self) -> None:
        """Left join must expand duplicate right matches and null-fill the unmatched left row."""
        engine = PythonDictMergeEngine()
        idx = Index(("user_id",))
        left = {"user_id": [1, 2, 3], "name": ["ann", "bob", "cat"]}
        right = {"user_id": [1, 1, 2, 2], "amount": [10, 20, 30, 40]}

        result = engine.merge_left(left, right, idx, idx)

        assert result == {
            "user_id": [1, 1, 2, 2, 3],
            "name": ["ann", "ann", "bob", "bob", "cat"],
            "amount": [10, 20, 30, 40, None],
        }

    def test_right_one_to_many_expands_duplicate_left_keys(self) -> None:
        """Right join must emit one row per (matching-left, right) pair, not collapse to the last left row."""
        engine = PythonDictMergeEngine()
        idx = Index(("user_id",))
        left = {"user_id": [1, 1, 2, 2], "amount": [10, 20, 30, 40]}
        right = {"user_id": [1, 2], "name": ["ann", "bob"]}

        result = engine.merge_right(left, right, idx, idx)

        assert result == {
            "user_id": [1, 1, 2, 2],
            "name": ["ann", "ann", "bob", "bob"],
            "amount": [10, 20, 30, 40],
        }

    def test_outer_one_to_many_expands_duplicate_matching_keys(self) -> None:
        """Outer join must expand matched duplicate keys into the full row product."""
        engine = PythonDictMergeEngine()
        idx = Index(("user_id",))
        left = {"user_id": [1, 2], "name": ["ann", "bob"]}
        right = {"user_id": [1, 1, 2, 2], "amount": [10, 20, 30, 40]}

        result = engine.merge_full_outer(left, right, idx, idx)

        assert result == {
            "user_id": [1, 1, 2, 2],
            "name": ["ann", "ann", "bob", "bob"],
            "amount": [10, 20, 30, 40],
        }

    def test_inner_many_to_many_produces_cartesian_product(self) -> None:
        """Many-to-many inner join must produce the full Cartesian product per shared key."""
        engine = PythonDictMergeEngine()
        idx = Index(("k",))
        left = {"k": [1, 1], "l": ["l1", "l2"]}
        right = {"k": [1, 1], "r": ["r1", "r2"]}

        result = engine.merge_inner(left, right, idx, idx)

        assert result == {
            "k": [1, 1, 1, 1],
            "l": ["l1", "l1", "l2", "l2"],
            "r": ["r1", "r2", "r1", "r2"],
        }

    def test_union_dedupes_by_full_row_not_join_key(self) -> None:
        """Union must keep distinct rows sharing a join key and collapse only fully identical rows."""
        engine = PythonDictMergeEngine()
        idx = Index(("user_id",))
        left = {"user_id": [1, 1, 2], "name": ["ann", "amy", "bob"]}
        right = {"user_id": [1, 2, 3], "name": ["ann", "bob", "cat"]}

        result = engine.merge_union(left, right, idx, idx)

        assert result == {
            "user_id": [1, 1, 2, 3],
            "name": ["ann", "amy", "bob", "cat"],
        }


class TestPythonDictMergeEngineMultiIndex(MergeEngineSuite):
    """Test PythonDictMergeEngine using the shared merge suite."""

    adapter_class = PythonDictAdapter
    switched_off = {"test_repeated_join_key_raises": Cause.BACKEND}

    @pytest.mark.skip(reason="A Python dict cannot hold duplicate column names")
    def test_repeated_join_key_raises(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...
