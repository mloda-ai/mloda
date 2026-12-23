from typing import Any
import pytest

from mloda._testing.compute_framework.merge_suite import MergeEngineSuite, make_merge_link
from mloda.provider import Cause
from mloda._testing.framework_adapter import FrameworkAdapter, PyArrowAdapter
from mloda.user import Index, JoinType
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_merge_engine import PyArrowMergeEngine

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestPyArrowMergeEngineHelperColumnCollision:
    """Regression: the different-index-name path must not collide with a user column."""

    def test_merge_inner_different_index_names_with_existing_helper_name(self) -> None:
        """A user column named like the first right-key helper survives, and no helper leaks."""
        left = pa.Table.from_pydict({"left_id": [1, 2, 3], "lval": ["a", "b", "c"]})
        right = pa.Table.from_pydict(
            {
                "right_id": [2, 3, 4],
                "mloda_right_join_key0__": [99, 88, 77],  # user column named like the internal helper
                "rval": ["x", "y", "z"],
            }
        )

        engine = PyArrowMergeEngine()
        result = engine.merge_inner(left, right, Index(("left_id",)), Index(("right_id",)))

        rows = result.to_pylist()
        # Inner join on left_id == right_id matches right_id in {2, 3}
        by_key = {row["left_id"]: row for row in rows}
        assert set(by_key.keys()) == {2, 3}
        # The user's column must survive with its original values per matched row
        assert by_key[2]["mloda_right_join_key0__"] == 99
        assert by_key[3]["mloda_right_join_key0__"] == 88
        # The synthetic join-key helper must NOT leak into the output schema.
        assert set(result.column_names) == {"left_id", "lval", "right_id", "mloda_right_join_key0__", "rval"}

    @pytest.mark.parametrize("jointype", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER])
    def test_merge_differing_keys_with_shared_payload_column(self, jointype: JoinType) -> None:
        """Differing key names plus a SHARED non-key column name must not crash the helper drop.

        Arrow's join result then holds two same-named payload columns, so dropping helpers by
        name would raise ``KeyError: Field "value" exists 2 times``. Dropping by index avoids it,
        and both original key columns must survive.
        """
        left = pa.Table.from_pydict({"lk": [1, 2, 3], "value": ["a", "b", "c"]})
        right = pa.Table.from_pydict({"rk": [1, 2, 4], "value": ["x", "y", "z"]})

        result = PyArrowMergeEngine().merge(left, right, make_merge_link(jointype, Index(("lk",)), Index(("rk",))))

        assert "lk" in result.column_names
        assert "rk" in result.column_names

    @pytest.mark.parametrize("shape", ["swapped", "chained"])
    @pytest.mark.parametrize("jointype", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER])
    def test_merge_swapped_key_names(self, jointype: JoinType, shape: str) -> None:
        """(a, b) = (b, a) or (b, c) returns each name once, filled from the side that has the row."""
        other = "a" if shape == "swapped" else "c"
        left = pa.Table.from_pydict({"a": [1, 2], "b": [10, 20], "x": [1, 2]})
        right = pa.Table.from_pydict({"b": [2, 3], other: [20, 30], "y": [2, 3]})
        link = make_merge_link(jointype, Index(("a", "b")), Index(("b", other)))

        result = PyArrowMergeEngine().merge(left, right, link)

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
        assert sorted(result.column_names) == sorted(matched)
        assert sorted(result.to_pylist(), key=lambda row: row["y"] or 0) == expected[jointype]

    def test_merge_swapped_key_names_of_differing_types(self) -> None:
        """An outer join keeps the left columns and their types when a swapped name differs in type."""
        left = pa.Table.from_pydict({"a": [1, 2], "b": ["x", "y"], "x": [1, 2]})
        right = pa.Table.from_pydict({"b": [2, 3], "a": ["y", "z"], "y": [2, 3]})
        link = make_merge_link(JoinType.OUTER, Index(("a", "b")), Index(("b", "a")))

        result = PyArrowMergeEngine().merge(left, right, link)

        assert sorted(result.column_names) == ["a", "b", "x", "y"]
        assert result.schema.field("a").type == pa.int64()
        assert result.schema.field("b").type == pa.string()
        assert sorted(result.to_pylist(), key=lambda row: row["y"] or 0) == [
            {"a": 1, "b": "x", "x": 1, "y": None},
            {"a": 2, "b": "y", "x": 2, "y": 2},
            {"a": None, "b": None, "x": None, "y": 3},
        ]

    def test_merge_repeated_key_name_on_one_side_returns_each_column_once(self) -> None:
        left = pa.Table.from_pydict({"k": [1, 2], "lv": ["a", "b"]})
        right = pa.Table.from_pydict({"k": [1, 3], "r2": [1, 3], "rv": ["x", "z"]})
        link = make_merge_link(JoinType.OUTER, Index(("k", "k")), Index(("k", "r2")))

        result = PyArrowMergeEngine().merge(left, right, link)

        assert sorted(result.column_names) == ["k", "lv", "r2", "rv"]
        assert sorted(result.to_pylist(), key=lambda row: row["k"]) == [
            {"k": 1, "lv": "a", "r2": 1, "rv": "x"},
            {"k": 2, "lv": "b", "r2": None, "rv": None},
            {"k": 3, "lv": None, "r2": 3, "rv": "z"},
        ]

    @pytest.mark.parametrize("multi", [False, True], ids=["single_key", "two_keys"])
    @pytest.mark.parametrize("jointype", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER])
    def test_merge_right_key_named_like_left_payload(self, jointype: JoinType, multi: bool) -> None:
        """The shared name comes back once with the left values."""
        left = pa.Table.from_pydict({"id": [1, 2], "id2": [10, 20], "rk": [100, 200], "lv": ["a", "b"]})
        right = pa.Table.from_pydict({"rk": [2, 3], "rk2": [20, 30], "rv": ["y", "z"]})
        left_index = Index(("id", "id2")) if multi else Index(("id",))
        right_index = Index(("rk", "rk2")) if multi else Index(("rk",))

        result = PyArrowMergeEngine().merge(left, right, make_merge_link(jointype, left_index, right_index))

        assert sorted(result.column_names) == ["id", "id2", "lv", "rk", "rk2", "rv"]
        matched = {"id": 2, "id2": 20, "rk": 200, "lv": "b", "rk2": 20, "rv": "y"}
        left_only = {"id": 1, "id2": 10, "rk": 100, "lv": "a", "rk2": None, "rv": None}
        right_only = {"id": None, "id2": None, "rk": None, "lv": None, "rk2": 30, "rv": "z"}
        expected = {
            JoinType.INNER: [matched],
            JoinType.LEFT: [left_only, matched],
            JoinType.RIGHT: [matched, right_only],
            JoinType.OUTER: [left_only, matched, right_only],
        }
        assert sorted(result.to_pylist(), key=lambda row: row["rv"] or "") == expected[jointype]


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestPyArrowMergeEngineNestedColumns:
    """Joins must preserve non-key columns of types Arrow's join rejects, not raise ArrowInvalid."""

    @pytest.mark.parametrize("jointype", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER])
    @pytest.mark.parametrize("keys", [("k", "k"), ("lk", "rk")])
    def test_merge_preserves_list_and_struct_columns(self, jointype: JoinType, keys: tuple[str, str]) -> None:
        left_key, right_key = keys
        list_type = pa.list_(pa.string())
        struct_type = pa.struct([("x", pa.int64())])

        left = pa.Table.from_pydict(
            {
                left_key: [1, 2, 3],
                "ls": pa.array([["a"], [], ["c", "d"]], type=list_type),
            }
        )
        right = pa.Table.from_pydict(
            {
                right_key: [1, 2, 4],
                "rs": pa.array([["x"], ["y", "z"], []], type=list_type),
                "st": pa.array([{"x": 10}, {"x": 20}, {"x": 30}], type=struct_type),
            }
        )

        expected: dict[int, dict[str, Any]] = {
            1: {"ls": ["a"], "rs": ["x"], "st": {"x": 10}},
            2: {"ls": [], "rs": ["y", "z"], "st": {"x": 20}},
            3: {"ls": ["c", "d"], "rs": None, "st": None},
            4: {"ls": None, "rs": [], "st": {"x": 30}},
        }
        expected_keys_by_type = {
            JoinType.INNER: {1, 2},
            JoinType.LEFT: {1, 2, 3},
            JoinType.RIGHT: {1, 2, 4},
            JoinType.OUTER: {1, 2, 3, 4},
        }

        result = PyArrowMergeEngine().merge(
            left, right, make_merge_link(jointype, Index((left_key,)), Index((right_key,)))
        )

        assert result.schema.field("ls").type == list_type
        assert result.schema.field("rs").type == list_type
        assert result.schema.field("st").type == struct_type

        expected_columns = {"ls", "rs", "st"}
        expected_columns |= {"k"} if left_key == right_key else {"lk", "rk"}
        assert set(result.column_names) == expected_columns

        rows = result.to_pylist()
        by_key: dict[Any, dict[str, Any]] = {}
        for row in rows:
            key = row["k"] if left_key == right_key else (row["lk"] if row["lk"] is not None else row["rk"])
            by_key[key] = row

        assert set(by_key.keys()) == expected_keys_by_type[jointype]
        for key, row in by_key.items():
            assert row["ls"] == expected[key]["ls"]
            assert row["rs"] == expected[key]["rs"]
            assert row["st"] == expected[key]["st"]

    @pytest.mark.parametrize(
        "type_name",
        [
            "null",
            "string_view",
            "binary_view",
            "run_end_encoded",
            "fixed_shape_tensor",
            "list_string_view",
            "dictionary_of_list",
        ],
        ids=[
            "null",
            "string_view",
            "binary_view",
            "run_end_encoded",
            "fixed_shape_tensor",
            "list_string_view",
            "dictionary_of_list",
        ],
    )
    def test_merge_preserves_join_rejected_payload_types(self, type_name: str) -> None:
        """Non-key columns of types Arrow's join rejects must survive an outer join."""

        def build_column(n: int, values: list[str]) -> Any:
            if type_name == "null":
                return pa.array([None] * n, type=pa.null())
            if type_name == "string_view":
                return pa.array(values, type=pa.string_view())
            if type_name == "binary_view":
                return pa.array([v.encode() for v in values], type=pa.binary_view())
            if type_name == "run_end_encoded":
                # Multi-row run (run ends [2, 3]) exercises decode/re-encode beyond length-1 runs.
                logical = [values[0], values[0], values[1]]
                return pa.RunEndEncodedArray.from_arrays(pa.array([2, 3], type=pa.int32()), pa.array(logical))
            if type_name == "fixed_shape_tensor":
                return pa.ExtensionArray.from_storage(
                    pa.fixed_shape_tensor(pa.int64(), [2]),
                    pa.array([[i, i + 1] for i in range(n)], pa.list_(pa.int64(), 2)),
                )
            if type_name == "list_string_view":
                rows = [[values[0]], [], [values[1], values[2]]]
                return pa.array(rows, type=pa.list_(pa.string_view()))
            dictionary = pa.array([[values[0]], [values[1]]], type=pa.list_(pa.string()))
            indices = pa.array([0, 1, 0], type=pa.int32())
            return pa.DictionaryArray.from_arrays(indices, dictionary)

        left_col = build_column(3, ["a", "b", "c"])
        right_col = build_column(3, ["x", "y", "z"])

        left = pa.Table.from_pydict({"k": [1, 2, 3], "lp": left_col})
        right = pa.Table.from_pydict({"k": [1, 2, 4], "rp": right_col})

        result = PyArrowMergeEngine().merge(left, right, make_merge_link(JoinType.OUTER, Index(("k",)), Index(("k",))))

        assert result.schema.field("lp").type == left_col.type
        assert result.schema.field("rp").type == right_col.type
        assert set(result.column_names) == {"k", "lp", "rp"}

        left_values = left_col.to_pylist()
        right_values = right_col.to_pylist()
        left_by_key = dict(zip(left["k"].to_pylist(), left_values))
        right_by_key = dict(zip(right["k"].to_pylist(), right_values))

        rows = result.to_pylist()
        by_key = {row["k"]: row for row in rows}
        assert set(by_key.keys()) == {1, 2, 3, 4}
        for key, row in by_key.items():
            assert row["lp"] == left_by_key.get(key)
            assert row["rp"] == right_by_key.get(key)

    def test_merge_widens_run_end_type_when_join_output_outgrows_it(self) -> None:
        """An int16 run-end type that can no longer address the join output must widen, not error."""
        left = pa.Table.from_pydict(
            {
                "k": [1],
                "lp": pa.RunEndEncodedArray.from_arrays(pa.array([1], type=pa.int16()), pa.array(["a"])),
            }
        )
        right = pa.Table.from_pydict({"k": [1] * 40000})

        result = PyArrowMergeEngine().merge(left, right, make_merge_link(JoinType.INNER, Index(("k",)), Index(("k",))))

        assert result.num_rows == 40000
        assert pa.types.is_run_end_encoded(result.schema.field("lp").type)
        assert result.schema.field("lp").type.value_type == pa.string()
        assert result.column("lp").to_pylist() == ["a"] * 40000


class TestPyArrowMergeEngineMultiIndex(MergeEngineSuite):
    """Test PyArrowMergeEngine using the shared merge suite."""

    adapter_class = PyArrowAdapter
    switched_off = {
        "test_merge_append": Cause.BACKEND,
        "test_merge_union": Cause.NOT_IMPLEMENTED,
        "test_merge_union_with_multi_index": Cause.NOT_IMPLEMENTED,
        "test_merge_union_keeps_distinct_instants": Cause.NOT_IMPLEMENTED,
    }
    unsupported_cases = {"join_overflow": (Cause.BACKEND, "PyArrow raises when a key overflows nanoseconds")}

    @classmethod
    def alignment_overflow_error_types(cls) -> tuple[type[BaseException], ...]:
        import pyarrow as pa

        return (pa.ArrowInvalid,)

    @pytest.mark.skip(reason="PyArrow requires matching schemas for append, the plain scenario uses different columns")
    def test_merge_append(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...

    @pytest.mark.skip(reason="PyArrow does not support UNION operations - see GitHub issue #30950")
    def test_merge_union(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...

    @pytest.mark.skip(reason="PyArrow does not support UNION operations - see GitHub issue #30950")
    def test_merge_union_with_multi_index(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...

    @pytest.mark.skip(reason="PyArrow does not support UNION operations")
    def test_merge_union_keeps_distinct_instants(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...
