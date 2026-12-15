from collections.abc import Callable
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from mloda._testing.compute_framework.ignore_timezone import IGNORE_TIMEZONE_VALUES, set_ignore_timezone
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_pyarrow_transformer import (
    PandasPyArrowTransformer,
)

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
class TestPandasPyArrowTransformerDecimal:
    def test_object_decimal_column_infers_precision(self) -> None:
        df = pd.DataFrame({"d": pd.Series([Decimal("12.34"), Decimal("5.50"), Decimal("99.99")], dtype=object)})

        table = PandasPyArrowTransformer.transform_fw_to_other_fw(df)

        assert table.schema.field("d").type == pa.decimal128(4, 2)

    def test_arrow_decimal_keeps_arrow_dtype(self) -> None:
        values = [Decimal("12.34"), Decimal("5.50")]
        table = pa.table({"d": pa.array(values, type=pa.decimal128(10, 2))})

        df = PandasPyArrowTransformer.transform_other_fw_to_fw(table)

        assert df["d"].dtype == pd.ArrowDtype(pa.decimal128(10, 2))
        assert list(df["d"]) == values
        assert PandasPyArrowTransformer.transform_fw_to_other_fw(df).schema.field("d").type == pa.decimal128(10, 2)

    def test_non_decimal_columns_keep_numpy_dtypes(self) -> None:
        expected_string_dtype = pa.table({"s": ["a"]}).to_pandas()["s"].dtype
        values = [Decimal("12.34"), Decimal("5.50")]
        table = pa.table(
            {
                "i": pa.array([1, 2], type=pa.int64()),
                "f": pa.array([1.5, 2.5], type=pa.float64()),
                "s": pa.array(["a", "b"], type=pa.string()),
                "d": pa.array(values, type=pa.decimal128(10, 2)),
            }
        )

        df = PandasPyArrowTransformer.transform_other_fw_to_fw(table)

        assert df["i"].dtype == np.dtype("int64")
        assert df["f"].dtype == np.dtype("float64")
        assert df["s"].dtype == expected_string_dtype


_NY_NS = pa.timestamp("ns", tz="America/New_York") if pa is not None else None
_NS_A = pd.Timestamp("2024-03-10 12:00:00.123456789", tz="America/New_York") if pd is not None else None


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
class TestPandasPyArrowTransformerZonedRoundTrip:
    @IGNORE_TIMEZONE_VALUES
    @pytest.mark.parametrize("shape", ["list", "struct"])
    def test_arrow_pandas_arrow_keeps_type_zone_and_ns_digits(
        self, monkeypatch: pytest.MonkeyPatch, ignore_timezone: str | None, shape: str
    ) -> None:
        set_ignore_timezone(monkeypatch, ignore_timezone)
        column = {
            "list": lambda: pa.array([[_NS_A, None], [], None], pa.list_(_NY_NS)),
            "struct": lambda: pa.array(
                [{"t": _NS_A, "n": 1}, {"t": None, "n": 2}, None], pa.struct([("t", _NY_NS), ("n", pa.int64())])
            ),
        }[shape]()
        table = pa.table({"c": column})

        back = PandasPyArrowTransformer.transform_fw_to_other_fw(
            PandasPyArrowTransformer.transform_other_fw_to_fw(table)
        )

        assert back.schema.field("c").type == column.type
        assert back.column("c").combine_chunks().equals(column)


_BIG = [2**53 + 1, None, 2**63 - 1]
_WIDTHS = {
    "int8": ("Int8", [-(2**7), None, 2**7 - 1]),
    "int16": ("Int16", [-(2**15), None, 2**15 - 1]),
    "int32": ("Int32", [-(2**31), None, 2**31 - 1]),
    "int64": ("Int64", _BIG),
    "uint8": ("UInt8", [0, None, 2**8 - 1]),
    "uint16": ("UInt16", [0, None, 2**16 - 1]),
    "uint32": ("UInt32", [0, None, 2**32 - 1]),
    "uint64": ("UInt64", [2**64 - 1, None, 2**53 + 1]),
}


def _nested(shape: str) -> Any:
    big = 2**64 - 1
    if shape == "struct_uint64":
        return pa.array([{"v": big}, {"v": 1}], pa.struct([("v", pa.uint64())]))
    if shape == "struct_uint64_null":
        return pa.array([{"v": big}, {"v": None}], pa.struct([("v", pa.uint64())]))
    if shape == "list_uint64":
        return pa.array([[big], [1]], pa.list_(pa.uint64()))
    if shape == "list_uint64_null":
        return pa.array([[big, None], None], pa.list_(pa.uint64()))
    if shape == "struct_dictionary":
        child = pa.dictionary(pa.int32(), pa.int64())
        return pa.array([{"v": 2**53 + 1}, {"v": None}, {"v": 2**63 - 1}], pa.struct([("v", child)]))
    if shape == "struct":
        return pa.array([{"v": 2**53 + 1}, {"v": None}, {"v": 2**63 - 1}], pa.struct([("v", pa.int64())]))
    if shape == "map":
        return pa.array([[("a", 2**53 + 1), ("b", None)], [("c", 2**63 - 1)], None], pa.map_(pa.string(), pa.int64()))
    list_type = {"large_list": pa.large_list, "list_view": pa.list_view}.get(shape, pa.list_)(pa.int64())
    return pa.array([[2**53 + 1, None], [2**63 - 1], None], list_type)


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
class TestPandasPyArrowTransformerNullableInt:
    @pytest.mark.parametrize("width", list(_WIDTHS))
    def test_int_with_null_becomes_exact_nullable_dtype(self, width: str) -> None:
        dtype, values = _WIDTHS[width]
        table = pa.table({"c": pa.array(values, type=getattr(pa, width)())})

        column = PandasPyArrowTransformer.transform_other_fw_to_fw(table)["c"]

        assert str(column.dtype) == dtype
        assert column.tolist()[0::2] == [values[0], values[2]]
        assert column.isna().tolist() == [False, True, False]

    @pytest.mark.parametrize("shape", ["struct", "struct_dictionary", "list", "large_list", "list_view", "map"])
    def test_nested_int_children_are_exact_python_ints_and_none(self, shape: str) -> None:
        table = pa.table({"c": _nested(shape)})

        cells = PandasPyArrowTransformer.transform_other_fw_to_fw(table)["c"].tolist()

        if shape in ("struct", "struct_dictionary"):
            children = [cell["v"] for cell in cells]
            assert children == [2**53 + 1, None, 2**63 - 1]
        elif shape == "map":
            assert [list(cell) for cell in cells[:2]] == [[("a", 2**53 + 1), ("b", None)], [("c", 2**63 - 1)]]
            children = [v for cell in cells[:2] for _, v in cell]
        else:
            assert list(cells[0]) == [2**53 + 1, None]
            assert list(cells[1]) == [2**63 - 1]
            children = [*cells[0], *cells[1]]
        assert all(v is None or type(v) is int for v in children)

    @pytest.mark.parametrize(
        "shape",
        ["int64", "struct", "list", "struct_uint64", "struct_uint64_null", "list_uint64", "list_uint64_null"],
    )
    def test_arrow_pandas_arrow_keeps_type_and_values(self, shape: str) -> None:
        column = pa.array(_BIG, pa.int64()) if shape == "int64" else _nested(shape)
        table = pa.table({"c": column})

        back = PandasPyArrowTransformer.transform_fw_to_other_fw(
            PandasPyArrowTransformer.transform_other_fw_to_fw(table)
        )

        assert back.schema.field("c").type == column.type
        assert back.column("c").combine_chunks().equals(column)

    @pytest.mark.parametrize("case", ["sliced", "string_index", "index_column"])
    def test_pandas_index_metadata_keeps_index_values_and_cells(self, case: str) -> None:
        big = [1, 2, 2**53 + 1, None, 2**63 - 1]
        df = pd.DataFrame({"i": pd.array(big, dtype="Int64"), "l": [[1], [2, 3], [4], [5], [6, 7]]})
        if case == "sliced":
            source = df.iloc[2:]
        elif case == "string_index":
            source = df.set_axis(list("abcde"))
        else:
            source = df.assign(k=list("vwxyz")).set_index("k")
        table = pa.Table.from_pandas(source, preserve_index=True)

        result = PandasPyArrowTransformer.transform_other_fw_to_fw(table)

        assert result.index.tolist() == source.index.tolist()
        assert result["i"].isna().tolist() == source["i"].isna().tolist()
        assert [v for v in result["i"].tolist() if v is not pd.NA] == [
            v for v in source["i"].tolist() if v is not pd.NA
        ]
        assert [list(c) for c in result["l"]] == [list(c) for c in source["l"]]

    def test_duplicate_column_names_are_retyped_positionally(self) -> None:
        table = pa.table([pa.array([2**53 + 1, None]), pa.array([1, 2])], names=["a", "a"])

        df = PandasPyArrowTransformer.transform_other_fw_to_fw(table)

        assert [str(t) for t in df.dtypes] == ["Int64", "int64"]
        assert df.iloc[0, 0] == 2**53 + 1

    @pytest.mark.parametrize(
        "build, expected",
        [
            (lambda: pa.array([None, None], pa.int64()), [None, None]),
            (
                lambda: pa.chunked_array([pa.array([2**53 + 1], pa.int64()), pa.array([None, 2**63 - 1], pa.int64())]),
                [2**53 + 1, None, 2**63 - 1],
            ),
            (
                lambda: pa.RunEndEncodedArray.from_arrays(
                    pa.array([2, 3, 4], pa.int32()), pa.array([2**53 + 1, None, 2**63 - 1], pa.int64())
                ),
                [2**53 + 1, 2**53 + 1, None, 2**63 - 1],
            ),
        ],
        ids=["all_null", "null_in_later_chunk", "run_end_encoded"],
    )
    def test_null_int_column_shapes_are_exact_nullable(
        self, build: Callable[[], Any], expected: list[int | None]
    ) -> None:
        column = PandasPyArrowTransformer.transform_other_fw_to_fw(pa.table({"c": build()}))["c"]

        assert str(column.dtype) == "Int64"
        assert column.isna().tolist() == [v is None for v in expected]
        assert [v for v in column.tolist() if v is not pd.NA] == [v for v in expected if v is not None]


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
class TestPandasPyArrowTransformerIntBeyondInt64:
    @pytest.mark.parametrize("other", [{"a": 1}, np.uint64(2**64 - 1)], ids=["dict", "lone_uint64"])
    @pytest.mark.parametrize(
        ("cells", "dtype"),
        [
            ([{"a": 2**64 - 1}], object),
            ([[2**64 - 1]], object),
            ([2**64 - 1], object),
            ([1, np.uint64(2**64 - 1)], object),
            ([-(2**63) - 1], object),
            ([2**64 - 1, -1], "category"),
        ],
        ids=["struct", "list", "flat", "int_then_uint64", "below_int64", "category"],
    )
    def test_overflow_names_the_column(self, cells: list[Any], dtype: Any, other: Any) -> None:
        df = pd.DataFrame({"fine": pd.Series([other] * len(cells), dtype=object), "big": pd.Series(cells, dtype=dtype)})

        with pytest.raises(OverflowError, match="'big'") as raised:
            PandasPyArrowTransformer.transform_fw_to_other_fw(df)

        assert "fine" not in str(raised.value)
        assert "uint64" not in str(raised.value)
        assert isinstance(raised.value.__cause__, OverflowError)

    def test_overflow_outside_every_column_reraises_original(self) -> None:
        df = pd.DataFrame({"x": [1]}, index=pd.Index([2**64 - 1], dtype=object))
        assert df["x"].tolist() == [1]

        with pytest.raises(OverflowError) as raised:
            PandasPyArrowTransformer.transform_fw_to_other_fw(df)

        assert "Column" not in str(raised.value)
        assert raised.value.__cause__ is None
