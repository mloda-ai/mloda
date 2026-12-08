from decimal import Decimal

import numpy as np
import pytest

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
_NS_B = pd.Timestamp("2024-11-03 09:30:00.000000001", tz="America/New_York") if pd is not None else None


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
class TestPandasPyArrowTransformerZonedRoundTrip:
    @pytest.mark.parametrize("ignore_timezone", [None, "1"], ids=["unset", "pyarrow_ignore_timezone"])
    @pytest.mark.parametrize("shape", ["flat", "list", "struct"])
    def test_arrow_pandas_arrow_keeps_type_zone_and_ns_digits(
        self, monkeypatch: pytest.MonkeyPatch, ignore_timezone: str | None, shape: str
    ) -> None:
        if ignore_timezone is None:
            monkeypatch.delenv("PYARROW_IGNORE_TIMEZONE", raising=False)
        else:
            monkeypatch.setenv("PYARROW_IGNORE_TIMEZONE", ignore_timezone)
        column = {
            "flat": lambda: pa.array([_NS_A, None, _NS_B], _NY_NS),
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
