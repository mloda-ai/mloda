from datetime import datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from mloda_plugins.compute_framework.base_implementations.pandas.pandas_pyarrow_transformer import (
    PandasPyArrowTransformer,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import arrow_array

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


BERLIN_TYPE = pa.timestamp("us", tz="Europe/Berlin") if pa is not None else None
SUMMER_BERLIN = datetime(2025, 6, 1, 10, 0, tzinfo=ZoneInfo("Europe/Berlin"))
WINTER_KOLKATA = datetime(2025, 1, 1, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))


@pytest.fixture
def ignore_timezone_env(monkeypatch: pytest.MonkeyPatch, ignore_timezone: str | None) -> None:
    if ignore_timezone is None:
        monkeypatch.delenv("PYARROW_IGNORE_TIMEZONE", raising=False)
    else:
        monkeypatch.setenv("PYARROW_IGNORE_TIMEZONE", ignore_timezone)


def _assert_same_aware(actual: datetime, expected: datetime) -> None:
    assert actual == expected
    assert actual.utcoffset() == expected.utcoffset()
    assert str(actual.tzinfo) == str(expected.tzinfo)


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
@pytest.mark.parametrize("ignore_timezone", [None, "1"], ids=["unset", "pyarrow_ignore_timezone"])
@pytest.mark.usefixtures("ignore_timezone_env")
class TestPandasPyArrowTransformerNestedAwareTimestamps:
    def test_struct_fields_keep_instant_and_zone(self) -> None:
        struct_type = pa.struct([("f", BERLIN_TYPE), ("g", pa.timestamp("us", tz="+05:30")), ("n", pa.int64())])
        table = pa.table(
            {"s": arrow_array([{"f": SUMMER_BERLIN, "g": WINTER_KOLKATA, "n": 1}, None], type=struct_type)}
        )

        df = PandasPyArrowTransformer.transform_other_fw_to_fw(table)

        row = df["s"][0]
        _assert_same_aware(row["f"], SUMMER_BERLIN)
        _assert_same_aware(row["g"], WINTER_KOLKATA)
        assert row["n"] == 1
        assert df["s"][1] is None

    def test_struct_fields_nested_in_lists_and_maps_keep_zone(self) -> None:
        table = pa.table(
            {
                "list_of_structs": arrow_array(
                    [[{"f": SUMMER_BERLIN}, None]], type=pa.list_(pa.struct([("f", BERLIN_TYPE)]))
                ),
                "struct_of_list": arrow_array([{"f": [SUMMER_BERLIN]}], type=pa.struct([("f", pa.list_(BERLIN_TYPE))])),
                "map": arrow_array([[("k", SUMMER_BERLIN)]], type=pa.map_(pa.string(), BERLIN_TYPE)),
            }
        )

        df = PandasPyArrowTransformer.transform_other_fw_to_fw(table)

        items = df["list_of_structs"][0]
        assert isinstance(items, np.ndarray)
        _assert_same_aware(items[0]["f"], SUMMER_BERLIN)
        assert items[1] is None
        fields = df["struct_of_list"][0]["f"]
        assert isinstance(fields, np.ndarray)
        _assert_same_aware(fields[0], SUMMER_BERLIN)
        key, value = df["map"][0][0]
        assert key == "k"
        _assert_same_aware(value, SUMMER_BERLIN)

    def test_flat_aware_column_keeps_zone(self) -> None:
        table = pa.table({"t": arrow_array([SUMMER_BERLIN, None], type=BERLIN_TYPE)})

        df = PandasPyArrowTransformer.transform_other_fw_to_fw(table)

        assert df["t"].dtype == pd.DatetimeTZDtype("us", "Europe/Berlin")
        assert df["t"][0] == SUMMER_BERLIN
