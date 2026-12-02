from typing import Any

import pytest

from mloda._testing.compute_framework.mask_suite import MaskEngineSuite
from mloda._testing.framework_adapter import FrameworkAdapter, PolarsAdapter

try:
    import polars as pl
except ImportError:
    pl = None  # type: ignore[assignment]


class TestPolarsMaskEngine(MaskEngineSuite):
    adapter_class = PolarsAdapter

    def evaluate_mask(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> list[bool]:
        return list(mask)

    def is_boolean_mask(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> bool:
        return bool(mask.dtype == pl.Boolean)

    def select_rows(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> Any:
        return data.filter(mask)


@pytest.mark.skipif(pl is None, reason="polars not installed")
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize(("op", "expected"), [("equal", [False, True, False]), ("greater_equal", [False, True, True])])
def test_aware_sub_microsecond_bound_on_ns_column_compares_natively(lazy: bool, op: str, expected: list[bool]) -> None:
    import pandas as pd

    from mloda_plugins.compute_framework.base_implementations.polars.polars_expr_mask_engine import (
        PolarsExprMaskEngine,
    )
    from mloda_plugins.compute_framework.base_implementations.polars.polars_mask_engine import PolarsMaskEngine

    bound = pd.Timestamp("2023-01-02T00:00:00.000000001Z").tz_convert("Europe/Berlin")
    frame = pl.DataFrame(
        {"ts": pl.Series([bound.value - 1, bound.value, bound.value + 1_000], dtype=pl.Datetime("ns", "Europe/Berlin"))}
    )

    if lazy:
        mask = getattr(PolarsExprMaskEngine, op)(frame.lazy(), "ts", bound)
        result = frame.lazy().select(mask.alias("m")).collect()["m"].to_list()
    else:
        result = list(getattr(PolarsMaskEngine, op)(frame, "ts", bound))

    assert result == expected
