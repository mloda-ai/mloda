import time
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pytest

from mloda._testing.compute_framework.mask_suite import REPEATED_DST_CASES, MaskEngineSuite
from mloda._testing.framework_adapter import FrameworkAdapter, SparkAdapter


class TestSparkMaskEngine(MaskEngineSuite):
    adapter_class = SparkAdapter

    @pytest.fixture
    def adapter(self, spark_session: Any) -> Iterator[FrameworkAdapter]:
        """SparkAdapter borrows the active session, so spark_session must exist first."""
        spark_adapter = self.adapter_class()
        with spark_adapter:
            yield spark_adapter

    def evaluate_mask(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> list[bool]:
        return list(mask)

    def is_boolean_mask(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> bool:
        return all(isinstance(v, bool) for v in mask)

    def select_rows(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> Any:
        kept = [row for row, keep in zip(data.collect(), mask) if keep]
        return adapter.connection.createDataFrame(kept, data.schema)

    @pytest.fixture
    def berlin_local_zone(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        monkeypatch.setenv("TZ", "Europe/Berlin")
        time.tzset()
        yield
        monkeypatch.undo()
        time.tzset()

    @pytest.mark.skipif(not hasattr(time, "tzset"), reason="time.tzset is unavailable on this platform")
    @pytest.mark.parametrize(("op", "expected"), REPEATED_DST_CASES)
    def test_repeated_dst_hour_with_berlin_local_zone(
        self, berlin_local_zone: None, engine: Any, adapter: FrameworkAdapter, op: str, expected: list[bool]
    ) -> None:
        """The repeated-hour case holds when the driver's local zone is Berlin."""
        self.test_aware_bound_in_repeated_dst_hour_compares_by_instant(engine, adapter, op, expected)

    @pytest.mark.parametrize("op", ["equal", "greater_equal", "less_than", "is_in"])
    def test_nat_bound_on_aware_column_matches_nothing(self, engine: Any, adapter: FrameworkAdapter, op: str) -> None:
        """A pd.NaT bound does not raise and yields an all-False mask."""
        pd = pytest.importorskip("pandas")
        pa = pytest.importorskip("pyarrow")
        values = [datetime(2023, 1, 2, 12, tzinfo=UTC), None]
        frame = adapter.from_arrow(pa.table({"ts": pa.array(values, pa.timestamp("us", tz="UTC"))}))

        mask = getattr(engine, op)(frame, "ts", [pd.NaT] if op == "is_in" else pd.NaT)

        assert self.evaluate_mask(adapter, mask, frame) == [False, False]
