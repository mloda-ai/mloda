import os
import time
from collections.abc import Iterator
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
        """Run the Python process in Europe/Berlin local time, restoring it afterwards."""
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
        """The repeated-hour case holds when collect() builds naive Berlin local datetimes."""
        assert os.environ["TZ"] == "Europe/Berlin"
        self.test_aware_bound_in_repeated_dst_hour_compares_by_instant(engine, adapter, op, expected)
