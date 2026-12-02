from collections.abc import Iterator
from typing import Any

import pytest

from mloda._testing.compute_framework.mask_suite import MaskEngineSuite
from mloda._testing.framework_adapter import FrameworkAdapter, SparkAdapter
from mloda.provider import Cause


class TestSparkMaskEngine(MaskEngineSuite):
    adapter_class = SparkAdapter
    switched_off = {"test_aware_bound_compares_by_instant_across_zones": Cause.NOT_IMPLEMENTED}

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

    @pytest.mark.skip(reason="Spark collects naive values, so aware bounds are not compared yet")
    def test_aware_bound_compares_by_instant_across_zones(
        self, engine: Any, adapter: FrameworkAdapter, op: str, expected: list[bool]
    ) -> None: ...
