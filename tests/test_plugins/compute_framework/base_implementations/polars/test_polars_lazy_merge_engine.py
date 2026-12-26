from typing import Any

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda._testing.compute_framework.merge_suite import MergeEngineSuite
from mloda._testing.framework_adapter import FrameworkAdapter, PolarsLazyAdapter
from mloda.provider import Cause


class TestPolarsLazyMergeEngine(MergeEngineSuite):
    """Test PolarsLazyMergeEngine using the shared merge suite."""

    adapter_class = PolarsLazyAdapter
    pins_shared_keys = True
    unsupported_cases = {"join_overflow": (Cause.BACKEND, "Polars raises when a key overflows nanoseconds")}
    switched_off = {"test_repeated_join_key_raises": Cause.BACKEND}

    @classmethod
    def alignment_overflow_error_types(cls) -> tuple[type[BaseException], ...]:
        return (TimeValueError,)

    @pytest.mark.skip(reason="Polars cannot hold duplicate column names")
    def test_repeated_join_key_raises(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...
