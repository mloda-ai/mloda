from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda._testing.compute_framework.merge_suite import MergeEngineSuite
from mloda._testing.framework_adapter import PolarsLazyAdapter
from mloda.provider import Cause


class TestPolarsLazyMergeEngine(MergeEngineSuite):
    """Test PolarsLazyMergeEngine using the shared merge suite."""

    adapter_class = PolarsLazyAdapter
    pins_shared_columns = True
    unsupported_cases = {"join_overflow": (Cause.BACKEND, "Polars raises when a key overflows nanoseconds")}

    @classmethod
    def alignment_overflow_error_types(cls) -> tuple[type[BaseException], ...]:
        return (TimeValueError,)
