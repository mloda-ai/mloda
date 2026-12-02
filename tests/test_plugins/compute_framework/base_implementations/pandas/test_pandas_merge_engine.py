from mloda._testing.compute_framework.merge_suite import MergeEngineSuite
from mloda._testing.framework_adapter import PandasAdapter
from mloda.provider import Cause


class TestPandasMergeEngine(MergeEngineSuite):
    """Test PandasMergeEngine using the shared merge suite."""

    adapter_class = PandasAdapter
    unsupported_cases = {"join_overflow": (Cause.BACKEND, "Pandas raises when a key overflows nanoseconds")}

    @classmethod
    def alignment_overflow_error_types(cls) -> tuple[type[BaseException], ...]:
        from pandas.errors import OutOfBoundsDatetime

        return (OutOfBoundsDatetime,)
