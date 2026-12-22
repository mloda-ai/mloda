from typing import Any

import pytest

from mloda._testing.compute_framework.merge_suite import MergeEngineSuite
from mloda._testing.framework_adapter import PandasAdapter
from mloda.provider import Cause
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_merge_engine import PandasMergeEngine


class TestPandasMergeEngine(MergeEngineSuite):
    """Test PandasMergeEngine using the shared merge suite."""

    adapter_class = PandasAdapter
    unsupported_cases = {"join_overflow": (Cause.BACKEND, "Pandas raises when a key overflows nanoseconds")}

    @classmethod
    def alignment_overflow_error_types(cls) -> tuple[type[BaseException], ...]:
        from pandas.errors import OutOfBoundsDatetime

        return (OutOfBoundsDatetime,)

    @pytest.mark.parametrize(
        ("labels", "drop", "expected"),
        [
            (["x", "b", "x"], "b", [("x", [1]), ("x", [3])]),
            (["x", "b", "x"], "x", [("b", [2])]),
            (["b", 0, "c"], "b", [(0, [2]), ("c", [3])]),
        ],
        ids=["other_name_twice", "dropped_name_twice", "int_label"],
    )
    def test_drop_columns_keeps_every_other_label(
        self, labels: list[Any], drop: str, expected: list[tuple[Any, list[int]]]
    ) -> None:
        import pandas as pd

        frame = pd.DataFrame([[1, 2, 3]], columns=labels)

        result = PandasMergeEngine()._drop_columns(frame, [drop])

        assert [(label, column.tolist()) for label, column in result.items()] == expected
