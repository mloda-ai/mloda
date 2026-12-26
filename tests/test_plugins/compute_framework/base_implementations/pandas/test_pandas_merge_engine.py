import pytest

from mloda._testing.compute_framework.merge_suite import MergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import PandasAdapter
from mloda.provider import Cause
from mloda.user import Index, JoinType
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_merge_engine import PandasMergeEngine


class TestPandasMergeEngine(MergeEngineSuite):
    """Test PandasMergeEngine using the shared merge suite."""

    adapter_class = PandasAdapter
    unsupported_cases = {"join_overflow": (Cause.BACKEND, "Pandas raises when a key overflows nanoseconds")}

    @classmethod
    def alignment_overflow_error_types(cls) -> tuple[type[BaseException], ...]:
        from pandas.errors import OutOfBoundsDatetime

        return (OutOfBoundsDatetime,)

    def test_merge_on_repeated_key_column_raises(self) -> None:
        """A join key that one side holds twice is rejected by name."""
        pd = pytest.importorskip("pandas")
        left = pd.DataFrame([[1, "a", "b"]], columns=["id", "note", "note"])
        right = pd.DataFrame([[1, "a"]], columns=["rid", "rnote"])
        link = make_merge_link(JoinType.INNER, Index(("id", "note")), Index(("rid", "rnote")))

        with pytest.raises(ValueError) as excinfo:
            PandasMergeEngine().merge(left, right, link)

        assert str(excinfo.value) == (
            "Cannot join on column 'note': it occurs more than once in the left data; "
            "rename or drop one. Left index: ('id', 'note'), right index: ('rid', 'rnote')."
        )
