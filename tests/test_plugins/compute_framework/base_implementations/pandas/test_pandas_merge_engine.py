from datetime import datetime

import pytest

from mloda._testing.compute_framework.merge_suite import MergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import PandasAdapter
from mloda.provider import Cause
from mloda.user import Index, JoinType, ParallelizationMode
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_merge_engine import PandasMergeEngine


class TestPandasMergeEngine(MergeEngineSuite):
    """Test PandasMergeEngine using the shared merge suite."""

    adapter_class = PandasAdapter
    unsupported_cases = {"join_overflow": (Cause.BACKEND, "Pandas raises when a key overflows nanoseconds")}

    @classmethod
    def alignment_overflow_error_types(cls) -> tuple[type[BaseException], ...]:
        from pandas.errors import OutOfBoundsDatetime

        return (OutOfBoundsDatetime,)

    def test_merge_keeps_string_and_int_labels_apart(self) -> None:
        """A key "1" is not ambiguous next to an int label 1, since pandas tells them apart."""
        pd = pytest.importorskip("pandas")
        left = pd.DataFrame([["a", 9], ["b", 8]], columns=["1", 1])
        right = pd.DataFrame([["a", 10], ["b", 20]], columns=["1", "value"])
        link = make_merge_link(JoinType.INNER, Index(("1",)), Index(("1",)))

        result = PandasMergeEngine().merge(left, right, link)

        assert result.to_dict("records") == [{"1": "a", 1: 9, "value": 10}, {"1": "b", 1: 8, "value": 20}]

    @pytest.mark.parametrize("empty_side", ["left", "right"])
    @pytest.mark.parametrize("join_type", [JoinType.APPEND, JoinType.UNION], ids=["append", "union"])
    def test_stacking_a_dict_born_empty_side_keeps_dtypes_and_rows(self, join_type: JoinType, empty_side: str) -> None:
        framework = PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        times = [datetime(2021, 1, 1), datetime(2021, 1, 2)]
        full = framework.transform({"i": [1, 2], "f": [1.5, 2.5], "t": times}, [])
        empty = framework.transform({"i": [], "f": [], "t": [], "only_empty": []}, [])
        left, right = (empty, full) if empty_side == "left" else (full, empty)
        link = make_merge_link(join_type, Index(("i",)), Index(("i",)))

        result = PandasMergeEngine().merge(left, right, link)

        assert set(result.columns) == {*full.columns, "only_empty"}
        assert result["only_empty"].isna().all()
        shared = result[list(full.columns)]
        assert shared.dtypes.to_dict() == full.dtypes.to_dict()
        assert shared.to_dict("list") == full.to_dict("list")

    @pytest.mark.parametrize("dict_born_side", ["left", "right"])
    @pytest.mark.parametrize("join_type", [JoinType.APPEND, JoinType.UNION], ids=["append", "union"])
    def test_stacking_two_empty_sides_keeps_the_typed_dtypes(self, join_type: JoinType, dict_born_side: str) -> None:
        framework = PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        typed = framework.transform({"i": [1], "f": [1.5], "t": [datetime(2021, 1, 1)]}, []).iloc[:0]
        empty = framework.transform({"i": [], "f": [], "t": []}, [])
        left, right = (empty, typed) if dict_born_side == "left" else (typed, empty)
        link = make_merge_link(join_type, Index(("i",)), Index(("i",)))

        result = PandasMergeEngine().merge(left, right, link)

        assert len(result) == 0
        assert result.dtypes.to_dict() == typed.dtypes.to_dict()

    @pytest.mark.parametrize("empty_side", ["left", "right"])
    def test_append_with_duplicate_labels_and_an_untyped_empty_side_keeps_rows(self, empty_side: str) -> None:
        pd = pytest.importorskip("pandas")
        full = pd.DataFrame([[1, 2]], columns=["a", "a"])
        empty = pd.DataFrame([], columns=["a", "a"], dtype=object)
        left, right = (empty, full) if empty_side == "left" else (full, empty)
        link = make_merge_link(JoinType.APPEND, Index(("a",)), Index(("a",)))

        result = PandasMergeEngine().merge(left, right, link)

        assert result.values.tolist() == [[1, 2]]
