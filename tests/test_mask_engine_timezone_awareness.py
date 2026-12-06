from datetime import datetime, timezone

import pytest

from mloda.core.abstract_plugins.components.contract.time_value import TimeValueError
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_mask_engine import (
    PythonDictMaskEngine,
)


NAIVE = datetime(2024, 1, 1, 12, 0)
AWARE = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "op",
    ["equal", "greater_equal", "less_equal", "less_than", "greater_than"],
)
@pytest.mark.parametrize("column_value,bound", [(NAIVE, AWARE), (AWARE, NAIVE)])
@pytest.mark.parametrize("engine", [PythonDictMaskEngine])
class TestMaskEngineTimezoneAwareness:
    def test_mismatched_awareness_raises(self, engine, op, column_value, bound):
        data = {"ts": [column_value]}
        with pytest.raises(TimeValueError):
            getattr(engine, op)(data, "ts", bound)

    def test_is_in_mixed_awareness_raises(self, engine, op, column_value, bound):
        data = {"ts": [column_value]}
        with pytest.raises(TimeValueError):
            engine.is_in(data, "ts", [bound])

    def test_matching_awareness_does_not_raise(self, engine, op, column_value, bound):
        data = {"ts": [column_value]}
        getattr(engine, op)(data, "ts", column_value)


@pytest.mark.parametrize("engine", [PythonDictMaskEngine])
class TestMaskEngineIsInAwareness:
    def test_is_in_mixed_members_raise(self, engine):
        data = {"ts": [AWARE]}
        with pytest.raises(TimeValueError):
            engine.is_in(data, "ts", [AWARE, NAIVE])

    def test_is_in_matching_awareness_does_not_raise(self, engine):
        data = {"ts": [AWARE]}
        assert engine.is_in(data, "ts", [AWARE]) == [True]

    def test_is_in_matching_naive_does_not_raise(self, engine):
        data = {"ts": [NAIVE]}
        assert engine.is_in(data, "ts", [NAIVE]) == [True]


@pytest.mark.parametrize("engine", [PythonDictMaskEngine])
class TestMaskEngineMixedColumnAwareness:
    def test_mixed_column_raises(self, engine):
        data = {"ts": [AWARE, NAIVE]}
        with pytest.raises(TimeValueError):
            engine.equal(data, "ts", AWARE)

    def test_mixed_column_raises_even_when_first_matches(self, engine):
        data = {"ts": [AWARE, NAIVE]}
        with pytest.raises(TimeValueError):
            engine.greater_than(data, "ts", AWARE)


@pytest.mark.parametrize("engine", [PythonDictMaskEngine])
class TestMaskEngineNaT:
    def test_nat_column_value_is_skipped(self, engine):
        import pandas as pd

        data = {"ts": [pd.NaT, AWARE]}
        assert engine.equal(data, "ts", AWARE) == [False, True]

    def test_nat_bound_is_skipped(self, engine):
        import pandas as pd

        data = {"ts": [AWARE]}
        assert engine.equal(data, "ts", pd.NaT) == [False]
