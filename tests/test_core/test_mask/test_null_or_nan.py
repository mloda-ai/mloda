"""Tests for is_null_or_nan: which scalars count as a missing value."""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mloda.core.abstract_plugins.components.mask.null_or_nan import is_null_or_nan


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(None, True, id="none"),
        pytest.param(float("nan"), True, id="float-nan"),
        pytest.param(np.float64("nan"), True, id="numpy-float-nan"),
        pytest.param(pd.NA, True, id="pd-na"),
        pytest.param(pd.NaT, True, id="pd-nat"),
        pytest.param(np.datetime64("NaT"), True, id="np-datetime-nat"),
        pytest.param(np.datetime64("NaT", "D"), True, id="np-datetime-nat-days"),
        pytest.param(np.timedelta64("NaT"), True, id="np-timedelta-nat"),
        pytest.param(0, False, id="int-zero"),
        pytest.param(1, False, id="int-one"),
        pytest.param(0.0, False, id="float-zero"),
        pytest.param("", False, id="empty-string"),
        pytest.param("NaT", False, id="nat-string"),
        pytest.param(False, False, id="false"),
        pytest.param(datetime(2024, 1, 1), False, id="datetime"),
        pytest.param(np.datetime64("2024-01-01"), False, id="np-datetime"),
    ],
)
def test_is_null_or_nan(value: Any, expected: bool) -> None:
    assert is_null_or_nan(value) is expected
