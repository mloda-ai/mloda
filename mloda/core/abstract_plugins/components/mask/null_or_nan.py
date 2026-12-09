import math
import numbers
from collections.abc import Iterable
from typing import Any

from mloda.core.abstract_plugins.components.contract.time_value import _is_foreign, _is_nat


def is_null_or_nan(value: Any) -> bool:
    """Return True for a gap: None, pd.NA, NaT or a non-integral real NaN (float, numpy float64, ...)."""
    return (
        value is None
        or _is_nat(value)
        or _is_foreign(value, "pandas", "NAType")
        or (isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral) and math.isnan(value))
    )


def split_null_or_nan(values: Iterable[Any]) -> tuple[list[Any], bool]:
    """Split values into the ones that are not gaps, and whether any gap was present."""
    present = []
    has_null_or_nan = False
    for value in values:
        if is_null_or_nan(value):
            has_null_or_nan = True
        else:
            present.append(value)
    return present, has_null_or_nan
