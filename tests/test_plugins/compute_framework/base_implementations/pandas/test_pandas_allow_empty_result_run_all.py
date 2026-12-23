"""End-to-end empty-result policy test for pandas.

Consumes the shipped EmptyResultRunAllSuite. Pandas is a guaranteed dependency, so no import guard is needed.
"""

from collections.abc import Mapping
from typing import Any

from mloda._testing.compute_framework.run_all_suite import (
    UNDECLARED_COLUMN,
    EmptyResultRunAllSuite,
    MissingColumnRunAllSuite,
    SiblingDictRunAllSuite,
    CauseType,
    UndeclaredRead,
    attribute_read,
    key_read,
)
from mloda._testing.framework_adapter import PandasAdapter


def _undefined_variable_error() -> type[BaseException]:
    from pandas.errors import UndefinedVariableError

    cause: type[BaseException] = UndefinedVariableError
    return cause


class TestPandasAllowEmptyResultRunAll(EmptyResultRunAllSuite):
    """Drives the empty-result policy end-to-end through run_all on pandas."""

    adapter_class = PandasAdapter


class TestPandasSiblingDictRunAll(SiblingDictRunAllSuite):
    """Dict-returning sibling consumers end-to-end through run_all."""

    adapter_class = PandasAdapter


def _query_read(data: Any) -> Any:
    return data.query(f"{UNDECLARED_COLUMN} > 0")


class TestPandasMissingColumnRunAll(MissingColumnRunAllSuite):
    """Undeclared column reads on pandas raise an explanatory error."""

    adapter_class = PandasAdapter

    @classmethod
    def undeclared_reads(cls) -> Mapping[str, tuple[UndeclaredRead, CauseType]]:
        return {
            "KeyReadConsumer": (key_read, lambda: KeyError),
            "PandasQueryReadConsumer": (_query_read, _undefined_variable_error),
            "AttributeReadConsumer": (attribute_read, lambda: AttributeError),
        }
