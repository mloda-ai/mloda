"""Shared custom compute framework classes for testing.

These classes are used by multiple test files for testing compute framework
switching and join operations across different frameworks.
"""

from typing import Any

from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable


class SecondCfw(PyArrowTable):
    """Second custom compute framework for multi-CFW testing."""

    pass


class ThirdCfw(PyArrowTable):
    """Third custom compute framework for multi-CFW testing."""

    pass


class FourthCfw(PyArrowTable):
    """Fourth custom compute framework for multi-CFW testing."""

    pass


class NoSeedPyArrowTable(PyArrowTable):
    """PyArrow framework restoring the base ComputeFramework.seed_frame, so it cannot seed a forked frame."""

    seed_frame = ComputeFramework.__dict__["seed_frame"]


class NoFilterEnginePyArrowTable(PyArrowTable):
    """PyArrow framework without a filter engine."""

    @classmethod
    def filter_engine(cls) -> type[Any]:
        raise NotImplementedError


class NoSeedPandasDataFrame(PandasDataFrame):
    """Pandas framework restoring the base ComputeFramework.seed_frame, so it cannot seed a forked frame."""

    seed_frame = ComputeFramework.__dict__["seed_frame"]
