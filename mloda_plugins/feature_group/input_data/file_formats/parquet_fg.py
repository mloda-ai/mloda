"""Parquet file source group: typed schema from the footer, metadata row counts and a PyArrow read."""

from collections.abc import Collection
from typing import Any

from mloda.core.abstract_plugins.components.options import Options
from mloda.core.optional_dependency import require
from mloda.provider import ComputeFramework, FeatureSet, Implementation, ReadFileFG, SourceMatch
from mloda.user import DataType
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_file_source_transformer import (
    pyarrow_file_loader,
)
from mloda.user.pyarrow import PyArrowTable
from mloda_plugins.feature_group.input_data.file_suffixes import PARQUET_SUFFIXES


_read = pyarrow_file_loader("parquet")


class ParquetFG(ReadFileFG):
    """Reads Parquet files into a pyarrow Table."""

    @classmethod
    def suffixes(cls) -> tuple[str, ...]:
        return PARQUET_SUFFIXES

    @classmethod
    def column_names(cls, path: str) -> Collection[str]:
        return list(cls.describe_columns(SourceMatch(source=path, access=path)))

    @classmethod
    def describe_columns(cls, match: SourceMatch, *, options: Options | None = None) -> dict[str, DataType | None]:
        pyarrow_parquet = require("pyarrow.parquet", "reading Parquet files")
        with pyarrow_parquet.ParquetFile(match.access) as parquet_file:
            return {field.name: DataType.from_arrow_type_safe(field.type) for field in parquet_file.schema_arrow}

    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        return _read(cls, match, features)

    @classmethod
    def count_rows(
        cls, match: SourceMatch, compute_framework: type[ComputeFramework], *, options: Options | None = None
    ) -> int | None:
        if cls.overrides_load_neutral(ParquetFG):
            return None
        pyarrow_parquet = require("pyarrow.parquet", "reading Parquet files")
        with pyarrow_parquet.ParquetFile(match.access) as parquet_file:
            num_rows: int = parquet_file.metadata.num_rows
        return num_rows


class ParquetPyArrowTable(Implementation[ParquetFG]):
    feature_group = ParquetFG
    compute_framework = PyArrowTable

    @classmethod
    def calculate(
        cls, group: type[ParquetFG], data: SourceMatch, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return _read(group, data, features)
