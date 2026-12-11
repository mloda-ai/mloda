"""Pins the compute-framework-neutral CSV seam.

Contract:

  1. ``CsvFG.load_neutral`` RESOLVES a CSV into a lightweight, immutable ``FileSource``
     descriptor (``.path``, ``.format``, ``.columns``) instead of eagerly materializing a
     ``pyarrow.Table``. This decouples CSV input from pyarrow: any compute framework can
     later materialize the descriptor into its own native type.

  2. ``FileSource`` is a frozen dataclass subclassing the ``InputDataDescriptor`` marker;
     ``columns`` is normalized to a tuple in ``__post_init__`` so the descriptor stays
     hashable even when built from a list.

  3. A ``(FileSource, dict)`` transformer is registered with
     ``ComputeFrameworkTransformer`` and materializes a ``FileSource`` into a columnar
     ``dict[str, list[Any]]`` using only the stdlib.

  4. ``CsvFG.column_names`` discovers the header with the stdlib ``csv`` module,
     decoding UTF-8 explicitly and stripping a leading BOM.
"""

from __future__ import annotations

import csv
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from mloda.core.abstract_plugins.components.framework_transformer.cfw_transformer import (
    ComputeFrameworkTransformer,
)
from mloda.core.abstract_plugins.components.input_data.claim_route import SourceMatch
from mloda.core.abstract_plugins.components.input_data.file_source import FileSource
from mloda.core.abstract_plugins.components.input_data.input_data_descriptor import InputDataDescriptor
from mloda.core.abstract_plugins.implementation import loaded_implementations
from mloda.core.prepare.identify_feature_group import IdentifyFeatureGroupClass, resolve_or_raise
from mloda.provider import FeatureSet
from mloda.user import DataAccessCollection, Feature, GlobalFilter, Options, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
    PythonDictFramework,
)
from tests.mixins.reader_feature_groups.lazy_source_group import load_group


@pytest.fixture()
def csv_path() -> Iterator[str]:
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    # A: integer column, B: non-numeric (stays str), C: float column.
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["A", "B", "C"])
        writer.writerow(["1", "x", "1.5"])
        writer.writerow(["2", "y", "2.5"])
    yield path
    os.remove(path)


def _csv_fg() -> Any:
    return load_group("csv_fg", "CsvFG")


def _match(path: str | Path) -> SourceMatch:
    return SourceMatch(source=os.path.abspath(path), access=str(path))


def _feature_set(names: list[str]) -> FeatureSet:
    features = FeatureSet()
    for name in names:
        features.add(Feature(name))
    return features


class TestCsvLoadNeutralResolvesFileSource:
    """CsvFG.load_neutral returns a FileSource descriptor, not a materialized table."""

    def test_load_neutral_returns_file_source(self, csv_path: str) -> None:
        """load_neutral resolves to a FileSource descriptor, not a materialized pyarrow.Table."""
        features = _feature_set(["A", "B"])
        result = _csv_fg().load_neutral(_match(csv_path), features)

        assert isinstance(result, FileSource), f"Expected a FileSource descriptor, got {type(result)!r}"

    def test_file_source_carries_path_format_and_columns(self, csv_path: str) -> None:
        """FileSource pins ``.path`` / ``.format`` / ``.columns`` as an immutable, sorted tuple."""
        features = _feature_set(["A", "B"])
        result = _csv_fg().load_neutral(_match(csv_path), features)

        assert result.path == csv_path
        assert result.format == "csv"

        # Deterministic, stable column order: sorted, as an immutable tuple.
        assert isinstance(result.columns, tuple)
        assert result.columns == tuple(sorted(features.get_all_names()))
        assert set(result.columns) == {"A", "B"}

    def test_date_format_option_reaches_the_file_source(self, csv_path: str) -> None:
        features = FeatureSet()
        features.add(Feature("A", options={"date_format": "%m/%d/%Y"}))
        result = _csv_fg().load_neutral(_match(csv_path), features)

        assert result.date_format == "%m/%d/%Y"

    def test_date_format_defaults_to_none(self, csv_path: str) -> None:
        result = _csv_fg().load_neutral(_match(csv_path), _feature_set(["A"]))

        assert result.date_format is None

    @pytest.mark.parametrize(
        "bad",
        [
            *(f"%Y-%m-%d {d}" for d in ("%H", "%I", "%M", "%S", "%f", "%p", "%z", "%Z", "%c", "%x", "%X")),
            "%%",
            "%%-%%",
            *(f"%Y-%m-%d {d}" for d in ("%T", "%R", "%D", "%F", "%s", "%-d")),
            "",
            5,
            "no directive",
        ],
    )
    def test_invalid_date_format_is_rejected(self, csv_path: str, bad: Any) -> None:
        with pytest.raises(Exception, match="date_format"):
            mloda.run_all(
                [Feature("A", options={"date_format": bad})],
                compute_frameworks=[PythonDictFramework],
                data_access_collection=DataAccessCollection(files={csv_path}),
            )

    @pytest.mark.parametrize("good", ["%%H-%Y-%m-%d", "%Y/%m/%d"])
    def test_valid_date_format_is_accepted(self, csv_path: str, good: str) -> None:
        result = mloda.run_all(
            [Feature("A", options={"date_format": good})],
            compute_frameworks=[PythonDictFramework],
            data_access_collection=DataAccessCollection(files={csv_path}),
        )

        assert len(result) == 1


class TestFileSourceIsImmutableDescriptor:
    """FileSource is a small immutable value object marked as an input-data descriptor."""

    def test_file_source_is_an_input_data_descriptor(self) -> None:
        """The descriptor marker gates multi-hop materialization in root ingestion."""
        source = FileSource(path="data/x.csv", format="csv", columns=("A", "B"))
        assert isinstance(source, InputDataDescriptor)

    def test_file_source_columns_is_a_tuple(self) -> None:
        """``columns`` is normalized to an immutable ``tuple`` in ``__post_init__``."""
        source = FileSource(path="data/x.csv", format="csv", columns=["A", "B"])
        assert source.path == "data/x.csv"
        assert source.format == "csv"
        assert isinstance(source.columns, tuple)
        assert source.columns == ("A", "B")

    def test_file_source_is_frozen(self) -> None:
        """A FileSource must not allow attribute reassignment (immutable descriptor)."""
        source = FileSource(path="data/x.csv", format="csv", columns=["A", "B"])
        with pytest.raises(Exception):
            source.path = "data/y.csv"  # type: ignore[misc]

    def test_file_source_is_hashable(self) -> None:
        """A genuinely immutable descriptor must be hashable, even when built from a list."""
        source = FileSource(path="data/x.csv", format="csv", columns=["A", "B"])
        hash(source)  # must NOT raise


class TestFileSourceToDictTransformer:
    """A (FileSource, dict) transformer materializes the descriptor via the stdlib."""

    def test_transformer_map_has_file_source_dict_pair(self) -> None:
        """The registry exposes a ``(FileSource, dict)`` transformer."""
        transformer_map = ComputeFrameworkTransformer().transformer_map
        assert (FileSource, dict) in transformer_map, (
            f"Expected a (FileSource, dict) transformer. Registered pairs: {list(transformer_map)!r}"
        )

    def test_transformer_materializes_columnar_dict_with_typed_values(self, csv_path: str) -> None:
        """FileSource -> columnar ``dict[str, list]`` with typed (not stringified) values.

        Before the FileSource seam, PythonDict+CSV received typed values via the
        ``pa.Table -> dict`` path. The stdlib ``(FileSource -> dict)`` transformer must
        preserve that: an integer column stays ``int``, a float column stays ``float``,
        and a non-numeric column stays ``str``.
        """
        transformer_map = ComputeFrameworkTransformer().transformer_map
        transformer = transformer_map[(FileSource, dict)]

        source = FileSource(path=csv_path, format="csv", columns=["A", "B", "C"])
        materialized = transformer.transform(FileSource, dict, source, None)

        assert isinstance(materialized, dict)
        assert set(materialized.keys()) == {"A", "B", "C"}

        # Integer column: real ints, not strings.
        assert materialized["A"] == [1, 2]
        assert all(isinstance(v, int) and not isinstance(v, bool) for v in materialized["A"])

        # Float column: real floats, not strings.
        assert materialized["C"] == [1.5, 2.5]
        assert all(isinstance(v, float) for v in materialized["C"])

        # Non-numeric column: stays str.
        assert materialized["B"] == ["x", "y"]
        assert all(isinstance(v, str) for v in materialized["B"])


class TestCsvHeaderIsUtf8Decoded:
    """Header discovery must decode UTF-8 explicitly and strip a leading BOM."""

    def test_column_names_decodes_utf8_and_strips_bom(self) -> None:
        """A UTF-8 header (with a non-ASCII name and a BOM) is decoded correctly.

        The file is written as explicit UTF-8 bytes prefixed with a UTF-8 BOM
        (``\\xef\\xbb\\xbf``). This makes the assertion deterministic regardless of the
        CI locale: it can only pass with an explicit ``utf-8-sig`` decode.
        """
        fd, path = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        content = "café,B\n1,3\n2,4\n"
        with open(path, "wb") as f:
            f.write(b"\xef\xbb\xbf" + content.encode("utf-8"))
        try:
            names = list(_csv_fg().column_names(path))

            assert names[0] == "café", f"expected 'café' as the first header, got {names[0]!r}"
            assert not names[0].startswith("\ufeff"), f"BOM leaked into the first header: {names[0]!r}"
            assert names == ["café", "B"]
        finally:
            os.remove(path)


@pytest.fixture()
def csv_path_with_blanks_and_embedded_newline() -> Iterator[str]:
    """One quoted embedded-newline row, a blank interior line, and a trailing blank line."""
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["A", "B"])
        writer.writerow(["1", "line1\nline2"])
        writer.writerow([])
        writer.writerow(["2", "y"])
        writer.writerow([])
    yield path
    os.remove(path)


class TestCsvFGCountRows:
    """CsvFG.count_rows counts like FileSourceDictTransformer, dict framework only."""

    def test_count_rows_matches_transformer_row_count(self, csv_path_with_blanks_and_embedded_newline: str) -> None:
        transformer_map = ComputeFrameworkTransformer().transformer_map
        transformer = transformer_map[(FileSource, dict)]
        source = FileSource(path=csv_path_with_blanks_and_embedded_newline, format="csv", columns=("A", "B"))
        materialized = transformer.transform(FileSource, dict, source, None)
        expected = len(materialized["A"])

        match = _match(csv_path_with_blanks_and_embedded_newline)
        assert _csv_fg().count_rows(match, PythonDictFramework) == expected

    def test_count_rows_raises_value_error_on_ragged_row_like_the_transformer(self, tmp_path: Path) -> None:
        """A short data row is a ValueError in FileSourceDictTransformer; count_rows must match."""
        path = tmp_path / "ragged.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["A", "B"])
            writer.writerow(["1"])

        transformer_map = ComputeFrameworkTransformer().transformer_map
        transformer = transformer_map[(FileSource, dict)]
        source = FileSource(path=str(path), format="csv", columns=("A", "B"))

        with pytest.raises(ValueError):
            transformer.transform(FileSource, dict, source, None)
        with pytest.raises(ValueError):
            _csv_fg().count_rows(_match(path), PythonDictFramework)

    def test_count_rows_raises_oserror_for_absent_file_under_dict_framework(self, tmp_path: Path) -> None:
        with pytest.raises(OSError):
            _csv_fg().count_rows(_match(tmp_path / "absent.csv"), PythonDictFramework)

    def test_count_rows_counts_zero_for_empty_and_header_only_files(self, tmp_path: Path) -> None:
        empty_path = tmp_path / "empty.csv"
        empty_path.write_bytes(b"")
        assert _csv_fg().count_rows(_match(empty_path), PythonDictFramework) == 0

        header_only_path = tmp_path / "header_only.csv"
        with open(header_only_path, "w", newline="") as f:
            csv.writer(f).writerow(["A", "B"])
        assert _csv_fg().count_rows(_match(header_only_path), PythonDictFramework) == 0

    def test_count_rows_counts_a_value_above_the_default_field_limit(self, tmp_path: Path) -> None:
        from tests.mixins.reader_feature_groups.format_file_writers import write_csv

        path = tmp_path / "wide_count.csv"
        write_csv(path, {"wide_cnt_key": [1, 2, 3], "wide_cnt_text": ["a", "x" * 200_000, "c"]})

        assert _csv_fg().count_rows(_match(path), PythonDictFramework) == 3

    def test_count_rows_is_none_under_non_dict_frameworks(self, csv_path_with_blanks_and_embedded_newline: str) -> None:
        match = _match(csv_path_with_blanks_and_embedded_newline)
        assert _csv_fg().count_rows(match, PyArrowTable) is None
        assert _csv_fg().count_rows(match, PandasDataFrame) is None

    def test_count_rows_is_none_for_a_non_dict_framework_even_when_the_file_is_absent(self, tmp_path: Path) -> None:
        """expected_data_framework is checked first, so an absent file never reaches an OSError."""
        match = _match(tmp_path / "absent.csv")
        assert _csv_fg().count_rows(match, PyArrowTable) is None
        assert _csv_fg().count_rows(match, PandasDataFrame) is None

    def test_count_rows_reports_none_for_a_load_neutral_overriding_subclass(
        self, csv_path_with_blanks_and_embedded_newline: str
    ) -> None:
        base = _csv_fg()

        class _CsvCountRowsLoadNeutralProbeFG(base):  # type: ignore[misc,valid-type]
            @classmethod
            def match_feature_group_criteria(cls, *args: Any, **kwargs: Any) -> bool:
                return False

            @classmethod
            def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
                return super().load_neutral(match, features)

        match = _match(csv_path_with_blanks_and_embedded_newline)
        assert _CsvCountRowsLoadNeutralProbeFG.count_rows(match, PythonDictFramework) is None
        del _CsvCountRowsLoadNeutralProbeFG

    def test_count_rows_reports_none_for_a_subclass_with_a_dict_loader(
        self, csv_path_with_blanks_and_embedded_newline: str, make_implementation: Any
    ) -> None:
        base = _csv_fg()

        class _CsvCountRowsLoaderProbeFG(base):  # type: ignore[misc,valid-type]
            @classmethod
            def match_feature_group_criteria(cls, *args: Any, **kwargs: Any) -> bool:
                return False

        probe_impl = make_implementation(_CsvCountRowsLoaderProbeFG, PythonDictFramework, lambda g, m, f: {})

        assert probe_impl in loaded_implementations()

        match = _match(csv_path_with_blanks_and_embedded_newline)
        assert _CsvCountRowsLoaderProbeFG.count_rows(match, PythonDictFramework) is None
        assert base.count_rows(match, PythonDictFramework) is not None


def _framework(name: str) -> Any:
    import importlib

    modules = {
        "PythonDictFramework": ("python_dict.python_dict_framework", None),
        "PyArrowTable": ("pyarrow.table", None),
        "PandasDataFrame": ("pandas.dataframe", "pandas"),
        "PolarsDataFrame": ("polars.dataframe", "polars"),
        "DuckDBFramework": ("duckdb.duckdb_framework", "duckdb"),
    }
    module, dependency = modules[name]
    if dependency is not None:
        pytest.importorskip(dependency)
    return getattr(importlib.import_module(f"mloda_plugins.compute_framework.base_implementations.{module}"), name)


class TestCsvDateFormatEndToEnd:
    """Issue reproduction: US-style text dates read with ``date_format`` filter as dates on every framework."""

    @pytest.mark.parametrize(
        "framework_name",
        ["PythonDictFramework", "PyArrowTable", "PandasDataFrame", "PolarsDataFrame", "DuckDBFramework"],
    )
    def test_date_range_filter_on_declared_date_format_column(self, tmp_path: Path, framework_name: str) -> None:
        from datetime import date

        from tests.helpers.frame_records import records_from_frame
        from tests.mixins.reader_feature_groups.format_file_writers import write_csv

        framework = _framework(framework_name)
        path = tmp_path / "orders.csv"
        write_csv(path, {"Date": ["11/15/2025", "10/03/2026", "01/20/2027"], "Amount": [10, 20, 30]})
        global_filter = GlobalFilter()
        global_filter.add_filter(
            "Date", "range", {"min": date(2026, 10, 1), "max": date(2026, 12, 31), "max_exclusive": False}
        )
        options = {"date_format": "%m/%d/%Y"}
        connections: dict[str, Any] = {}
        if framework_name == "DuckDBFramework":
            import duckdb

            connections["warehouse"] = duckdb.connect()

        result = mloda.run_all(
            [Feature("Date", options=options), Feature("Amount", options=options)],
            compute_frameworks=[framework],
            data_access_collection=DataAccessCollection(files={str(path)}, connections=connections or None),
            global_filter=global_filter,
        )

        records = records_from_frame(result[0])
        assert [int(r["Amount"]) for r in records] == [20]


class TestCsvValueAboveFieldLimit:
    """A value above the default csv field limit reads on every framework and leaves the limit untouched."""

    @pytest.mark.parametrize("framework_name", ["PythonDictFramework", "PyArrowTable"])
    def test_long_value_is_read_intact(self, tmp_path: Path, framework_name: str) -> None:
        from tests.helpers.frame_records import records_from_frame
        from tests.mixins.reader_feature_groups.format_file_writers import write_csv

        long_value = "x" * 200_000
        path = tmp_path / "wide.csv"
        write_csv(path, {"wide_fl_key": [1, 2, 3], "wide_fl_text": ["a", long_value, "c"]})
        limit_before = csv.field_size_limit()

        result = mloda.run_all(
            [Feature("wide_fl_key"), Feature("wide_fl_text")],
            compute_frameworks=[_framework(framework_name)],
            data_access_collection=DataAccessCollection(files={str(path)}),
        )

        records = records_from_frame(result[0])
        assert len(records) == 3
        assert long_value in [r["wide_fl_text"] for r in records]
        assert csv.field_size_limit() == limit_before


class TestCsvHeaderParseError:
    """A header larger than the default csv field limit (131,072) raises csv.Error; it must be a per-file failure."""

    @staticmethod
    def _oversized(path: Path) -> None:
        path.write_text("x" * (131_072 + 1000))

    def test_a_folder_with_an_unparseable_header_and_a_valid_csv_resolves_the_valid_one(self, tmp_path: Path) -> None:
        folder = tmp_path / "hdr_folder"
        folder.mkdir()
        self._oversized(folder / "a_bad.csv")
        good = folder / "b_good.csv"
        good.write_text("csv_hdr_err_col\n1\n")
        feature = Feature("csv_hdr_err_col")

        result = IdentifyFeatureGroupClass.evaluate(
            feature, {_csv_fg(): {PyArrowTable}}, None, DataAccessCollection(folders={"hdr_dir": str(folder)})
        )

        assert _csv_fg() in result.identified
        assert feature.input_data_match is not None
        assert feature.input_data_match[1].source == os.path.abspath(good)

    def test_pointed_at_the_unparseable_file_aborts_with_the_reason(self, tmp_path: Path) -> None:
        bad = tmp_path / "hdr_bad.csv"
        self._oversized(bad)
        feature = Feature("csv_hdr_err_col", Options({"CsvFG": str(bad)}))

        with pytest.raises(ValueError) as exc_info:
            resolve_or_raise(feature, {_csv_fg(): {PyArrowTable}}, None, None)

        assert os.path.abspath(bad) in str(exc_info.value)
        assert "could not read its columns" in str(exc_info.value)
