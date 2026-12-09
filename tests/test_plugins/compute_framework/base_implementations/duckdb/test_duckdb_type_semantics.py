"""Column-semantics introspection for duckdb relations (epic #518, Fix 3).

Per-type kind, unit and zone (incl. ``INTERVAL``, ``TIMETZ`` and ``NULL``) for duckdb types.
"""

from typing import Any
import logging

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_type_semantics import (
    column_semantics,
    nan_condition,
)

logger = logging.getLogger(__name__)

try:
    import duckdb
except ImportError:
    logger.warning("DuckDB is not installed. Some tests will be skipped.")
    duckdb = None  # type: ignore[assignment]

IS_DUCKDB_1X = duckdb is not None and duckdb.__version__.startswith("1.")


def DUCKDB_1X_SKIP(reason: str) -> pytest.MarkDecorator:
    return pytest.mark.skipif(IS_DUCKDB_1X, reason=reason)


@pytest.mark.skipif(duckdb is None, reason="DuckDB is not installed. Skipping this test.")
class TestDuckdbColumnKind:
    @pytest.mark.parametrize(
        "expr, expected",
        [
            ("42::INTEGER", ColumnSemantics(ColumnKind.NUMBER, is_integer=True)),
            ("42::BIGINT", ColumnSemantics(ColumnKind.NUMBER, is_integer=True)),
            ("42::HUGEINT", ColumnSemantics(ColumnKind.NUMBER, is_integer=True)),
            ("42::VARINT", ColumnSemantics(ColumnKind.NUMBER, is_integer=True)),
            ("1.5::DOUBLE", ColumnSemantics(ColumnKind.NUMBER)),
            ("1.5::DECIMAL(10,2)", ColumnSemantics(ColumnKind.NUMBER)),
            ("DATE '2021-01-01'", ColumnSemantics(ColumnKind.DATE)),
            ("TIMESTAMP '2021-01-01'", ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND)),
            ("TIMESTAMP_S '2021-01-01'", ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.SECOND)),
            ("TIMESTAMP_MS '2021-01-01'", ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MILLISECOND)),
            ("TIMESTAMP_NS '2021-01-01'", ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.NANOSECOND)),
            ("TIMESTAMPTZ '2021-01-01 01:30:00+00'", ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND)),
            pytest.param(
                "TIMESTAMPTZ_NS '2021-01-01 01:30:00+00'",
                ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.NANOSECOND),
                marks=DUCKDB_1X_SKIP("DuckDB 1.x has no TIMESTAMPTZ_NS type"),
            ),
            ("INTERVAL 1 HOUR", ColumnSemantics(ColumnKind.DURATION)),
            ("'x'::VARCHAR", ColumnSemantics(ColumnKind.TEXT)),
            ("TRUE", ColumnSemantics(ColumnKind.BOOLEAN)),
            ("TIME '01:02:03'", ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.MICROSECOND)),
            ("TIME_NS '01:02:03'", ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.NANOSECOND)),
            ("'01:02:03+00'::TIMETZ", ColumnSemantics(ColumnKind.OTHER)),
            ("'x'::BLOB", ColumnSemantics(ColumnKind.OTHER)),
            pytest.param("NULL", None, marks=DUCKDB_1X_SKIP("DuckDB 1.x types a bare NULL as INTEGER")),
        ],
    )
    def test_semantics_per_type(self, connection: Any, expr: str, expected: ColumnSemantics | None) -> None:
        assert column_semantics(connection.sql(f"SELECT {expr} AS c"), "c") == expected

    def test_native_enum_is_text(self, connection: Any) -> None:
        connection.execute("CREATE TYPE mood AS ENUM ('sad', 'happy')")
        relation = connection.sql("SELECT 'happy'::mood AS c")
        assert column_semantics(relation, "c") == ColumnSemantics(ColumnKind.TEXT)


@pytest.mark.skipif(duckdb is None, reason="DuckDB is not installed. Skipping this test.")
class TestDuckdbNanConditionExactLookup:
    def test_case_mismatched_name_raises(self, connection: Any) -> None:
        relation = connection.sql("SELECT 1.5::DOUBLE AS Ratio")
        with pytest.raises(ValueError, match="ratio"):
            nan_condition(relation, "ratio")

    def test_exact_name_resolves(self, connection: Any) -> None:
        relation = connection.sql("SELECT 1.5::DOUBLE AS Ratio")
        assert nan_condition(relation, "Ratio") == 'isnan("Ratio")'


@pytest.mark.skipif(duckdb is None, reason="DuckDB is not installed. Skipping this test.")
class TestDuckdbZoneSemantics:
    def test_recorded_zone_is_reported(self, connection: Any) -> None:
        import pyarrow as pa

        from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_relation import DuckdbRelation

        table = pa.table({"ts": pa.array([1, 2], type=pa.timestamp("us", tz="America/New_York"))})
        sem = column_semantics(DuckdbRelation.from_arrow(connection, table), "ts")
        assert sem == ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="America/New_York")

    def test_native_timestamptz_without_zone_is_instant_with_unknown_zone(self, connection: Any) -> None:
        from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_relation import DuckdbRelation

        relation = DuckdbRelation(connection, connection.sql("SELECT TIMESTAMPTZ '2021-01-01 01:30:00+00' AS ts"))
        sem = column_semantics(relation, "ts")
        assert sem is not None
        assert sem.kind is ColumnKind.INSTANT
        assert sem.zone is None

    def test_column_named_time_zone_does_not_shadow_relation_attribute(self, connection: Any) -> None:
        rel = connection.sql("SELECT TIMESTAMPTZ '2021-01-01 01:30:00+00' AS ts, 'x' AS time_zone")
        sem = column_semantics(rel, "ts")
        assert sem is not None
        assert sem.is_tz_aware is True
        assert sem.zone is None
