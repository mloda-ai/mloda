"""Column-semantics introspection for duckdb relations (epic #518, Fix 3).

Per-type ordered/temporal classification (incl. ``INTERVAL``) and zones for duckdb types.
"""

from typing import Any
import logging

import pytest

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


@pytest.mark.skipif(duckdb is None, reason="DuckDB is not installed. Skipping this test.")
class TestDuckdbOrderedTemporalSemantics:
    @pytest.mark.parametrize(
        "expr, ordered, temporal",
        [
            ("INTERVAL 1 HOUR", True, True),
            ("42::INTEGER", True, False),
            ("42::BIGINT", True, False),
            ("1.5::DOUBLE", True, False),
            ("1.5::DECIMAL(10,2)", True, False),
            ("'x'::VARCHAR", False, False),
            ("TRUE", False, False),
            ("TIMESTAMP '2021-01-01'", True, True),
            ("DATE '2021-01-01'", True, True),
        ],
    )
    def test_ordered_and_temporal_per_type(self, connection: Any, expr: str, ordered: bool, temporal: bool) -> None:
        sem = column_semantics(connection.sql(f"SELECT {expr} AS c"), "c")
        assert (sem.is_ordered, sem.is_temporal) == (ordered, temporal)


@pytest.mark.skipif(duckdb is None, reason="DuckDB is not installed. Skipping this test.")
class TestDuckdbColumnKind:
    @pytest.mark.parametrize(
        "expr, kind",
        [
            ("42::INTEGER", "numeric"),
            ("42::HUGEINT", "numeric"),
            ("1.5::DOUBLE", "numeric"),
            ("1.5::DECIMAL(10,2)", "numeric"),
            ("DATE '2021-01-01'", "date"),
            ("TIMESTAMP '2021-01-01'", "timestamp"),
            ("TIMESTAMP_MS '2021-01-01'", "timestamp"),
            ("TIMESTAMPTZ '2021-01-01 01:30:00+00'", "timestamp"),
            ("INTERVAL 1 HOUR", "duration"),
            ("'x'::VARCHAR", None),
            ("TRUE", None),
            ("TIME '01:02:03'", "time"),
            ("'01:02:03+00'::TIMETZ", "time"),
        ],
    )
    def test_kind(self, connection: Any, expr: str, kind: str | None) -> None:
        assert column_semantics(connection.sql(f"SELECT {expr} AS c"), "c").kind == kind

    @pytest.mark.parametrize(
        "expr, expected",
        [
            ("42::INTEGER", True),
            ("42::HUGEINT", True),
            ("1.5::DOUBLE", False),
            ("1.5::DECIMAL(10,2)", False),
            ("TRUE", False),
            ("INTERVAL 1 HOUR", False),
        ],
    )
    def test_is_integer(self, connection: Any, expr: str, expected: bool) -> None:
        assert column_semantics(connection.sql(f"SELECT {expr} AS c"), "c").is_integer is expected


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
        assert sem.is_tz_aware is True
        assert sem.tz == "America/New_York"

    def test_native_timestamptz_without_zone_is_aware_with_unknown_zone(self, connection: Any) -> None:
        from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_relation import DuckdbRelation

        relation = DuckdbRelation(connection, connection.sql("SELECT TIMESTAMPTZ '2021-01-01 01:30:00+00' AS ts"))
        sem = column_semantics(relation, "ts")
        assert sem.is_tz_aware is True
        assert sem.tz is None

    def test_naive_timestamp_has_no_zone(self, connection: Any) -> None:
        sem = column_semantics(connection.sql("SELECT TIMESTAMP '2021-01-01 01:30:00' AS ts"), "ts")
        assert sem.is_tz_aware is False
        assert sem.tz is None

    def test_column_named_time_zone_does_not_shadow_relation_attribute(self, connection: Any) -> None:
        rel = connection.sql("SELECT TIMESTAMPTZ '2021-01-01 01:30:00+00' AS ts, 'x' AS time_zone")
        sem = column_semantics(rel, "ts")
        assert sem.is_tz_aware is True
        assert sem.tz is None
