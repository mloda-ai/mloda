from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, TimeUnit
from mloda.core.abstract_plugins.components.contract.time_value import (
    ISO_OFFSET_PATTERN,
    ISO_RANGE_PATTERN,
    duration_micros,
    mixed_time_text_error,
    time_text_error,
)
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda_plugins.compute_framework.base_implementations.duckdb import duckdb_type_semantics
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_relation import DuckdbRelation
from mloda_plugins.compute_framework.base_implementations.sql.sql_base_merge_engine import SqlBaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    pick_helper_column_name,
    pick_rename_prefix,
    quote_ident,
)

try:
    import duckdb
except ImportError:
    duckdb = None  # type: ignore[assignment]

_FINER = [TimeUnit.SECOND, TimeUnit.MILLISECOND, TimeUnit.MICROSECOND, TimeUnit.NANOSECOND]
_WALL_TYPES = {
    TimeUnit.SECOND: "TIMESTAMP_S",
    TimeUnit.MILLISECOND: "TIMESTAMP_MS",
    TimeUnit.MICROSECOND: "TIMESTAMP",
    TimeUnit.NANOSECOND: "TIMESTAMP_NS",
}
_SQL_TYPES = {ColumnKind.DATE: "DATE", ColumnKind.INSTANT: "TIMESTAMPTZ"}
_INSTANT_TYPES = {TimeUnit.MICROSECOND: "TIMESTAMPTZ", TimeUnit.NANOSECOND: "TIMESTAMPTZ_NS"}


class DuckDBMergeEngine(SqlBaseMergeEngine):
    column_classifier = duckdb_type_semantics.column_semantics

    def check_import(self) -> None:
        if duckdb is None:
            raise ImportError("DuckDB is not installed. To be able to use this framework, please install duckdb.")

    def _align_time_keys(self, left_data: Any, right_data: Any, pairs: list[tuple[str, str]]) -> tuple[Any, Any]:
        """Cast the coarser column of each key pair to the finer unit; DuckDB compares zones natively."""
        left_casts: dict[str, str] = {}
        right_casts: dict[str, str] = {}
        for left_col, right_col in pairs:
            left_sem = duckdb_type_semantics.column_semantics(left_data, left_col)
            right_sem = duckdb_type_semantics.column_semantics(right_data, right_col)
            if left_sem is None or right_sem is None or left_sem.unit is None or right_sem.unit is None:
                continue
            if left_sem.unit is right_sem.unit:
                continue
            types = _INSTANT_TYPES if left_sem.kind is ColumnKind.INSTANT else _WALL_TYPES
            finer = max(left_sem.unit, right_sem.unit, key=_FINER.index)
            if left_sem.unit is not finer:
                left_casts[left_col] = types[finer]
            else:
                right_casts[right_col] = types[finer]
        return self._cast_columns(left_data, left_casts), self._cast_columns(right_data, right_casts)

    @staticmethod
    def _cast_columns(data: Any, casts: dict[str, str]) -> Any:
        if not casts:
            return data
        replaced = ", ".join(f"CAST({quote_ident(c)} AS {t}) AS {quote_ident(c)}" for c, t in casts.items())
        return data.project(f"* REPLACE ({replaced})")

    def _merge_relations(self, left_data: Any, right_data: Any, union_all: bool) -> Any:
        if self.framework_connection is None:
            raise ValueError("Framework connection is not set. Please set the framework connection before merging.")
        left_proj, right_proj = self._union_projections(left_data, right_data)
        left_rel = left_data._relation.project(left_proj)
        right_rel = right_data._relation.project(right_proj)
        unioned = left_rel.union(right_rel)
        if not union_all:
            unioned = unioned.distinct()
        return DuckdbRelation(self.framework_connection, unioned, DuckdbRelation._kept_zones(left_data, right_data))

    def _merge_asof(
        self,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
        asof_config: AsOfJoinConfig,
    ) -> Any:
        left_by = left_index.index if left_index.is_multi_index() else (left_index.index[0],)
        right_by = right_index.index if right_index.is_multi_index() else (right_index.index[0],)
        left_cols, right_cols, right_extra = self._check_asof_columns(
            left_data, right_data, left_by, right_by, asof_config
        )

        if self.framework_connection is None:
            raise ValueError("Framework connection not set. SQL merge engine requires a connection from the framework.")
        if asof_config.direction == "nearest":
            raise ValueError("DuckDBMergeEngine asof does not support direction='nearest'.")

        if asof_config.direction == "backward":
            op, time_order = (">=" if asof_config.allow_exact_matches else ">"), "DESC"
        else:
            op, time_order = ("<=" if asof_config.allow_exact_matches else "<"), "ASC"

        taken = {*left_cols, *right_cols}
        lid_name = pick_helper_column_name(taken)
        rn_name = pick_helper_column_name({*taken, lid_name})
        prefix = pick_rename_prefix("_mloda_r", right_cols, [*left_cols, lid_name, rn_name])
        lid, rn = quote_ident(lid_name), quote_ident(rn_name)

        lt, rt = asof_config.left_time_column, asof_config.right_time_column

        rmap = {c: f"{prefix}{c}" for c in right_cols}
        left_rel = left_data._relation.project(f"*, ROW_NUMBER() OVER () AS {lid}").set_alias("L")
        right_proj = ", ".join(f"{quote_ident(c)} AS {quote_ident(rmap[c])}" for c in right_cols)
        right_rel = right_data._relation.project(right_proj).set_alias("R")

        conds = [f"L.{quote_ident(lb)} = R.{quote_ident(rmap[rb])}" for lb, rb in zip(left_by, right_by)]
        conds.append(f"L.{quote_ident(lt)} {op} R.{quote_ident(rmap[rt])}")
        tolerance = asof_config.tolerance
        if tolerance is not None and self._classify(left_data, lt) is None:
            tolerance = None  # A NULL-typed column matches nothing, and NULL - INTERVAL does not bind.
        qlt, qrt_on = f"L.{quote_ident(lt)}", f"R.{quote_ident(rmap[rt])}"
        if isinstance(tolerance, timedelta):
            interval = f"to_microseconds({duration_micros(tolerance)})"
            if asof_config.direction == "backward":
                conds.append(f"{qrt_on} >= {qlt} - {interval}")
            else:
                conds.append(f"{qrt_on} <= {qlt} + {interval}")
        elif tolerance is not None:
            conds.append(f"ABS({qlt} - {qrt_on}) <= {float(tolerance)}")
        on_clause = " AND ".join(conds)

        joined = left_rel.join(right_rel, on_clause, how="left")

        qrt = quote_ident(rmap[rt])
        order_keys = [f"({qrt} IS NULL)", f"{qrt} {time_order}"]
        order_keys += [f"{quote_ident(rmap[c])} ASC" for c in right_extra]
        ranked = joined.project(f"*, ROW_NUMBER() OVER (PARTITION BY {lid} ORDER BY {', '.join(order_keys)}) AS {rn}")
        picked = ranked.filter(f"{rn} = 1")

        final_proj = [f"{quote_ident(c)} AS {quote_ident(c)}" for c in left_cols]
        final_proj += [f"{quote_ident(rmap[c])} AS {quote_ident(c)}" for c in right_extra]
        result = picked.project(", ".join(final_proj))
        return DuckdbRelation(self.framework_connection, result, DuckdbRelation._kept_zones(left_data, right_data))

    def _coerce_asof_time_column(self, data: Any, column: str, empty_kind: ColumnKind | None = None) -> Any:
        qc = quote_ident(column)
        text = f"NULLIF(CAST({qc} AS VARCHAR), '')"
        valid = f"regexp_full_match({text}, '{ISO_RANGE_PATTERN}')"
        unread = f"{text} IS NOT NULL AND NOT coalesce({valid}, false)"
        present, invalid, bad, dates, aware = (
            data.aggregate(
                f"COUNT({text}) AS a, COUNT(*) FILTER (WHERE {unread}) AS b, first({text}) FILTER (WHERE {unread}) AS c, "
                f"COUNT(*) FILTER (WHERE {valid} AND length({text}) = 10) AS d, "
                f"COUNT(*) FILTER (WHERE {valid} AND regexp_matches({text}, '{ISO_OFFSET_PATTERN}')) AS e"
            )
            .to_arrow_table()
            .to_pylist()[0]
            .values()
        )
        if invalid:
            raise time_text_error(column, bad)
        wall = present - dates - aware
        if sum(bool(n) for n in (dates, aware, wall)) > 1:
            raise mixed_time_text_error(column)
        if not present and empty_kind is None:
            return data
        kind = empty_kind if not present else ColumnKind.DATE if dates else ColumnKind.INSTANT if aware else None
        sql_type = _SQL_TYPES.get(kind, "TIMESTAMP") if kind is not None else "TIMESTAMP"
        parsed = f"TRY_CAST({text} AS {sql_type})"
        unread_value = (
            data.aggregate(f"first({text}) FILTER (WHERE {text} IS NOT NULL AND {parsed} IS NULL) AS u")
            .to_arrow_table()[0][0]
            .as_py()
        )
        if unread_value is not None:
            raise time_text_error(column, unread_value)
        result = data.project(f"* REPLACE ({parsed} AS {qc})")
        return result.with_time_zone(column, "UTC") if sql_type == "TIMESTAMPTZ" else result

    def _project_columns(self, data: Any, columns: Sequence[tuple[str, str]]) -> Any:
        return data.project(", ".join(f"{quote_ident(source)} AS {quote_ident(target)}" for target, source in columns))

    def _set_alias(self, data: Any, alias: str) -> Any:
        return data.set_alias(alias)

    def _join_relation(self, left: Any, right: Any, condition: str, how: str) -> Any:
        return left.join(right, condition, how=how)
