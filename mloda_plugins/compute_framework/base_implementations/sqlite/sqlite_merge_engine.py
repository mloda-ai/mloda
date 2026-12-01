# Annotations stay strings so the pa.DataType signature below does not dereference pa at import time.
from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    ComparisonContract,
)
from mloda.core.abstract_plugins.components.contract.time_value import duration_micros
from mloda.core.abstract_plugins.components.contract.value_inspection import iso8601_text_awareness
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda.user import JoinType
from mloda_plugins.compute_framework.base_implementations.sql import sql_type_semantics
from mloda_plugins.compute_framework.base_implementations.sql.sql_base_merge_engine import SqlBaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    pick_helper_column_name,
    quote_ident,
    quote_value,
)
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_instant import (
    IN_ZONE_FN,
    INSTANT_FN,
    is_date_or_timestamp,
    register_instant_function,
)
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import (
    SqliteRelation,
    _compatible_arrow_type,
    _next_table_name,
)
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_value_sample import sample_string_values

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


class SqliteMergeEngine(SqlBaseMergeEngine):
    column_classifier = sql_type_semantics.column_semantics

    def _merge_relations(self, left_data: Any, right_data: Any, union_all: bool) -> Any:
        if self.framework_connection is None:
            raise ValueError("Framework connection is not set. Please set the framework connection before merging.")
        left_hints, right_hints = left_data.type_hints, right_data.type_hints
        hinted = not (left_hints is None or right_hints is None or None in left_hints or None in right_hints)
        right_exprs: dict[str, str] = {}
        if hinted:
            left_types = dict(zip(left_data.columns, left_hints, strict=True))
            for c, rv in zip(right_data.columns, right_hints, strict=True):
                lv = left_types.get(c)
                if lv is not None and self._is_zone_mismatch(lv, rv):
                    right_exprs[c] = f"{IN_ZONE_FN}({quote_ident(c)}, {quote_value(lv.tz)}) AS {quote_ident(c)}"
        if right_exprs:
            register_instant_function(self.framework_connection)
        left_proj, right_proj = self._union_projections(left_data, right_data, right_exprs)
        union_keyword = "UNION ALL" if union_all else "UNION"
        left_ref = quote_ident(left_data.table_name)
        right_ref = quote_ident(right_data.table_name)
        sql = f" SELECT {left_proj} FROM {left_ref} {union_keyword} SELECT {right_proj} FROM {right_ref} "  # nosec

        def merged(left_list: Sequence[Any], right_list: Sequence[Any], hinted: bool = False) -> list[Any]:
            lt = dict(zip(left_data.columns, left_list, strict=True))
            rt = dict(zip(right_data.columns, right_list, strict=True))

            def union(lv: pa.DataType, rv: pa.DataType) -> pa.DataType | None:
                if hinted and lv != rv:
                    lv, rv = (pa.int64() if pa.types.is_boolean(t) else t for t in (lv, rv))
                return self._union_column_type(lv, rv)

            return [
                union(lt[c], rt[c]) if c in lt and c in rt else (lt[c] if c in lt else rt[c])
                for c in sorted(set(lt) | set(rt))
            ]

        fallback = merged(left_data._affinity_types(), right_data._affinity_types())
        if not hinted:
            return self._execute_sql(sql, fallback_types=fallback)
        return self._execute_sql(sql, types=merged(left_hints, right_hints, True), fallback_types=fallback)

    @staticmethod
    def _is_zone_mismatch(left: pa.DataType | None, right: pa.DataType | None) -> bool:
        return bool(
            left is not None
            and right is not None
            and pa.types.is_timestamp(left)
            and pa.types.is_timestamp(right)
            and left.tz is not None
            and right.tz is not None
            and left.tz != right.tz
            and left.unit == right.unit
        )

    @staticmethod
    def _union_column_type(left: pa.DataType | None, right: pa.DataType | None) -> pa.DataType | None:
        """Equal types keep the type, an int/float mix widens, two tz-aware timestamps of different zones keep
        the left type (side-order dependent), any other mix is string."""
        if left is None or right is None or left == right:
            return _compatible_arrow_type(left, right)
        if SqliteMergeEngine._is_zone_mismatch(left, right):
            return left
        numeric = (pa.types.is_integer, pa.types.is_floating)
        if any(f(left) for f in numeric) and any(f(right) for f in numeric):
            return _compatible_arrow_type(left, right)
        return pa.string()

    def join_logic(
        self,
        join_type: JoinType,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
    ) -> Any:
        left_keys = list(left_index.index)
        right_keys = list(right_index.index)
        temporal = [
            i
            for i, (lk, rk) in enumerate(zip(left_keys, right_keys))
            if lk in left_data.columns
            and rk in right_data.columns
            and is_date_or_timestamp(left_data, lk)
            and is_date_or_timestamp(right_data, rk)
        ]
        if not temporal or self.framework_connection is None:
            return super().join_logic(join_type, left_data, right_data, left_index, right_index)

        conn: sqlite3.Connection = self.framework_connection
        register_instant_function(conn)
        taken = {*left_data.columns, *right_data.columns}
        left_helpers: list[str] = []
        right_helpers: list[str] = []
        for _ in temporal:
            for helpers in (left_helpers, right_helpers):
                name = pick_helper_column_name({*taken, *left_helpers, *right_helpers})
                helpers.append(name)

        def materialize(data: Any, keys: list[str], helpers: list[str]) -> Any:
            extra = ", ".join(
                f"{INSTANT_FN}({quote_ident(keys[i])}) AS {quote_ident(h)}" for i, h in zip(temporal, helpers)
            )
            new_name = _next_table_name()
            conn.execute(
                f"CREATE TEMP TABLE {quote_ident(new_name)} AS "  # nosec
                f"SELECT *, {extra} FROM {quote_ident(data.table_name)}"
            )
            hints = data.type_hints
            types = None if hints is None else [*hints, *(pa.int64() for _ in helpers)]
            fallback = [*data._affinity_types(), *(pa.int64() for _ in helpers)]
            return SqliteRelation(conn, new_name, _is_view=False, _types=types, _fallback_types=fallback)

        left_mat = materialize(left_data, left_keys, left_helpers)
        right_mat = materialize(right_data, right_keys, right_helpers)
        for i, lh, rh in zip(temporal, left_helpers, right_helpers):
            left_keys[i] = lh
            right_keys[i] = rh
        result = super().join_logic(join_type, left_mat, right_mat, Index(tuple(left_keys)), Index(tuple(right_keys)))
        hidden = {*left_helpers, *right_helpers}
        return result.select(*[c for c in result.columns if c not in hidden])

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
            raise ValueError("SqliteMergeEngine asof does not support direction='nearest'.")

        if asof_config.direction == "backward":
            op = "<=" if asof_config.allow_exact_matches else "<"
            time_order = "DESC"
        else:
            op = ">=" if asof_config.allow_exact_matches else ">"
            time_order = "ASC"

        left_ref = quote_ident(left_data.table_name)
        right_ref = quote_ident(right_data.table_name)

        lt = quote_ident(asof_config.left_time_column)
        rt = quote_ident(asof_config.right_time_column)

        temporal = is_date_or_timestamp(left_data, asof_config.left_time_column)
        by_temporal = [
            i
            for i, (lb, rb) in enumerate(zip(left_by, right_by))
            if is_date_or_timestamp(left_data, lb) and is_date_or_timestamp(right_data, rb)
        ]

        taken = {*left_cols, *right_cols}
        lid_name = pick_helper_column_name(taken)
        lid = quote_ident(lid_name)
        rn_name = pick_helper_column_name({*taken, lid_name})
        rn = quote_ident(rn_name)
        lkey_name = pick_helper_column_name({*taken, lid_name, rn_name})
        rkey_name = pick_helper_column_name({*taken, lid_name, rn_name, lkey_name})
        rid_name = pick_helper_column_name({*taken, lid_name, rn_name, lkey_name, rkey_name})
        used = {*taken, lid_name, rn_name, lkey_name, rkey_name, rid_name}
        lby_names: dict[int, str] = {}
        rby_names: dict[int, str] = {}
        for i in by_temporal:
            for names in (lby_names, rby_names):
                names[i] = pick_helper_column_name(used)
                used.add(names[i])

        # Exact integer microseconds; julianday/unixepoch are only millisecond-grained.
        lkey = f"L.{quote_ident(lkey_name)}" if temporal else f"L.{lt}"
        rkey = f"R.{quote_ident(rkey_name)}" if temporal else f"R.{rt}"
        left_src = f"SELECT *, ROW_NUMBER() OVER () AS {lid}"
        right_src = right_ref
        if temporal or by_temporal:
            register_instant_function(self.framework_connection)
            right_extra_sql = ""
            if temporal:
                left_src += f", {INSTANT_FN}({lt}) AS {quote_ident(lkey_name)}"
                right_extra_sql += f"{INSTANT_FN}({rt}) AS {quote_ident(rkey_name)}, "
            for i in by_temporal:
                left_src += f", {INSTANT_FN}({quote_ident(left_by[i])}) AS {quote_ident(lby_names[i])}"
                right_extra_sql += f"{INSTANT_FN}({quote_ident(right_by[i])}) AS {quote_ident(rby_names[i])}, "
            # The window column keeps SQLite from flattening the subquery, so each key is computed once per row.
            right_src = (
                f"(SELECT *, {right_extra_sql}"  # nosec
                f"ROW_NUMBER() OVER () AS {quote_ident(rid_name)} FROM {right_ref})"
            )

        on_conds = [
            f"L.{quote_ident(lby_names[i])} = R.{quote_ident(rby_names[i])}"
            if i in lby_names
            else f"L.{quote_ident(left)} = R.{quote_ident(right)}"
            for i, (left, right) in enumerate(zip(left_by, right_by))
        ]
        on_conds.append(f"{rkey} {op} {lkey}")
        if isinstance(asof_config.tolerance, timedelta):
            tol_us = duration_micros(asof_config.tolerance)
            on_conds.append(f"ABS({lkey} - {rkey}) <= {tol_us}")
        elif asof_config.tolerance is not None:
            on_conds.append(f"ABS({lkey} - {rkey}) <= {float(asof_config.tolerance)}")
        on_clause = " AND ".join(on_conds)

        order_keys = [f"({rkey} IS NULL)", f"{rkey} {time_order}"]
        order_keys += [f"R.{quote_ident(c)} ASC" for c in right_extra]
        order_clause = ", ".join(order_keys)

        inner_proj = ["L.*"]
        inner_proj += [f"R.{quote_ident(c)} AS {quote_ident(c)}" for c in right_extra]
        inner_projection = ", ".join(inner_proj)

        outer_cols = [quote_ident(c) for c in left_cols] + [quote_ident(c) for c in right_extra]
        outer_projection = ", ".join(outer_cols)

        sql = (
            f"SELECT {outer_projection} FROM ("  # nosec
            f"SELECT {inner_projection}, "
            f"ROW_NUMBER() OVER (PARTITION BY L.{lid} ORDER BY {order_clause}) AS {rn} "
            f"FROM ({left_src} FROM {left_ref}) AS L "
            f"LEFT JOIN {right_src} AS R ON {on_clause}"
            f") WHERE {rn} = 1"
        )
        types = SqliteRelation._types_for_join_projection(
            left_cols,
            left_data._types_for_current_columns(),
            right_cols,
            right_data._types_for_current_columns(),
            set(left_cols) & set(right_cols),
        )
        fallback = None
        if types is None:
            left_types = dict(zip(left_data.columns, left_data._affinity_types()))
            right_types = dict(zip(right_data.columns, right_data._affinity_types()))
            fallback = [left_types[c] for c in left_cols] + [right_types[c] for c in right_extra]
        return self._execute_sql(sql, types=types, fallback_types=fallback)

    def validate_asof_time_columns(
        self, left_data: Any, right_data: Any, asof_config: AsOfJoinConfig
    ) -> tuple[Any, Any, AsOfJoinConfig]:
        # One-sided coercion is unsafe: julianday day numbers cannot be assumed compatible
        # with an already-numeric column of unknown unit (e.g. epoch seconds).
        if asof_config.coerce_time_columns:
            left_sem = self._classify(left_data, asof_config.left_time_column)
            right_sem = self._classify(right_data, asof_config.right_time_column)
            if left_sem is not None and right_sem is not None:
                left_text = left_sem.kind is ColumnKind.TEXT
                if left_text != (right_sem.kind is ColumnKind.TEXT):
                    column = asof_config.left_time_column if left_text else asof_config.right_time_column
                    raise ValueError(
                        f"Cannot coerce as-of time column '{column}': sqlite coercion yields julianday day "
                        f"numbers, which cannot be assumed compatible with the other side's existing numeric "
                        f"column; cast the column manually before joining."
                    )
        return super().validate_asof_time_columns(left_data, right_data, asof_config)

    def _validate_equi_join_time_columns(
        self, left_data: Any, right_data: Any, left_index: Index, right_index: Index
    ) -> None:
        """Also check the awareness of ISO-8601 text keys, sampled lazily (left first)."""
        super()._validate_equi_join_time_columns(left_data, right_data, left_index, right_index)
        left_cols, right_cols = list(left_index.index), list(right_index.index)
        if len(left_cols) != len(right_cols):
            return
        contract = ComparisonContract(required=frozenset())
        for left_col, right_col in zip(left_cols, right_cols):
            if left_col not in left_data.columns or right_col not in right_data.columns:
                continue
            left_type = left_data.types[left_data.columns.index(left_col)]
            right_type = right_data.types[right_data.columns.index(right_col)]
            left_text = sql_type_semantics.is_string_like_arrow_type(left_type)
            right_text = sql_type_semantics.is_string_like_arrow_type(right_type)
            if not (left_text or right_text) or not (left_text or pa.types.is_temporal(left_type)):
                continue
            if not (right_text or pa.types.is_temporal(right_type)):
                continue
            left_aware = self._key_awareness(left_data, left_col, left_text)
            if left_aware is None:
                continue
            right_aware = self._key_awareness(right_data, right_col, right_text)
            if right_aware is None:
                continue
            contract.require_compatible(
                ColumnSemantics(ColumnKind.INSTANT if left_aware else ColumnKind.WALL_TIME),
                ColumnSemantics(ColumnKind.INSTANT if right_aware else ColumnKind.WALL_TIME),
                left_col,
                right_col,
            )

    def _key_awareness(self, data: Any, column: str, is_text: bool) -> bool | None:
        if is_text:
            return iso8601_text_awareness(sample_string_values(data, column))
        sem = self._classify(data, column)
        return None if sem is None or not sem.is_temporal else sem.is_tz_aware

    def _coerce_asof_time_column(self, data: Any, column: str) -> Any:
        """Coerce an ISO-8601 TEXT time column to julianday NUMERIC (days since epoch origin).

        julianday silently yields NULL for non-ISO values, so an eager check fails hard first.
        """
        qc = quote_ident(column)
        table_ref = quote_ident(data.table_name)
        check_sql = f"SELECT COUNT(*) FROM {table_ref} WHERE {qc} IS NOT NULL AND julianday({qc}) IS NULL"  # nosec
        bad_count: int = data.connection.execute(check_sql).fetchone()[0]
        if bad_count > 0:
            raise ValueError(
                f"As-of time column '{column}' contains {bad_count} non-ISO-8601 value(s) that "
                f"cannot be coerced via julianday."
            )
        projection = ", ".join(
            f"julianday({quote_ident(c)}) AS {quote_ident(c)}" if c == column else quote_ident(c) for c in data.columns
        )
        types = [pa.float64() if c == column else t for c, t in zip(data.columns, data.types)]
        sql = f"SELECT {projection} FROM {table_ref}"  # nosec
        if data.type_hints is not None:
            return self._execute_sql(sql, types=types)
        return self._execute_sql(sql, fallback_types=types)

    def _execute_sql(
        self,
        sql: str,
        types: Sequence[pa.DataType | None] | None = None,
        *,
        fallback_types: Sequence[pa.DataType] | None = None,
    ) -> Any:
        if self.framework_connection is None:
            raise ValueError("Framework connection is not set.")
        conn: sqlite3.Connection = self.framework_connection
        new_table = _next_table_name()
        conn.execute(f"CREATE TEMP VIEW {quote_ident(new_table)} AS {sql}")  # nosec
        return SqliteRelation(conn, new_table, _is_view=True, _types=types, _fallback_types=fallback_types)

    def _set_alias(self, data: Any, alias: str) -> Any:
        return data.set_alias(alias)

    def _join_relation(self, left: Any, right: Any, condition: str, how: str) -> Any:
        return left.join(right, condition, how=how)
