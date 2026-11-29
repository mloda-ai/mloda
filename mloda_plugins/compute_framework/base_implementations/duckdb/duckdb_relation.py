from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

try:
    import duckdb
except ImportError:
    duckdb = None  # type: ignore[assignment]

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]

from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_type_semantics import is_tz_aware_type
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import _with_zone
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import arrow_table as arrow_table_from
from mloda_plugins.compute_framework.base_implementations.sql.sql_base_relation import SqlBaseRelation
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    ensure_distinct_identifiers,
    inline_params,
    quote_ident,
)
from mloda_plugins.compute_framework.base_implementations.sql.sql_window import (
    CurrentRow,
    Following,
    OrderBy,
    Preceding,
    Unbounded,
    WindowFrame,
)

__all__ = [
    "CurrentRow",
    "Unbounded",
    "Preceding",
    "Following",
    "WindowFrame",
    "OrderBy",
    "DuckdbRelation",
]


def _is_tz_leaf(logical_type: Any) -> bool:
    """True if the DuckDB type is a tz timestamp, possibly inside lists."""
    while getattr(logical_type, "id", None) == "list":
        logical_type = logical_type.child
    return is_tz_aware_type(logical_type)


def _has_fixed_list_zone(arrow_type: Any, in_fixed: bool = False) -> bool:
    """True if a tz timestamp sits below a fixed-size list, at any depth within lists."""
    if pa.types.is_fixed_size_list(arrow_type):
        return _has_fixed_list_zone(arrow_type.value_type, True)
    if pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type):
        return _has_fixed_list_zone(arrow_type.value_type, in_fixed)
    return in_fixed and pa.types.is_timestamp(arrow_type) and bool(arrow_type.tz)


def _leaf_zone(arrow_type: Any) -> str | None:
    """Zone of a tz timestamp or of the tz timestamp leaf of nested variable-size lists."""
    while pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type):
        arrow_type = arrow_type.value_type
    return arrow_type.tz if pa.types.is_timestamp(arrow_type) else None


class DuckdbRelation(SqlBaseRelation):
    """Lazy wrapper around DuckDBPyRelation.

    All operations delegate to DuckDB's native lazy Relational API;
    no temp views or tables are created.

    SQL injection prevention:
    - Identifiers go through ``quote_ident`` (SQL-standard double-quote escaping).
    - DuckDB's Relational API does not support PEP 249 parameterized queries,
      so ``filter()`` falls back to ``inline_params`` / ``quote_value`` for
      literal values. See ``sql_utils`` module docstring for details.
    """

    def __init__(
        self,
        connection: duckdb.DuckDBPyConnection,
        relation: duckdb.DuckDBPyRelation,
        time_zones: Mapping[str, str] | None = None,
    ) -> None:
        self._connection = connection
        self._relation = relation
        self._alias: str | None = None
        self._time_zones: dict[str, str] = {}
        if time_zones:
            tz_aware = {c for c, t in zip(relation.columns, relation.dtypes) if _is_tz_leaf(t)}
            self._time_zones = {c: z for c, z in time_zones.items() if c in tz_aware}

    def _derive(
        self, new_rel: duckdb.DuckDBPyRelation, time_zones: Mapping[str, str] | None = None
    ) -> "DuckdbRelation":
        return DuckdbRelation(self._connection, new_rel, self._time_zones if time_zones is None else time_zones)

    @staticmethod
    def _kept_zones(primary: "DuckdbRelation", secondary: "DuckdbRelation") -> dict[str, str]:
        """Zones of both sides; a shared column takes its zone only from ``primary``."""
        extra = {c: z for c, z in secondary._time_zones.items() if c not in primary.columns}
        return {**extra, **primary._time_zones}

    def time_zone(self, column: str) -> str | None:
        """Return the recorded source zone of a tz-aware column, else None."""
        self._require_columns(column)
        return self._time_zones.get(column)

    def with_time_zone(self, column: str, zone: str) -> "DuckdbRelation":
        """Return a relation whose tz-aware ``column`` carries ``zone``."""
        self._require_columns(column)
        if not _is_tz_leaf(self._relation.dtypes[self._relation.columns.index(column)]):
            raise ValueError(f"Column {column!r} is not a time zone aware timestamp.")
        return self._derive(self._relation, {**self._time_zones, column: zone})

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        return self._connection

    @property
    def columns(self) -> list[str]:
        return self._relation.columns

    @property
    def types(self) -> list[Any]:
        """Column types as DuckDB-native dtype objects, aligned with ``columns``.

        Note ``SqliteRelation.types`` instead returns PyArrow ``pa.DataType`` objects.
        """
        return list(self._relation.dtypes)

    def filter(self, condition: str, params: tuple[Any, ...] = ()) -> "DuckdbRelation":
        """Apply a filter condition. Params are inlined via ``quote_value``
        because DuckDB's Relational API lacks PEP 249 parameter binding."""
        if params:
            condition = inline_params(condition, params)
        new_rel = self._relation.filter(condition)
        return self._derive(new_rel)

    def select(self, *columns: str) -> "DuckdbRelation":
        """Project named columns, quoting each identifier."""
        self._require_columns(*columns)
        projection = ", ".join(quote_ident(c) for c in columns)
        new_rel = self._relation.project(projection)
        return self._derive(new_rel)

    def project(self, expression: str) -> "DuckdbRelation":
        """Project columns using a raw SQL projection string.

        Bypasses identifier quoting; never pass user-controlled input. The zone follows the output
        column name, so use ``with_time_zone`` after re-deriving a column.
        """
        new_rel = self._relation.project(expression)
        return self._derive(new_rel)

    def aggregate(self, agg_expr: str, group_by: str = "") -> "DuckdbRelation":
        """GROUP BY aggregation. Thin wrapper around ``DuckDBPyRelation.aggregate``.

        Both arguments are SQL fragments inlined verbatim; never pass
        user-controlled input.
        """
        new_rel = self._relation.aggregate(agg_expr, group_by) if group_by else self._relation.aggregate(agg_expr)
        return self._derive(new_rel)

    def query(self, view_name: str, sql: str) -> "DuckdbRelation":
        """Execute a full SELECT statement against this relation under ``view_name``.

        Thin wrapper around ``DuckDBPyRelation.query``. SQL is inlined verbatim;
        never pass user-controlled input. Raises ValueError if DuckDB returns no relation.
        """
        new_rel = self._relation.query(view_name, sql)
        if new_rel is None:
            raise ValueError("DuckdbRelation.query expects a SELECT statement; DuckDB returned no relation.")
        return self._derive(new_rel)

    def set_alias(self, alias: str) -> "DuckdbRelation":
        new_rel = self._derive(self._relation.set_alias(alias))
        new_rel._alias = alias
        return new_rel

    def get_alias(self) -> str | None:
        return self._alias

    _VALID_JOIN_TYPES = {"inner", "left", "right", "outer"}
    _JoinType = Literal["inner", "left", "right", "outer"]

    def join(self, other: "DuckdbRelation", condition: str, how: str = "inner") -> "DuckdbRelation":
        self_alias = self._alias or "left_rel"
        other_alias = other._alias or "right_rel"

        if how not in self._VALID_JOIN_TYPES:
            raise ValueError(f"Unsupported join type: {how}")

        if "=" not in condition:
            col = condition.strip('"')
            condition = f"{quote_ident(self_alias)}.{quote_ident(col)} = {quote_ident(other_alias)}.{quote_ident(col)}"
        else:
            condition = re.sub(r"(?<!\w)" + re.escape(self_alias) + r"(?=\.)", quote_ident(self_alias), condition)
            condition = re.sub(r"(?<!\w)" + re.escape(other_alias) + r"(?=\.)", quote_ident(other_alias), condition)

        self_cols = self.columns
        other_cols = other.columns
        shared = set(self_cols) & set(other_cols)
        ensure_distinct_identifiers([*self_cols, *(c for c in other_cols if c not in shared)], "join")

        joined = self._relation.join(other._relation, condition, how=cast(DuckdbRelation._JoinType, how))

        projection = self._build_join_projection(self_alias, self_cols, other_alias, other_cols, shared, how)
        result = joined.project(projection)

        primary, secondary = (other, self) if how == "right" else (self, other)
        return self._derive(result, self._kept_zones(primary, secondary))

    @staticmethod
    def _build_join_projection(
        left_alias: str,
        left_cols: list[str],
        right_alias: str,
        right_cols: list[str],
        shared: set[str],
        how: str = "inner",
    ) -> str:
        ql = quote_ident(left_alias)
        qr = quote_ident(right_alias)
        select_parts: list[str] = []
        for c in left_cols:
            qc = quote_ident(c)
            if c in shared and how == "right":
                select_parts.append(f"{qr}.{qc} AS {qc}")
            elif c in shared and how == "outer":
                select_parts.append(f"COALESCE({ql}.{qc}, {qr}.{qc}) AS {qc}")
            else:
                select_parts.append(f"{ql}.{qc} AS {qc}")
        for c in right_cols:
            if c not in shared:
                qc = quote_ident(c)
                select_parts.append(f"{qr}.{qc} AS {qc}")
        return ", ".join(select_parts)

    def limit(self, n: int) -> "DuckdbRelation":
        new_rel = self._relation.limit(n)
        return self._derive(new_rel)

    def order(self, *columns: str) -> "DuckdbRelation":
        """Return a new relation sorted by a raw SQL order fragment (the arguments are joined verbatim)."""
        return self._derive(self._relation.order(", ".join(columns)))

    def drop(self) -> None:
        """No-op: native relations have no persistent state to clean up."""
        pass

    def to_arrow_table(self) -> pa.Table:
        table = self._relation.arrow().read_all()
        for idx, field in enumerate(table.schema):
            zone = self._time_zones.get(field.name)
            if zone is not None:
                table = table.set_column(idx, field.name, table.column(idx).cast(_with_zone(field.type, {(): zone})))
        return table

    def df(self) -> Any:
        """Tz-aware columns come back aware: the recorded zone, else the session zone (DuckDB returns ns ones naive)."""
        frame = self._relation.df()
        session_zone: str | None = None
        for i, (name, dtype) in enumerate(zip(self._relation.columns, self._relation.dtypes)):
            if not is_tz_aware_type(dtype):
                continue
            col = frame.iloc[:, i]
            zone = self._time_zones.get(name)
            if zone is None:
                if col.dt.tz is not None:
                    continue
                if session_zone is None:
                    session_zone = self._connection.execute("SELECT current_setting('TimeZone')").fetchall()[0][0]
                zone = session_zone
            if col.dt.tz is None:
                col = col.dt.tz_localize("UTC")
            frame.isetitem(i, col.dt.tz_convert(zone))
        return frame

    def __len__(self) -> int:
        return len(self._relation)

    def _project_raw(self, projection: str) -> "DuckdbRelation":
        return self.project(projection)

    def _select_ordered(self, columns: Sequence[str], order_column: str) -> "DuckdbRelation":
        ordered = self._relation.order(quote_ident(order_column))
        return self._derive(ordered.project(", ".join(quote_ident(c) for c in columns)))

    def append_column(self, name: str, values: list[Any]) -> "DuckdbRelation":
        """Return a new relation with an additional column appended positionally.

        Raises ``ValueError`` if ``name`` collides with an existing column (comparison is ASCII case-insensitive).
        """
        return self.append_columns({name: values})

    def append_columns(self, columns: dict[str, list[Any]]) -> "DuckdbRelation":
        """Like ``append_column`` for several columns, in one positional join."""
        for name in columns:
            self._ensure_column_absent(name)
        new_col_rel = DuckdbRelation.from_dict(self._connection, columns)
        rn = self._pick_helper_column(*columns)
        qrn = quote_ident(rn)
        left = self._relation.project(f"*, ROW_NUMBER() OVER () AS {qrn}")
        right = new_col_rel._relation.project(f"*, ROW_NUMBER() OVER () AS {qrn}")
        left = left.set_alias("__l__")
        right = right.set_alias("__r__")
        joined = left.join(right, f'"__l__".{qrn} = "__r__".{qrn}')
        keep = ", ".join(f'"__l__".{quote_ident(c)}' for c in self.columns)
        keep += "".join(f', "__r__".{quote_ident(n)}' for n in columns)
        # DuckDB 2.0 drops the join aliases once order() is applied, so project the row number first.
        kept = self._derive(joined.project(f'{keep}, "__l__".{qrn} AS {qrn}'), self._kept_zones(self, new_col_rel))
        return kept._select_ordered([*self.columns, *columns], rn)

    @classmethod
    def from_arrow(cls, connection: duckdb.DuckDBPyConnection, arrow_table: pa.Table) -> "DuckdbRelation":
        ensure_distinct_identifiers(arrow_table.column_names, "from_arrow")
        for f in arrow_table.schema:
            if _has_fixed_list_zone(f.type):
                raise ValueError(
                    f"Column {f.name!r} is a fixed-size list of aware datetimes; DuckDB cannot keep its zone."
                )
        relation = connection.from_arrow(arrow_table)
        zones = {f.name: z for f in arrow_table.schema if (z := _leaf_zone(f.type))}
        return cls(connection, relation, zones)

    @classmethod
    def from_dict(cls, connection: duckdb.DuckDBPyConnection, data: dict[str, list[Any]]) -> "DuckdbRelation":
        if pa is None:
            raise ImportError(
                "pyarrow is required to build a DuckDB relation from a dict. "
                "Install it with: pip install 'mloda[duckdb]'"
            )
        if not data:
            raise ValueError("Cannot create relation from empty dictionary")
        arrow_table = arrow_table_from(data)
        return cls.from_arrow(connection, arrow_table)
