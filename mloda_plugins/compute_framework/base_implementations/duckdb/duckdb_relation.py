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

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_type_semantics import is_tz_aware_type
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import (
    _with_zone,
    assert_arrow_microsecond_precision,
    reject_wide_decimal,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import arrow_table as arrow_table_from
from mloda_plugins.compute_framework.base_implementations.sql.sql_base_relation import SqlBaseRelation
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    ensure_append_lengths,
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


_Zones = Mapping[tuple[str, ...], str]

_DUCKDB_1X = duckdb is not None and duckdb.__version__.startswith("1.")


def _tz_paths(duckdb_type: Any, path: tuple[str, ...] = ()) -> set[tuple[str, ...]]:
    """Field paths of the tz timestamps in a DuckDB type."""
    kind = duckdb_type.id
    if kind == "list":
        return _tz_paths(duckdb_type.child, path)
    if kind in ("struct", "map"):
        return {p for name, child in duckdb_type.children for p in _tz_paths(child, (*path, name))}
    return {path} if is_tz_aware_type(duckdb_type) else set()


def _holds_aware(arrow_type: Any) -> bool:
    """Whether an aware timestamp sits anywhere under ``arrow_type``."""
    if pa.types.is_timestamp(arrow_type):
        return arrow_type.tz is not None
    if pa.types.is_dictionary(arrow_type):
        return _holds_aware(arrow_type.value_type)
    if isinstance(arrow_type, pa.BaseExtensionType):
        return _holds_aware(arrow_type.storage_type)
    return any(_holds_aware(arrow_type.field(i).type) for i in range(arrow_type.num_fields))


def _zones_of(arrow_type: Any, column: str, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], str]:
    """Zone per field path of the aware timestamps; raises where DuckDB cannot keep the zone."""
    if pa.types.is_timestamp(arrow_type):
        return {path: arrow_type.tz} if arrow_type.tz else {}
    if pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type):
        return _zones_of(arrow_type.value_type, column, path)
    if pa.types.is_map(arrow_type):
        return {
            **_zones_of(arrow_type.key_type, column, (*path, "key")),
            **_zones_of(arrow_type.item_type, column, (*path, "value")),
        }
    if pa.types.is_struct(arrow_type):
        zones: dict[tuple[str, ...], str] = {}
        names = [f.name for f in arrow_type]
        for field in arrow_type:
            found = _zones_of(field.type, column, (*path, field.name))
            if found and (not field.name or names.count(field.name) > 1):
                raise TimeValueError(
                    f"Column {column!r} holds aware datetimes in a struct field with an empty or repeated name "
                    f"({field.name!r}), so DuckDB cannot keep the zone; give the struct fields unique, non-empty names."
                )
            zones.update(found)
        return zones
    if _holds_aware(arrow_type):
        raise TimeValueError(
            f"Column {column!r} holds aware datetimes under {arrow_type}, where DuckDB cannot keep the zone; "
            "cast that type to a list, large list, struct, map or plain timestamp type."
        )
    return {}


def _object_array(items: list[Any]) -> Any:
    """1-D object array of ``items``; ``np.array`` would stack equal-length cells into a 2-D array."""
    import numpy as np

    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = item
    return out


def _datetime_leaves(cell: Any, leaves: list[Any]) -> None:
    import numpy as np

    if not isinstance(cell, np.ndarray):
        return
    if cell.dtype.kind == "M":
        leaves.append(cell.filled(np.datetime64("NaT")) if isinstance(cell, np.ma.MaskedArray) else cell)
        return
    for c, m in zip(np.ma.getdata(cell), np.ma.getmaskarray(cell)):
        if not m:
            _datetime_leaves(c, leaves)


def _rebuild_cell(cell: Any, converted: Any, offset: list[int]) -> Any:
    import numpy as np

    if not isinstance(cell, np.ndarray):
        return cell
    if cell.dtype.kind == "M":
        start = offset[0]
        offset[0] += len(cell)
        return converted[start : offset[0]]
    masks = np.ma.getmaskarray(cell)
    return _object_array(
        [None if m else _rebuild_cell(c, converted, offset) for c, m in zip(np.ma.getdata(cell), masks)]
    )


def _zoned_cells(cells: Any, zone: str) -> Any:
    """Turn the datetime64 arrays of list cells into Timestamps in ``zone``, converting the column at once."""
    import numpy as np
    import pandas as pd

    leaves: list[Any] = []
    for cell in cells:
        _datetime_leaves(cell, leaves)
    converted = np.empty(0, dtype=object)
    if leaves:
        converted = pd.DatetimeIndex(np.concatenate(leaves)).tz_localize("UTC").tz_convert(zone).to_numpy(dtype=object)
    offset = [0]
    return _object_array([_rebuild_cell(cell, converted, offset) for cell in cells])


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
        time_zones: Mapping[str, str | _Zones] | None = None,
    ) -> None:
        """``time_zones`` maps a column to one zone (a ``str``) or to a zone per field path."""
        self._connection = connection
        self._relation = relation
        self._alias: str | None = None
        self._time_zones: dict[str, dict[tuple[str, ...], str]] = {}
        if time_zones:
            present: dict[str, set[tuple[str, ...]]] = {}
            for c, t in zip(relation.columns, relation.dtypes):
                present.setdefault(c, set()).update(_tz_paths(t))
            for column, value in time_zones.items():
                zones = {(): value} if isinstance(value, str) else value
                kept = {p: z for p, z in zones.items() if p in present.get(column, set())}
                if kept:
                    self._time_zones[column] = kept

    def _derive(
        self, new_rel: duckdb.DuckDBPyRelation, time_zones: Mapping[str, str | _Zones] | None = None
    ) -> "DuckdbRelation":
        return DuckdbRelation(self._connection, new_rel, self._time_zones if time_zones is None else time_zones)

    @staticmethod
    def _kept_zones(primary: "DuckdbRelation", secondary: "DuckdbRelation") -> dict[str, dict[tuple[str, ...], str]]:
        """Zones of both sides; a shared column takes its zone only from ``primary``."""
        extra = {c: z for c, z in secondary._time_zones.items() if c not in primary.columns}
        return {**extra, **primary._time_zones}

    def time_zone(self, column: str) -> str | None:
        """Return the recorded zone of a tz-aware flat or list column, else None (struct and map columns)."""
        self._require_columns(column)
        return self._time_zones.get(column, {}).get(())

    def with_time_zone(self, column: str, zone: str) -> "DuckdbRelation":
        """Return a relation whose tz-aware flat or list ``column`` carries ``zone``."""
        self._require_columns(column)
        if () not in _tz_paths(self._relation.dtypes[self._relation.columns.index(column)]):
            raise TimeValueError(
                f"Column {column!r} is not a time zone aware timestamp; pass a zone aware flat or list column."
            )
        return self._derive(self._relation, {**self._time_zones, column: {(): zone}})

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
        column name and struct field path, so use ``with_time_zone`` after re-deriving a column.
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
            zones = self._time_zones.get(field.name)
            if zones:
                # ``view`` relabels the zone in place; Arrow's cast aborts on maps whose key zone changes.
                zoned = _with_zone(field.type, zones, aware_only=True)
                relabeled = pa.chunked_array([chunk.view(zoned) for chunk in table.column(idx).chunks], type=zoned)
                table = table.set_column(idx, field.name, relabeled)
        return table

    def _session_zone(self) -> str:
        return str(self._connection.execute("SELECT current_setting('TimeZone')").fetchall()[0][0])

    def df(self) -> Any:
        """Tz-aware flat and list columns come back aware: the recorded zone, else the session zone."""
        import pandas as pd

        frame = self._relation.df()
        session_zone: str | None = None
        for i, (name, dtype) in enumerate(zip(self._relation.columns, self._relation.dtypes)):
            is_list = dtype.id == "list" and () in _tz_paths(dtype)
            if not is_list and not is_tz_aware_type(dtype):
                continue
            col = frame.iloc[:, i]
            zone = self._time_zones.get(name, {}).get(())
            if is_list:
                if zone is None:
                    session_zone = session_zone or self._session_zone()
                    zone = session_zone
                cells = _zoned_cells(col, zone)
                frame.isetitem(i, pd.Series(cells, index=frame.index, dtype=object))
                continue
            if zone is None:
                if col.dt.tz is not None:
                    continue
                if session_zone is None:
                    session_zone = self._session_zone()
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
        ensure_append_lengths(columns, len(self))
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
        zones = {f.name: z for f in arrow_table.schema if (z := _zones_of(f.type, f.name))}
        for f in arrow_table.schema:
            reject_wide_decimal(f.type, f.name, "DuckDB")
        if _DUCKDB_1X:
            assert_arrow_microsecond_precision(arrow_table, "DuckDB 1.x", aware_only=True)
        return cls(connection, connection.from_arrow(arrow_table), zones)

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
