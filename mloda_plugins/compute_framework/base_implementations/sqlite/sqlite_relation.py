# Annotations stay strings so the pa.DataType signatures below do not dereference pa at import time.
from __future__ import annotations

import datetime
import re
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from decimal import Decimal
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.contract.time_value import (
    TimeUnit,
    check_time_column,
    normalize_time_value,
    parse_iso,
    time_kind,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import (
    _gaps_to_none,
    _is_seq,
    _peel_wrapped,
    _plain_column,
    assert_arrow_microsecond_precision,
    arrow_to_pandas,
    aware_zone,
    is_gap,
    reject_time_cell_mix,
    sub_microsecond_error,
)
from mloda_plugins.compute_framework.base_implementations.sql.sql_base_relation import SqlBaseRelation
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    ensure_append_lengths,
    ensure_distinct_identifiers,
    fold_identifier,
    quote_ident,
)
from mloda_plugins.compute_framework.base_implementations.sql.sql_window import (
    OrderBy,
    WindowFrame,
    has_offset_bound,
)
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_affinity import sqlite_affinity_class
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_instant import (
    INSTANT_FN,
    _read_stored_text,
    register_instant_function,
)

try:
    import pyarrow as pa
    import pyarrow.compute as pc
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]
    pc = None  # type: ignore[assignment, unused-ignore]


# Python 3.12 deprecated the built-in sqlite3 datetime adapters; explicit ISO-format
# registration silences the per-row DeprecationWarning emitted by executemany().
# Side effect: sqlite3.register_adapter is module-global, so every sqlite3.Connection
# in the process (including ones not created via SqliteRelation) picks these up.
# Adapter-only, no converter: mloda reads sqlite data back through Arrow as text and
# never sets detect_types, so the read path is unaffected. The T-separator output
# matches the existing literal-SQL pipeline in sql_utils.quote_value (value.isoformat()).
sqlite3.register_adapter(datetime.date, datetime.date.isoformat)
sqlite3.register_adapter(datetime.datetime, datetime.datetime.isoformat)


_PROBE_ROWS = 8


def _next_table_name() -> str:
    return f"_tmp_{uuid.uuid4().hex}"


def _arrow_type_to_sqlite(arrow_type: pa.DataType) -> str:
    if pa.types.is_integer(arrow_type):
        return "INTEGER"
    if pa.types.is_floating(arrow_type):
        return "REAL"
    if pa.types.is_boolean(arrow_type):
        return "INTEGER"
    return "TEXT"


def _infer_sqlite_type_from_values(values: list[Any]) -> str:
    non_null_values = [value for value in values if not is_gap(value)]
    if not non_null_values:
        return "TEXT"
    if all(isinstance(value, (bytes, bytearray)) for value in non_null_values):
        return "BLOB"

    result = "INTEGER"  # default when all non-None are bool/int
    for v in non_null_values:
        if not isinstance(v, (bool, int, float)):
            return "TEXT"  # TEXT dominates; safe to return early
        if isinstance(v, float) and result == "INTEGER":
            result = "REAL"  # REAL upgrades INTEGER but not TEXT
    return result


def _is_datetime64(value: Any) -> bool:
    return type(value).__name__ == "datetime64"


def _is_timedelta64(value: Any) -> bool:
    return type(value).__name__ == "timedelta64"


def _is_duration(value: Any) -> bool:
    return _is_timedelta64(value) or isinstance(value, datetime.timedelta)


def _bind_value(v: Any) -> Any:
    """None for a gap; datetime subclasses (pd.Timestamp) bind as the isoformat text the sqlite adapter writes."""
    if is_gap(v):
        return None
    return datetime.datetime.isoformat(v) if isinstance(v, datetime.datetime) else v


def _duration_error(column: str) -> TimeValueError:
    return TimeValueError(
        f"Column {column!r} holds durations; SQLite has no duration type, convert them to a number first."
    )


def _time_of_day_error(column: str) -> TimeValueError:
    return TimeValueError(
        f"Column {column!r} holds times of day; SQLite has no time-of-day type, convert them to a number first."
    )


_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


class UnstorableColumnError(ValueError):
    """A column or parameter holds values SQLite cannot store."""


def _unstorable_error(column: str, detail: str) -> UnstorableColumnError:
    return UnstorableColumnError(
        f"Column {column!r} holds nested values ({detail}); "
        "SQLite cannot store nested values, flatten or serialize them first."
    )


def _decimal_error(column: str, detail: str) -> UnstorableColumnError:
    return UnstorableColumnError(
        f"Column {column!r} holds decimals ({detail}); "
        "SQLite has no decimal type, use a float or string column instead."
    )


def _integer_range_error(subject: str) -> UnstorableColumnError:
    return UnstorableColumnError(
        f"{subject} holds an integer outside the signed 64-bit SQLite INTEGER range; cast it to a string first."
    )


def _assert_arrow_storable(peeled: dict[str, pa.ChunkedArray]) -> None:
    """Reject nested, decimal and out-of-range uint64 columns holding any non-null value."""
    for column, col in peeled.items():
        if col.null_count == len(col):
            continue
        arrow_type = col.type
        if pa.types.is_nested(arrow_type):
            raise _unstorable_error(column, str(arrow_type))
        if pa.types.is_decimal(arrow_type):
            raise _decimal_error(column, str(arrow_type))
        if pa.types.is_uint64(arrow_type) and pc.max(col).as_py() > _INT64_MAX:
            raise _integer_range_error(f"Column {column!r}")


def _assert_dict_ints_in_range(data: dict[str, list[Any]]) -> None:
    """Reject int cells outside the signed 64-bit SQLite INTEGER range."""
    for column, values in data.items():
        ints = [v for v in values if isinstance(v, int)]
        if ints and (min(ints) < _INT64_MIN or max(ints) > _INT64_MAX):
            raise _integer_range_error(f"Column {column!r}")


def _assert_dict_storable(data: dict[str, list[Any]]) -> None:
    """Reject sequence, mapping, set and Decimal cells."""
    for column, values in data.items():
        if _plain_column(values):
            continue
        for v in values:
            if is_gap(v):
                continue
            if isinstance(v, Decimal):
                raise _decimal_error(column, "Decimal")
            if _is_seq(v) or isinstance(v, (Mapping, AbstractSet)):
                raise _unstorable_error(column, type(v).__name__)


def _assert_arrow_storable_temporal(peeled: dict[str, pa.ChunkedArray]) -> None:
    """Reject duration and time-of-day columns holding any non-null value."""
    for column, col in peeled.items():
        if col.null_count == len(col):
            continue
        arrow_type = col.type
        if pa.types.is_duration(arrow_type):
            raise _duration_error(column)
        if pa.types.is_time(arrow_type):
            raise _time_of_day_error(column)


def _time_column_names(data: dict[str, list[Any]]) -> set[str]:
    """Reject mixed or sub-microsecond time columns; return the time column names."""
    time_columns: set[str] = set()
    for column, values in data.items():
        if _plain_column(values):
            continue
        cells = list(values)
        unit = check_time_column(cells, column)
        reject_time_cell_mix(cells, column)
        if unit is TimeUnit.NANOSECOND:
            raise sub_microsecond_error(column, "SQLite")
        if unit is not None:
            time_columns.add(column)
    return time_columns


def _gaps_as_none(column: str, values: list[Any], time_columns: set[str]) -> list[Any]:
    """Time columns turn every gap into None; other columns bind gaps at insert time."""
    if column in time_columns:
        return _gaps_to_none(values)
    return values


def _assert_dict_storable_temporal(data: dict[str, list[Any]]) -> None:
    """Reject duration and time-of-day cells; SQLite has neither type."""
    for column, values in data.items():
        if _plain_column(values):
            continue
        if any(not is_gap(v) and _is_duration(v) for v in values):
            raise _duration_error(column)
        if any(isinstance(v, datetime.time) for v in values):
            raise _time_of_day_error(column)


def _assert_params_no_durations(params: tuple[Any, ...]) -> None:
    """Reject duration filter parameters; a NaT duration raises too, since binding it would silently match nothing."""
    for index, value in enumerate(params):
        if _is_duration(value):
            raise TimeValueError(
                f"Filter parameter {index} ({value!r}) is a duration; SQLite has no duration type, "
                "convert it to a number first."
            )


def _is_numpy_scalar(value: Any) -> bool:
    """True for NumPy scalars (np.generic subclasses), not arrays."""
    return any(c.__name__ == "generic" and c.__module__ == "numpy" for c in type(value).__mro__)


def _numpy_scalar_as_python(value: Any, subject: str) -> Any:
    """Convert a NumPy scalar to its Python value; reject sub-microsecond or out-of-range datetime64."""
    if not _is_numpy_scalar(value) or is_gap(value):
        return value
    if _is_datetime64(value):
        return normalize_time_value(value, subject)
    if _is_timedelta64(value):
        return value
    return value.item()


def _numpy_cells_as_python(column: str, values: list[Any]) -> list[Any]:
    subject = f"Column {column!r}"
    return [_numpy_scalar_as_python(v, subject) for v in values]


def _param_as_bindable(value: Any, index: int) -> Any:
    """Validate and convert a filter parameter into a value sqlite3 can bind."""
    subject = f"Filter parameter {index}"
    if not is_gap(value) and time_kind(value) is not None:
        normalize_time_value(value, subject)
    bound = _bind_value(_numpy_scalar_as_python(value, subject))
    if isinstance(bound, int) and not _INT64_MIN <= bound <= _INT64_MAX:
        raise _integer_range_error(subject)
    return bound


def _assert_nulls_supported(order_by: Sequence[str | OrderBy]) -> None:
    if sqlite3.sqlite_version_info >= (3, 30, 0):
        return
    if any(isinstance(item, OrderBy) and item.nulls is not None for item in order_by):
        raise ValueError(f"NULLS FIRST/LAST in ORDER BY requires SQLite >= 3.30.0; runtime is {sqlite3.sqlite_version}")


def _assert_window_supported() -> None:
    if sqlite3.sqlite_version_info < (3, 28, 0):
        raise ValueError(f"SQL window functions require SQLite >= 3.28.0; runtime is {sqlite3.sqlite_version}")


def _sqlite_affinity_to_arrow_type(affinity: str) -> pa.DataType:
    label = sqlite_affinity_class(affinity)
    if label == "INTEGER":
        return pa.int64()
    if label == "TEXT" or label == "NUMERIC":
        return pa.string()
    if label == "BLOB":
        return pa.large_binary()
    if label == "REAL":
        return pa.float64()
    return pa.string()


def _infer_arrow_type_from_values(values: list[Any], column: str | None = None) -> pa.DataType:
    non_null_values = [value for value in values if not is_gap(value)]
    if not non_null_values:
        if any(isinstance(v, datetime.datetime) or _is_datetime64(v) for v in values):
            return pa.timestamp("us")
        return pa.string()
    if all(isinstance(value, bool) for value in non_null_values):
        return pa.bool_()
    if all(isinstance(value, datetime.datetime) for value in non_null_values):
        zone = aware_zone(non_null_values, column)
        return pa.timestamp("us") if zone is None else pa.timestamp("us", tz=zone)
    if all(isinstance(value, datetime.date) and not isinstance(value, datetime.datetime) for value in non_null_values):
        return pa.date32()
    if all(isinstance(value, (bytes, bytearray)) for value in non_null_values):
        return pa.large_binary()
    if all(isinstance(value, (bool, int, float)) for value in non_null_values):
        if any(isinstance(value, float) for value in non_null_values):
            return pa.float64()
        return pa.int64()
    return pa.string()


def _raw_sql_projection_starts_with_star(projection: str) -> bool:
    return re.match(r"^\*\s*(?:,|$)", projection.lstrip()) is not None


def _text_as_datetime(text: str) -> datetime.datetime:
    parsed = _read_stored_text(text)
    if isinstance(parsed, datetime.datetime):
        return parsed
    return datetime.datetime.combine(parsed, datetime.time())


def _text_as_date(text: str) -> datetime.date:
    parsed = parse_iso(text)
    if isinstance(parsed, datetime.datetime):
        raise TimeValueError(f"{text!r} is a datetime, not a date.")
    return parsed


def _values_for_arrow_type(values: list[Any], arrow_type: pa.DataType) -> list[Any]:
    if pa.types.is_boolean(arrow_type):
        return [None if value is None else bool(value) for value in values]
    if pa.types.is_timestamp(arrow_type):
        parsed = [_text_as_datetime(value) if isinstance(value, str) else value for value in values]
        if arrow_type.tz is None:
            return parsed
        return [
            value.astimezone(datetime.UTC) if isinstance(value, datetime.datetime) and value.tzinfo else value
            for value in parsed
        ]
    if pa.types.is_date(arrow_type):
        return [_text_as_date(value) if isinstance(value, str) else value for value in values]
    return values


def _placeholder_values(arrow_type: pa.DataType | None) -> tuple[Any, Any]:
    if arrow_type is None:
        return (None, None)
    if pa.types.is_boolean(arrow_type):
        return (1, 0)
    if pa.types.is_integer(arrow_type):
        return (1, 2)
    if pa.types.is_floating(arrow_type):
        return (1.5, 2.5)
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return ("", "a")
    if pa.types.is_binary(arrow_type) or pa.types.is_large_binary(arrow_type):
        return (b"", b"a")
    if pa.types.is_timestamp(arrow_type):
        return ("1970-01-01T00:00:00", "1970-01-02T00:00:00")
    if pa.types.is_date(arrow_type):
        return ("1970-01-01", "1970-01-02")
    return (None, None)


def _build_arrow_column(column: str, values: list[Any], arrow_type: pa.DataType) -> pa.Array:
    try:
        if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
            values = [str(value) if isinstance(value, (int, float)) else value for value in values]
        else:
            values = _values_for_arrow_type(values, arrow_type)
        return pa.array(values, type=arrow_type)
    except (ValueError, pa.ArrowTypeError) as error:
        raise ValueError(f"Column {column!r} cannot be built as {arrow_type}: {error}") from error


def _compatible_arrow_type(left_type: pa.DataType | None, right_type: pa.DataType | None) -> pa.DataType | None:
    if left_type is None or right_type is None:
        return None
    if left_type == right_type:
        return left_type
    if pa.types.is_null(left_type):
        return right_type
    if pa.types.is_integer(left_type) and pa.types.is_integer(right_type):
        if pa.types.is_signed_integer(left_type) or pa.types.is_signed_integer(right_type):
            width = max(left_type.bit_width, right_type.bit_width)
            if width <= 8:
                return pa.int8()
            if width <= 16:
                return pa.int16()
            if width <= 32:
                return pa.int32()
            return pa.int64()

        width = max(left_type.bit_width, right_type.bit_width)
        if width <= 8:
            return pa.uint8()
        if width <= 16:
            return pa.uint16()
        if width <= 32:
            return pa.uint32()
        return pa.uint64()
    if pa.types.is_floating(left_type) and pa.types.is_floating(right_type):
        return pa.float64() if max(left_type.bit_width, right_type.bit_width) > 32 else pa.float32()
    if (
        pa.types.is_integer(left_type)
        and pa.types.is_floating(right_type)
        or pa.types.is_floating(left_type)
        and pa.types.is_integer(right_type)
    ):
        return pa.float64()
    return left_type


class SqliteRelation(SqlBaseRelation):
    """Lazy relation wrapper around a sqlite3 connection and table name.

    Each mutating operation (filter, select) creates a new temp view/table
    so that downstream code can compose operations without side effects.
    Temporary objects are cleaned up when the connection closes.

    SQL injection prevention:
    - Identifiers go through ``quote_ident`` (SQL-standard double-quote escaping).
    - Literal values use PEP 249 parameterized queries via ``execute(sql, params)``.
    - ``_raw_sql`` on ``select()`` bypasses quoting; callers must not pass
      user-controlled input.
    """

    _PSEUDO_COLUMNS = frozenset({"rowid", "oid", "_rowid_"})

    def __init__(
        self,
        connection: sqlite3.Connection,
        table_name: str,
        _is_view: bool = False,
        _types: Sequence[pa.DataType | None] | None = None,
        _probe: tuple[str, SqliteRelation] | None = None,
        _fallback_types: Sequence[pa.DataType] | None = None,
    ) -> None:
        self._fallback_types = list(_fallback_types) if _fallback_types is not None else None
        self._probe = _probe
        self._typed_boundary = False
        self._connection = connection
        self._table_name = table_name
        self._alias: str | None = None
        self._is_view = _is_view
        self._cached_columns: list[str] | None = None
        self._cached_types: list[pa.DataType | None] | None = list(_types) if _types is not None else None

    @property
    def connection(self) -> sqlite3.Connection:
        return self._connection

    @property
    def table_name(self) -> str:
        return self._table_name

    @property
    def columns(self) -> list[str]:
        if self._cached_columns is None:
            cursor = self._connection.execute(f"SELECT * FROM {quote_ident(self._table_name)} LIMIT 0")  # nosec
            self._cached_columns = [desc[0] for desc in cursor.description]
        return self._cached_columns

    @property
    def types(self) -> list[pa.DataType]:
        """Column types as PyArrow ``pa.DataType`` objects, aligned with ``columns``.

        Uses propagated type hints, else the zero-row types carried from the source
        relation, else column affinity from ``PRAGMA table_info``.
        """
        columns = self.columns
        type_hints = self._types_for_current_columns()
        if type_hints is not None:
            return type_hints
        if self._fallback_types is not None and len(self._fallback_types) == len(columns):
            return list(self._fallback_types)
        type_map = self._sqlite_affinity_types_by_column()
        return [type_map.get(column, pa.string()) for column in columns]

    @property
    def type_hints(self) -> list[pa.DataType | None] | None:
        """Propagated per-column type hints aligned with columns, None per unresolved column; never scans rows."""
        return self._type_hints_for_current_columns()

    def _sqlite_affinity_types_by_column(self) -> dict[str, pa.DataType]:
        cursor = self._connection.execute(f"PRAGMA table_info({quote_ident(self._table_name)})")
        return {row[1]: _sqlite_affinity_to_arrow_type(str(row[2])) for row in cursor.fetchall()}

    def _unhinted_types(self) -> list[pa.DataType] | None:
        """Types to carry to derived relations when this one has no hints, else None."""
        return self.types if self._type_hints_for_current_columns() is None else None

    def _affinity_types(self) -> list[pa.DataType]:
        """Types as SQLite stores them: carried types when unhinted, else hint types mapped to affinity."""
        if self._type_hints_for_current_columns() is None:
            return self.types
        return [_sqlite_affinity_to_arrow_type(_arrow_type_to_sqlite(t)) for t in self.types]

    def _type_hints_for_current_columns(self) -> list[pa.DataType | None] | None:
        if self._cached_types is None or len(self._cached_types) != len(self.columns):
            return None
        return list(self._cached_types)

    def _types_for_current_columns(self) -> list[pa.DataType] | None:
        type_hints = self._type_hints_for_current_columns()
        if type_hints is None:
            return None
        if any(arrow_type is None for arrow_type in type_hints):
            return self._types_with_inferred_unknown_hints(type_hints)
        return [arrow_type for arrow_type in type_hints if arrow_type is not None]

    def _types_with_inferred_unknown_hints(self, type_hints: list[pa.DataType | None]) -> list[pa.DataType]:
        unknown_indexes = [idx for idx, arrow_type in enumerate(type_hints) if arrow_type is None]
        names = self.columns
        values_by_index: dict[int, list[Any]] = {idx: [] for idx in unknown_indexes}
        cursor = self._connection.execute(f"SELECT * FROM {quote_ident(self._table_name)}")  # nosec
        for row in cursor.fetchall():
            for idx in unknown_indexes:
                values_by_index[idx].append(row[idx])

        placeholder_rows: list[tuple[Any, ...]] | None = None
        resolved_hints = list(type_hints)
        for idx in unknown_indexes:
            if any(value is not None for value in values_by_index[idx]):
                resolved_hints[idx] = _infer_arrow_type_from_values(values_by_index[idx], names[idx])
                continue
            boundary_type = self._boundary_type(names[idx])
            if boundary_type is not None:
                resolved_hints[idx] = boundary_type
                continue
            if placeholder_rows is None:
                placeholder_rows = self._placeholder_rows()
            resolved_hints[idx] = _infer_arrow_type_from_values([row[idx] for row in placeholder_rows], names[idx])
        self._cached_types = resolved_hints
        return [arrow_type for arrow_type in resolved_hints if arrow_type is not None]

    def _boundary_type(self, column: str) -> pa.DataType | None:
        """Type of a column carried unchanged from the furthest upstream named select, else None."""
        relation = self
        origin: SqliteRelation | None = None
        while relation._probe is not None:
            projection, source = relation._probe
            named = ", ".join(quote_ident(c) for c in relation.columns)
            carried = projection == named or _raw_sql_projection_starts_with_star(projection)
            if not carried or column not in source.columns:
                break
            if source._typed_boundary:
                origin = source
            relation = source
        # Read only the furthest one: reading a nearer one recurses through every level below it.
        return None if origin is None else origin.types[origin.columns.index(column)]

    def _placeholder_rows(self) -> list[tuple[Any, ...]]:
        """Each probe level pads to `_PROBE_ROWS` rows, so partitioned offsets up to `_PROBE_ROWS - 2` stay typed."""
        if self._probe is None:
            hints = self._type_hints_for_current_columns()
            return self._typed_placeholder_rows(hints if hints is not None else self.types)
        projection, source = self._probe
        # A named select restarts the probe from its own types; probing through it would recurse down the whole chain.
        source_rows = (
            source._typed_placeholder_rows(source.types) if source._typed_boundary else source._placeholder_rows()
        )
        if not source_rows:
            return []
        source_rows = source_rows + [source_rows[0]] * (_PROBE_ROWS - len(source_rows))
        width = len(source_rows[0])
        first = ", ".join(f"? AS {quote_ident(column)}" for column in source.columns)
        rest = " UNION ALL SELECT " + ", ".join("?" for _ in range(width))
        sql = f"SELECT {projection} FROM ({'SELECT ' + first}{rest * (len(source_rows) - 1)})"  # nosec
        params = [value for row in source_rows for value in row]
        try:
            return [tuple(row) for row in self._connection.execute(sql, params).fetchall()]
        except sqlite3.OperationalError:
            return []

    @staticmethod
    def _typed_placeholder_rows(column_types: Sequence[pa.DataType | None]) -> list[tuple[Any, ...]]:
        pairs = [_placeholder_values(arrow_type) for arrow_type in column_types]
        first_row = tuple(pair[0] for pair in pairs)
        return [first_row, tuple(pair[1] for pair in pairs), first_row, first_row]

    def _types_for_raw_sql_projection(
        self, projection: str, output_columns: list[str]
    ) -> list[pa.DataType | None] | None:
        source_columns = self.columns
        source_type_hints = self._type_hints_for_current_columns()
        if source_type_hints is None or not _raw_sql_projection_starts_with_star(projection):
            return [None] * len(output_columns)
        if len(output_columns) < len(source_columns):
            return None
        if output_columns[: len(source_columns)] != source_columns:
            return None
        return source_type_hints + [None] * (len(output_columns) - len(source_columns))

    @staticmethod
    def _types_for_join_projection(
        left_cols: list[str],
        left_types: Sequence[pa.DataType | None] | None,
        right_cols: list[str],
        right_types: Sequence[pa.DataType | None] | None,
        shared: set[str],
        coalesce_shared: bool = False,
    ) -> list[pa.DataType | None] | None:
        if left_types is None or right_types is None:
            return None
        left_type_map = dict(zip(left_cols, left_types, strict=True))
        right_type_map = dict(zip(right_cols, right_types, strict=True))
        output_types = [
            _compatible_arrow_type(left_type_map[column], right_type_map[column])
            if coalesce_shared and column in shared
            else left_type_map[column]
            for column in left_cols
        ]
        output_types.extend(right_type_map[column] for column in right_cols if column not in shared)
        return output_types

    def filter(self, condition: str, params: tuple[Any, ...] = ()) -> "SqliteRelation":
        """Apply a filter condition using PEP 249 parameterized queries."""
        _assert_params_no_durations(params)
        params = tuple(_param_as_bindable(v, i) for i, v in enumerate(params))
        new_name = _next_table_name()
        types = self._types_for_current_columns()
        sql = (
            f"CREATE TEMP TABLE {quote_ident(new_name)} AS "  # nosec
            f"SELECT * FROM {quote_ident(self._table_name)} WHERE {condition}"
        )
        self._connection.execute(sql, params)
        return SqliteRelation(
            self._connection,
            new_name,
            _is_view=False,
            _types=types,
            _fallback_types=self._unhinted_types(),
        )

    def select(self, *columns: str, _raw_sql: str | None = None) -> "SqliteRelation":
        """Project columns. _raw_sql bypasses quoting: never pass user-controlled input."""
        if _raw_sql is None:
            self._require_columns(*columns)
        new_name = _next_table_name()
        if _raw_sql is not None:
            projection = _raw_sql
            types: list[pa.DataType | None] | None = None
        else:
            projection = ", ".join(quote_ident(c) for c in columns)
            hints = self._type_hints_for_current_columns()
            hint_map = dict(zip(self.columns, hints, strict=True)) if hints is not None else {}
            types = [hint_map[c] for c in columns] if all(c in hint_map for c in columns) else None
        sql = f"CREATE TEMP VIEW {quote_ident(new_name)} AS SELECT {projection} FROM {quote_ident(self._table_name)}"  # nosec
        self._connection.execute(sql)
        fallback: list[pa.DataType] | None = None
        output_columns: list[str] | None = None
        if _raw_sql is None:
            source_types = self._unhinted_types()
            if source_types is not None:
                type_map = dict(zip(self.columns, source_types, strict=True))
                if all(c in type_map for c in columns):
                    fallback = [type_map[c] for c in columns]
            # SQLite renames repeated names and pseudo-columns, so only certain names are seeded.
            distinct = len({fold_identifier(c) for c in columns}) == len(columns)
            if distinct and all(c in self.columns for c in columns):
                output_columns = list(columns)
        else:
            cursor = self._connection.execute(f"SELECT * FROM {quote_ident(new_name)} LIMIT 0")  # nosec
            output_columns = [desc[0] for desc in cursor.description]
            types = self._types_for_raw_sql_projection(projection, output_columns)
        rel = SqliteRelation(
            self._connection, new_name, _is_view=True, _types=types, _probe=(projection, self), _fallback_types=fallback
        )
        rel._typed_boundary = _raw_sql is None
        rel._cached_columns = output_columns
        return rel

    def set_alias(self, alias: str) -> "SqliteRelation":
        rel = SqliteRelation(
            self._connection,
            self._table_name,
            self._is_view,
            self._types_for_current_columns(),
            _fallback_types=self._unhinted_types(),
        )
        rel._alias = alias
        return rel

    def get_alias(self) -> str | None:
        return self._alias

    def limit(self, n: int) -> "SqliteRelation":
        new_name = _next_table_name()
        types = self._types_for_current_columns()
        sql = (
            f"CREATE TEMP VIEW {quote_ident(new_name)} AS SELECT * FROM {quote_ident(self._table_name)} LIMIT {int(n)}"  # nosec
        )
        self._connection.execute(sql)
        return SqliteRelation(
            self._connection,
            new_name,
            _is_view=True,
            _types=types,
            _fallback_types=self._unhinted_types(),
        )

    def _temporal_hint(self, column: str) -> pa.DataType | None:
        """The propagated date or timestamp hint of a column, else None; never scans rows."""
        hints = self._type_hints_for_current_columns()
        if hints is None or column not in self.columns:
            return None
        hint = hints[self.columns.index(column)]
        return hint if hint is not None and (pa.types.is_date(hint) or pa.types.is_timestamp(hint)) else None

    def _sort_key(self, column: str) -> str:
        hint = self._temporal_hint(column)
        if hint is None:
            return quote_ident(column)
        register_instant_function(self._connection)
        instant = f"{INSTANT_FN}({quote_ident(column)})"
        return f"({instant} / 86400000000)" if pa.types.is_date(hint) else instant

    def _assert_frame_supported(self, order_by: Sequence[str | OrderBy], frame: WindowFrame | None) -> None:
        if frame is None or frame.kind != "range" or not has_offset_bound(frame):
            return
        for name in self._order_names(order_by):
            hint = self._temporal_hint(name)
            if hint is not None and pa.types.is_timestamp(hint):
                raise ValueError(
                    f"RANGE frame with numeric offset bounds is not supported on timestamp column {name!r}"
                )

    def order(self, *columns: str) -> "SqliteRelation":
        """Return a new relation sorted by the given columns."""
        self._require_columns(*columns)
        new_name = _next_table_name()
        order_clause = ", ".join(self._sort_key(c) for c in columns)
        sql = (
            f"CREATE TEMP VIEW {quote_ident(new_name)} AS "  # nosec
            f"SELECT * FROM {quote_ident(self._table_name)} ORDER BY {order_clause}"
        )
        self._connection.execute(sql)
        rel = SqliteRelation(
            self._connection,
            new_name,
            _is_view=True,
            _types=self._type_hints_for_current_columns(),
            _probe=self._probe,
            _fallback_types=self._unhinted_types(),
        )
        rel._typed_boundary = self._typed_boundary
        rel._cached_columns = list(self.columns)
        return rel

    def drop(self) -> None:
        """Drop the underlying temp table or view."""
        if self._is_view:
            self._connection.execute(f"DROP VIEW IF EXISTS {quote_ident(self._table_name)}")
        else:
            self._connection.execute(f"DROP TABLE IF EXISTS {quote_ident(self._table_name)}")

    def join(self, other: "SqliteRelation", condition: str, how: str = "inner") -> "SqliteRelation":
        new_table = _next_table_name()

        self_alias = self._alias or "left_rel"
        other_alias = other._alias or "right_rel"

        # If condition is a bare column name (no "="), expand to qualified equality.
        # The condition may already be quoted by the merge engine (e.g. "col_name").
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

        if how == "outer":
            return self._full_outer_join(other, condition, new_table, self_alias, other_alias, shared)

        join_map = {
            "inner": "INNER JOIN",
            "left": "LEFT JOIN",
            "right": "LEFT JOIN",
        }
        join_clause = join_map.get(how)
        if join_clause is None:
            raise ValueError(f"Unsupported join type: {how}")

        if how == "right":
            sql_left_table = other._table_name
            sql_left_alias = other_alias
            sql_left_cols = other_cols
            sql_left_types = other._types_for_current_columns()
            sql_right_table = self._table_name
            sql_right_alias = self_alias
            sql_right_cols = self_cols
            sql_right_types = self._types_for_current_columns()
        else:
            sql_left_table = self._table_name
            sql_left_alias = self_alias
            sql_left_cols = self_cols
            sql_left_types = self._types_for_current_columns()
            sql_right_table = other._table_name
            sql_right_alias = other_alias
            sql_right_cols = other_cols
            sql_right_types = other._types_for_current_columns()

        projection = self._build_join_projection(sql_left_alias, sql_left_cols, sql_right_alias, sql_right_cols, shared)
        types = self._types_for_join_projection(sql_left_cols, sql_left_types, sql_right_cols, sql_right_types, shared)

        sql = (
            f"CREATE TEMP VIEW {quote_ident(new_table)} AS "  # nosec
            f"SELECT {projection} FROM {quote_ident(sql_left_table)} AS {quote_ident(sql_left_alias)} "
            f"{join_clause} {quote_ident(sql_right_table)} AS {quote_ident(sql_right_alias)} "
            f"ON {condition}"
        )
        self._connection.execute(sql)
        fallback = None
        if types is None:
            left_rel, right_rel = (other, self) if how == "right" else (self, other)
            fallback = self._types_for_join_projection(
                sql_left_cols, left_rel._affinity_types(), sql_right_cols, right_rel._affinity_types(), shared
            )
        return SqliteRelation(self._connection, new_table, _is_view=True, _types=types, _fallback_types=fallback)

    def _full_outer_join(
        self,
        other: "SqliteRelation",
        condition: str,
        new_table: str,
        self_alias: str,
        other_alias: str,
        shared: set[str],
    ) -> "SqliteRelation":
        """Emulate FULL OUTER JOIN: LEFT JOIN UNION ALL reversed LEFT JOIN (excluding matches)."""
        self_cols = self.columns
        other_cols = other.columns

        q_self_alias = quote_ident(self_alias)
        q_other_alias = quote_ident(other_alias)

        # Left part: self LEFT JOIN other
        left_proj = self._build_join_projection(self_alias, self_cols, other_alias, other_cols, shared)
        left_sql = (
            f"SELECT {left_proj} FROM {quote_ident(self._table_name)} AS {q_self_alias} "  # nosec
            f"LEFT JOIN {quote_ident(other._table_name)} AS {q_other_alias} "
            f"ON {condition}"
        )

        # Right part: other LEFT JOIN self WHERE self keys are NULL (unmatched right rows)
        right_proj = self._build_join_projection(
            self_alias, self_cols, other_alias, other_cols, shared, prefer_right_shared=True
        )
        # Unmatched right rows have a NULL self (left) join key. Derive it from the quoted
        # condition so a nullable non-key shared column can never be chosen as the indicator.
        match = re.search(re.escape(q_self_alias) + r'\.("(?:[^"]|"")+")', condition)
        if match is None:
            raise ValueError(f"Cannot derive left join key from condition: {condition}")
        where_clause = f"WHERE {q_self_alias}.{match.group(1)} IS NULL"

        right_sql = (
            f"SELECT {right_proj} FROM {quote_ident(other._table_name)} AS {q_other_alias} "  # nosec
            f"LEFT JOIN {quote_ident(self._table_name)} AS {q_self_alias} "
            f"ON {condition} "
            f"{where_clause}"
        )

        types = self._types_for_join_projection(
            self_cols,
            self._types_for_current_columns(),
            other_cols,
            other._types_for_current_columns(),
            shared,
            coalesce_shared=True,
        )
        sql = f"CREATE TEMP VIEW {quote_ident(new_table)} AS {left_sql} UNION ALL {right_sql}"
        self._connection.execute(sql)
        fallback = None
        if types is None:
            fallback = self._types_for_join_projection(
                self_cols, self._affinity_types(), other_cols, other._affinity_types(), shared, coalesce_shared=True
            )
        return SqliteRelation(self._connection, new_table, _is_view=True, _types=types, _fallback_types=fallback)

    @staticmethod
    def _build_join_projection(
        left_alias: str,
        left_cols: list[str],
        right_alias: str,
        right_cols: list[str],
        shared: set[str],
        prefer_right_shared: bool = False,
    ) -> str:
        ql = quote_ident(left_alias)
        qr = quote_ident(right_alias)
        select_parts: list[str] = []
        for c in left_cols:
            qc = quote_ident(c)
            if c in shared and prefer_right_shared:
                select_parts.append(f"COALESCE({ql}.{qc}, {qr}.{qc}) AS {qc}")
            else:
                select_parts.append(f"{ql}.{qc} AS {qc}")
        for c in right_cols:
            if c not in shared:
                qc = quote_ident(c)
                select_parts.append(f"{qr}.{qc} AS {qc}")
        return ", ".join(select_parts)

    def _project_raw(self, projection: str) -> "SqliteRelation":
        return self.select(_raw_sql=projection)

    def _select_ordered(self, columns: Sequence[str], order_column: str) -> "SqliteRelation":
        new_name = _next_table_name()
        projection = ", ".join(quote_ident(c) for c in columns)
        sql = (
            f"CREATE TEMP VIEW {quote_ident(new_name)} AS "  # nosec
            f"SELECT {projection} FROM {quote_ident(self._table_name)} ORDER BY {quote_ident(order_column)}"
        )
        self._connection.execute(sql)
        hints = self._type_hints_for_current_columns()
        types = None
        if hints is not None:
            hint_map = dict(zip(self.columns, hints, strict=True))
            types = [hint_map[c] for c in columns]
        fallback = None
        source_types = self._unhinted_types()
        if source_types is not None:
            type_map = dict(zip(self.columns, source_types, strict=True))
            fallback = [type_map[c] for c in columns]
        rel = SqliteRelation(
            self._connection, new_name, _is_view=True, _types=types, _probe=(projection, self), _fallback_types=fallback
        )
        rel._cached_columns = list(columns)
        return rel

    def _assert_window_supported(self) -> None:
        _assert_window_supported()

    def _assert_nulls_supported(self, order_by: Sequence[str | OrderBy]) -> None:
        _assert_nulls_supported(order_by)

    def append_column(self, name: str, values: list[Any]) -> "SqliteRelation":
        """Return a new relation with an additional column appended positionally."""
        return self.append_columns({name: values})

    def append_columns(self, columns: dict[str, list[Any]]) -> "SqliteRelation":
        """Like ``append_column`` for several columns, in one positional join."""
        for name in columns:
            self._ensure_column_absent(name)
        current_types = self._types_for_current_columns()
        new_col_rel = SqliteRelation.from_dict(self._connection, columns)
        ensure_append_lengths(columns, len(self))
        new_col_types = new_col_rel._types_for_current_columns()
        rn = self._pick_helper_column(*columns)
        qrn = quote_ident(rn)
        left_name = _next_table_name()
        right_name = _next_table_name()
        result_name = _next_table_name()

        left_cols = ", ".join(quote_ident(c) for c in self.columns)
        self._connection.execute(
            f"CREATE TEMP VIEW {quote_ident(left_name)} AS "  # nosec
            f"SELECT {left_cols}, ROW_NUMBER() OVER () AS {qrn} "
            f"FROM {quote_ident(self._table_name)}"
        )
        self._connection.execute(
            f"CREATE TEMP VIEW {quote_ident(right_name)} AS "  # nosec
            f"SELECT {', '.join(quote_ident(n) for n in columns)}, ROW_NUMBER() OVER () AS {qrn} "
            f"FROM {quote_ident(new_col_rel._table_name)}"
        )

        keep = ", ".join(f"{quote_ident(left_name)}.{quote_ident(c)}" for c in self.columns)
        keep += "".join(f", {quote_ident(right_name)}.{quote_ident(n)}" for n in columns)
        self._connection.execute(
            f"CREATE TEMP VIEW {quote_ident(result_name)} AS "  # nosec
            f"SELECT {keep} FROM {quote_ident(left_name)} "
            f"INNER JOIN {quote_ident(right_name)} "
            f"ON {quote_ident(left_name)}.{qrn} = {quote_ident(right_name)}.{qrn}"
        )
        types = current_types + new_col_types if current_types is not None and new_col_types is not None else None
        fallback = [*self._affinity_types(), *new_col_rel._affinity_types()] if types is None else None
        return SqliteRelation(self._connection, result_name, _is_view=True, _types=types, _fallback_types=fallback)

    def to_arrow_table(self) -> pa.Table:
        cursor = self._connection.execute(f"SELECT * FROM {quote_ident(self._table_name)}")  # nosec
        cols = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()

        if not rows:
            arrays = [pa.array([], type=arrow_type) for arrow_type in self.types]
            return pa.table(dict(zip(cols, arrays)))

        col_data: dict[str, list[Any]] = {c: [] for c in cols}
        for row in rows:
            for c, val in zip(cols, row):
                col_data[c].append(val)

        type_hints = self._types_for_current_columns()
        arrays = []
        for idx, column in enumerate(cols):
            arrow_type = (
                type_hints[idx] if type_hints is not None else _infer_arrow_type_from_values(col_data[column], column)
            )
            arrays.append(_build_arrow_column(column, col_data[column], arrow_type))
        return pa.table(dict(zip(cols, arrays, strict=True)))

    def df(self) -> Any:
        return arrow_to_pandas(self.to_arrow_table())

    def __len__(self) -> int:
        cursor = self._connection.execute(f"SELECT COUNT(*) FROM {quote_ident(self._table_name)}")  # nosec
        result: int = cursor.fetchone()[0]
        return result

    @classmethod
    def from_arrow(cls, connection: sqlite3.Connection, arrow_table: pa.Table) -> "SqliteRelation":
        """Build a relation; wrapped (dictionary, run-end-encoded, extension) columns read back as their plain type."""
        cols = arrow_table.column_names
        ensure_distinct_identifiers(cols, "from_arrow")
        peeled = {name: _peel_wrapped(col) for name, col in zip(cols, arrow_table.columns, strict=True)}
        _assert_arrow_storable(peeled)
        for name, peeled_col in peeled.items():
            assert_arrow_microsecond_precision(pa.table({name: peeled_col}), "SQLite")
        _assert_arrow_storable_temporal(peeled)
        plain_types = [col.type for col in peeled.values()]
        table_name = _next_table_name()

        col_defs = ", ".join(
            f"{quote_ident(c)} {_arrow_type_to_sqlite(t)}" for c, t in zip(cols, plain_types, strict=True)
        )
        connection.execute(f"CREATE TEMP TABLE {quote_ident(table_name)} ({col_defs})")

        if arrow_table.num_rows > 0:
            placeholders = ", ".join("?" for _ in cols)
            insert_sql = f"INSERT INTO {quote_ident(table_name)} VALUES ({placeholders})"  # nosec
            rows = [
                tuple(_bind_value(v) for v in row) for row in zip(*(col.to_pylist() for col in arrow_table.columns))
            ]
            connection.executemany(insert_sql, rows)

        return cls(connection, table_name, _types=plain_types)

    @classmethod
    def from_dict(cls, connection: sqlite3.Connection, data: dict[str, list[Any]]) -> "SqliteRelation":
        if pa is None:
            raise ImportError(
                "pyarrow is required to build a SQLite relation from a dict. "
                "Install it with: pip install 'mloda[sqlite]'"
            )
        table_name = _next_table_name()
        cols = list(data.keys())

        if not cols:
            raise ValueError("Cannot create relation from empty dictionary")
        ensure_distinct_identifiers(cols, "from_dict")
        _assert_dict_storable_temporal(data)
        time_columns = _time_column_names(data)
        _assert_dict_storable(data)
        data = {c: _numpy_cells_as_python(c, _gaps_as_none(c, data[c], time_columns)) for c in cols}
        _assert_dict_ints_in_range(data)

        types = [_infer_arrow_type_from_values(data[column], column) for column in cols]
        sqlite_types = {column: _infer_sqlite_type_from_values(data[column]) for column in cols}
        col_defs = ", ".join(f"{quote_ident(c)} {sqlite_types[c]}" for c in cols)
        connection.execute(f"CREATE TEMP TABLE {quote_ident(table_name)} ({col_defs})")

        num_rows = len(data[cols[0]])
        if not all(len(data[c]) == num_rows for c in cols):
            raise ValueError("All columns must have the same length.")
        if num_rows > 0:
            placeholders = ", ".join("?" for _ in cols)
            insert_sql = f"INSERT INTO {quote_ident(table_name)} VALUES ({placeholders})"  # nosec
            rows = []
            for i in range(num_rows):
                row = tuple(_bind_value(data[c][i]) for c in cols)
                rows.append(row)
            connection.executemany(insert_sql, rows)

        return cls(connection, table_name, _types=types)
