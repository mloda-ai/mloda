# Annotations stay strings so the pa.Table signatures below do not dereference pa at import time.
from __future__ import annotations

import numbers
from collections import Counter
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, TimeUnit
from mloda.core.abstract_plugins.components.contract.time_value import duration_micros
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda.user import Index
from mloda.user import JoinType
from mloda.provider import BaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.pyarrow import pyarrow_type_semantics
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_time_text import parse_iso_time_text
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    pick_helper_column_name,
)

try:
    import pyarrow as pa
    import pyarrow.compute as pc
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]
    pc = None


class PyArrowMergeEngine(BaseMergeEngine):
    column_classifier = pyarrow_type_semantics.column_semantics

    def _align_time_keys(self, left_data: Any, right_data: Any, pairs: list[tuple[str, str]]) -> tuple[Any, Any]:
        """Cast each key pair to the left zone and the finer unit with a safe cast."""
        for left_col, right_col in pairs:
            left_type = left_data.schema.field(left_col).type
            right_type = right_data.schema.field(right_col).type
            if left_type == right_type:
                continue
            unit = max(left_type.unit, right_type.unit, key=lambda u: TimeUnit(u).per_second)
            target = pa.timestamp(unit, tz=left_type.tz)
            left_data = left_data.set_column(
                left_data.schema.get_field_index(left_col), left_col, pc.cast(left_data[left_col], target)
            )
            right_data = right_data.set_column(
                right_data.schema.get_field_index(right_col), right_col, pc.cast(right_data[right_col], target)
            )
        return left_data, right_data

    @staticmethod
    def _normalize_string_types(table: pa.Table, key_columns: list[str]) -> pa.Table:
        """
        Normalize string types in key columns to ensure join compatibility.

        PyArrow has both string and large_string types which are incompatible
        for join operations. This method casts all string-like types in the
        specified key columns to the standard string type.

        Args:
            table: PyArrow table to normalize
            key_columns: List of column names that are join keys

        Returns:
            pa.Table: Table with normalized string types in key columns
        """
        schema = table.schema
        new_columns = []
        new_fields = []

        for field, column in zip(schema, table.columns):
            # If this is a join key column and has a string-like type, normalize it
            if field.name in key_columns and (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
                # Cast to standard string type
                normalized_column = pc.cast(column, pa.string())
                new_columns.append(normalized_column)
                new_fields.append(pa.field(field.name, pa.string()))
            else:
                new_columns.append(column)
                new_fields.append(field)

        return pa.table(new_columns, schema=pa.schema(new_fields))

    @staticmethod
    def _retype_null_column(table: pa.Table, column: str, target: pa.DataType) -> pa.Table:
        """Cast a null-typed column to the target type, leaving any other column as is."""
        index = table.schema.get_field_index(column)
        if not pa.types.is_null(table.schema.field(index).type):
            return table
        return table.set_column(index, column, table.column(index).cast(target))

    @classmethod
    def _retype_null_pair(
        cls, left: pa.Table, right: pa.Table, left_key: str, right_key: str, placeholder: pa.DataType
    ) -> tuple[pa.Table, pa.Table, bool]:
        """Give a null-typed key the other side's type, or the placeholder; the flag says both were null."""
        left_type = left.schema.field(left_key).type
        right_type = right.schema.field(right_key).type
        untyped = pa.types.is_null(left_type) and pa.types.is_null(right_type)
        if untyped:
            left_type = right_type = placeholder
        left = cls._retype_null_column(left, left_key, right_type)
        right = cls._retype_null_column(right, right_key, left_type)
        return left, right, untyped

    @staticmethod
    def _restore_null_columns(table: pa.Table, columns: list[str]) -> pa.Table:
        """Make placeholder-typed columns null-typed again; Arrow has no cast to null."""
        for column in columns:
            table = table.set_column(table.column_names.index(column), column, pa.nulls(table.num_rows))
        return table

    @staticmethod
    def _joins_natively(t: pa.DataType, asof: bool) -> bool:
        """Whether Arrow's join/asof-join kernels can carry this payload type without a row-index swap."""
        always = (
            pa.types.is_boolean(t)
            or pa.types.is_integer(t)
            or pa.types.is_float32(t)
            or pa.types.is_float64(t)
            or pa.types.is_date(t)
            or pa.types.is_time(t)
            or pa.types.is_timestamp(t)
            or pa.types.is_string(t)
            or pa.types.is_large_string(t)
            or pa.types.is_binary(t)
            or pa.types.is_large_binary(t)
        )
        if always:
            return True
        if asof:
            return False
        if (
            pa.types.is_float16(t)
            or pa.types.is_decimal(t)
            or pa.types.is_duration(t)
            or pa.types.is_interval(t)
            or pa.types.is_fixed_size_binary(t)
        ):
            return True
        if pa.types.is_dictionary(t):
            return PyArrowMergeEngine._joins_natively(t.value_type, asof)
        if isinstance(t, pa.BaseExtensionType):
            return PyArrowMergeEngine._joins_natively(t.storage_type, asof)
        return False

    @staticmethod
    def _without_views(t: pa.DataType) -> pa.DataType:
        """Replace string_view/binary_view with large_string/large_binary, recursing through nested types."""
        if pa.types.is_string_view(t):
            return pa.large_string()
        if pa.types.is_binary_view(t):
            return pa.large_binary()
        if pa.types.is_list(t) or pa.types.is_large_list(t):
            value_type = PyArrowMergeEngine._without_views(t.value_type)
            return pa.large_list(value_type) if pa.types.is_large_list(t) else pa.list_(value_type)
        if pa.types.is_fixed_size_list(t):
            return pa.list_(PyArrowMergeEngine._without_views(t.value_type), t.list_size)
        if pa.types.is_list_view(t) or pa.types.is_large_list_view(t):
            value_field = t.value_field.with_type(PyArrowMergeEngine._without_views(t.value_field.type))
            return pa.large_list_view(value_field) if pa.types.is_large_list_view(t) else pa.list_view(value_field)
        if pa.types.is_struct(t):
            return pa.struct([f.with_type(PyArrowMergeEngine._without_views(f.type)) for f in t])
        if pa.types.is_map(t):
            key_field = t.key_field.with_type(PyArrowMergeEngine._without_views(t.key_field.type))
            item_field = t.item_field.with_type(PyArrowMergeEngine._without_views(t.item_field.type))
            return pa.map_(key_field, item_field, keys_sorted=t.keys_sorted)
        return t

    @staticmethod
    def _swap_out_payload_columns(
        table: pa.Table,
        key_columns: list[str],
        taken: set[str],
        placeholders: dict[str, tuple[str, pa.ChunkedArray]],
        asof: bool,
    ) -> pa.Table:
        """Swap payload columns the join cannot carry, repeated names included, for row-index placeholders."""
        counts = Counter(table.column_names)
        row_index: pa.Array | None = None
        for i, field in enumerate(table.schema):
            if field.name in key_columns:
                continue
            if counts[field.name] == 1 and PyArrowMergeEngine._joins_natively(field.type, asof):
                continue
            if row_index is None:
                n = table.num_rows
                row_index = pc.subtract(pc.cumulative_sum(pa.repeat(pa.scalar(1, pa.int64()), n)), 1)
            placeholder_name = pick_helper_column_name(taken=taken, prefix="mloda_payload_row")
            taken.add(placeholder_name)
            placeholders[placeholder_name] = (field.name, table.column(i))
            table = table.set_column(i, placeholder_name, row_index)
        return table

    @classmethod
    def _take_rows(cls, column: pa.ChunkedArray, idx: pa.ChunkedArray) -> pa.ChunkedArray:
        """Take rows, working around missing take kernels for run-end-encoded, view and nested view types."""
        t = column.type
        if pa.types.is_run_end_encoded(t):
            taken = cls._take_rows(pc.run_end_decode(column), idx)
            run_end_type = t.run_end_type if len(taken) < 1 << (t.run_end_type.bit_width - 1) else pa.int64()
            return pc.run_end_encode(taken, run_end_type=run_end_type)
        # No take kernel for view types (nor nested types containing them): cast to their
        # non-view equivalent, take, and cast back.
        plain = cls._without_views(t)
        if plain != t:
            return column.cast(plain).take(idx).cast(t)
        return column.take(idx)

    @classmethod
    def _restore_payload_columns(
        cls, table: pa.Table, placeholders: dict[str, tuple[str, pa.ChunkedArray]]
    ) -> pa.Table:
        """Replace row-index placeholders with the original payload columns, reindexed by the join result."""
        for i, name in enumerate(table.column_names):
            if name in placeholders:
                original_name, original_column = placeholders[name]
                table = table.set_column(i, original_name, cls._take_rows(original_column, table.column(i)))
        return table

    def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("inner", left_data, right_data, left_index, right_index, JoinType.INNER)

    def _merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("left outer", left_data, right_data, left_index, right_index, JoinType.LEFT)

    def _merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("right outer", left_data, right_data, left_index, right_index, JoinType.RIGHT)

    def _merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("full outer", left_data, right_data, left_index, right_index, JoinType.OUTER)

    def _merge_append(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        # Ensure the schemas of both tables match before appending
        if left_data.schema != right_data.schema:
            raise ValueError("Schemas of the tables do not match for append operation.")
        return pa.concat_tables([left_data, right_data])

    def _merge_asof(
        self,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
        asof_config: AsOfJoinConfig,
    ) -> Any:
        if asof_config.direction == "nearest":
            raise ValueError(f"{self.__class__.__name__} asof does not support direction='nearest'.")

        if asof_config.allow_exact_matches is False:
            raise ValueError(
                f"{self.__class__.__name__} asof does not support allow_exact_matches=False; "
                "Acero's match range always includes exact matches."
            )

        tol = asof_config.tolerance
        if tol is not None and not isinstance(tol, timedelta):
            if not (isinstance(tol, numbers.Integral) or float(tol).is_integer()):
                raise ValueError(
                    f"{self.__class__.__name__} asof requires an integer number tolerance; "
                    "non-integer numbers are not supported."
                )

        by_left = list(left_index.index)
        by_right = list(right_index.index)
        lt, rt = asof_config.left_time_column, asof_config.right_time_column
        for column in (left_data[lt], right_data[rt]):
            if pa.types.is_duration(column.type):
                raise ValueError(
                    f"{self.__class__.__name__} asof cannot join on a duration time column ({column.type}); "
                    "Acero does not support it."
                )

        left_cols = list(left_data.column_names)
        right_cols = list(right_data.column_names)

        right_match = set(by_right) | {rt}
        right_value_keep = [i for i, c in enumerate(right_cols) if c not in right_match and c not in left_cols]
        right_key_carry = [c for c in right_match if c not in left_cols]

        right_select = by_right + [rt] + right_value_keep
        right_join = right_data.select(right_select)

        taken = set(left_cols) | set(right_join.column_names)
        carry_to_original: dict[str, str] = {}
        for c in right_key_carry:
            carry_name = pick_helper_column_name(taken=taken, prefix="mloda_asof_carry")
            taken.add(carry_name)
            right_join = right_join.append_column(carry_name, right_data[c])
            carry_to_original[carry_name] = c

        left_data = self._normalize_string_types(left_data, by_left)
        right_join = self._normalize_string_types(right_join, by_right)

        time_placeholder = pa.timestamp("us") if isinstance(tol, timedelta) else pa.int64()
        key_pairs = [(left_key, right_key, pa.int64()) for left_key, right_key in zip(by_left, by_right)]
        untyped_left: list[str] = []
        for left_key, right_key, placeholder in [*key_pairs, (lt, rt, time_placeholder)]:
            left_data, right_join, untyped = self._retype_null_pair(
                left_data, right_join, left_key, right_key, placeholder
            )
            if untyped:
                untyped_left.append(left_key)

        placeholders: dict[str, tuple[str, pa.ChunkedArray]] = {}
        left_data = self._swap_out_payload_columns(left_data, by_left + [lt], taken, placeholders, asof=True)
        right_join = self._swap_out_payload_columns(right_join, by_right + [rt], taken, placeholders, asof=True)

        if isinstance(tol, timedelta):
            magnitude = self._timedelta_in_on_unit(tol, left_data[lt].type)
        elif tol is not None:
            magnitude = int(tol)
        else:
            left_on_i = self._on_as_int64(left_data[lt])
            right_on_i = self._on_as_int64(right_join[rt])
            combined = pa.concat_arrays([left_on_i.combine_chunks(), right_on_i.combine_chunks()])
            mm = pc.min_max(combined).as_py()
            magnitude = 0 if mm["min"] is None or mm["max"] is None else (mm["max"] - mm["min"])

        signed_tol = -magnitude if asof_config.direction == "backward" else magnitude
        _INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
        signed_tol = max(_INT64_MIN, min(signed_tol, _INT64_MAX))

        result = left_data.sort_by(lt).join_asof(
            right_join.sort_by(rt),
            on=lt,
            by=by_left,
            right_on=rt,
            right_by=by_right,
            tolerance=signed_tol,
        )

        result = self._restore_payload_columns(result, placeholders)

        if carry_to_original:
            new_names = [carry_to_original.get(name, name) for name in result.column_names]
            result = result.rename_columns(new_names)

        return self._restore_null_columns(result, untyped_left)

    @staticmethod
    def _on_as_int64(column: pa.ChunkedArray) -> pa.ChunkedArray:
        if pa.types.is_date32(column.type) or pa.types.is_time32(column.type):
            column = pc.cast(column, pa.int32())
        return pc.cast(column, pa.int64())

    @staticmethod
    def _timedelta_in_on_unit(tol: timedelta, on_type: pa.DataType) -> int:
        """Whole units of the on-column's type in the timedelta, floored."""
        micros = duration_micros(tol)
        if pa.types.is_date32(on_type):
            return micros // 86_400_000_000
        if pa.types.is_date64(on_type):
            return micros // 1000
        factor = {"s": 1_000_000, "ms": 1000, "us": 1, "ns": 1}[on_type.unit]
        return micros * 1000 if on_type.unit == "ns" else micros // factor

    def _coerce_asof_time_column(self, data: Any, column: str, empty_kind: ColumnKind | None = None) -> Any:
        parsed = parse_iso_time_text(data.column(column), column, empty_kind)
        index = data.schema.get_field_index(column)
        return data.set_column(index, pa.field(column, parsed.type), parsed)

    def _project_columns(self, data: Any, columns: Sequence[tuple[str, str]]) -> Any:
        positions: dict[str, list[int]] = {}
        for i, name in enumerate(data.column_names):
            positions.setdefault(name, []).append(i)
        # Each request for a repeated name takes its next occurrence.
        picked = [positions[s].pop(0) if len(positions[s]) > 1 else positions[s][0] for _, s in columns]
        return pa.table([data.column(i) for i in picked], names=[target for target, _ in columns])

    def get_column_names(self, data: Any) -> list[str] | None:
        return list(data.column_names)

    def join_logic(
        self, join_type: str, left_data: Any, right_data: Any, left_index: Index, right_index: Index, jointype: JoinType
    ) -> Any:
        left_keys = list(left_index.index)
        right_keys = list(right_index.index)
        direct_keys = {left_key for left_key, right_key in zip(left_keys, right_keys) if left_key == right_key}
        # Differently named right keys whose name the left frame has too.
        clashing = [k for k in dict.fromkeys(right_keys) if k in left_data.column_names and k not in direct_keys]

        # Join on helper copies of differently named keys so Arrow leaves both originals untouched;
        # each then keeps its real value or NULL on its unmatched side.
        taken = set(left_data.column_names) | set(right_data.column_names)
        join_left_keys, join_right_keys = list(left_keys), list(right_keys)
        helper_columns: set[str] = set()
        for i, (left_key, right_key) in enumerate(zip(left_keys, right_keys)):
            if left_key == right_key:
                continue
            join_left_keys[i] = pick_helper_column_name(taken=taken, prefix="mloda_left_join_key")
            taken.add(join_left_keys[i])
            join_right_keys[i] = pick_helper_column_name(taken=taken, prefix="mloda_right_join_key")
            taken.add(join_right_keys[i])
            left_data = left_data.append_column(join_left_keys[i], left_data[left_key])
            right_data = right_data.append_column(join_right_keys[i], right_data[right_key])
            helper_columns |= {join_left_keys[i], join_right_keys[i]}

        # A clashing right column is dropped, unless it is also a left key: then it is carried under a new name.
        carried: dict[str, str] = {}
        for key in clashing:
            if key in left_keys:
                carried[key] = pick_helper_column_name(taken=taken, prefix="mloda_right_key_carry")
                taken.add(carried[key])
        right_data = right_data.select(
            [i for i, c in enumerate(right_data.column_names) if c not in clashing or c in carried]
        )
        right_data = right_data.rename_columns([carried.get(c, c) for c in right_data.column_names])

        # Normalize string types in join key columns to ensure compatibility
        # (e.g., string vs large_string are incompatible in PyArrow joins)
        left_data = self._normalize_string_types(left_data, [*join_left_keys, *carried])
        right_data = self._normalize_string_types(right_data, [*join_right_keys, *carried.values()])

        # Arrow cannot join on null-typed keys: take the other side's type, or int64 if both are null.
        untyped_keys: list[str] = []
        for left_key, right_key in zip(join_left_keys, join_right_keys):
            left_data, right_data, untyped = self._retype_null_pair(
                left_data, right_data, left_key, right_key, pa.int64()
            )
            if untyped and left_key == right_key:
                untyped_keys.append(left_key)

        placeholders: dict[str, tuple[str, pa.ChunkedArray]] = {}
        left_data = self._swap_out_payload_columns(left_data, join_left_keys, taken, placeholders, asof=False)
        right_data = self._swap_out_payload_columns(right_data, join_right_keys, taken, placeholders, asof=False)

        result = left_data.join(
            right_data,
            keys=join_left_keys,
            right_keys=join_right_keys,
            join_type=join_type,
        )

        result = self._restore_payload_columns(result, placeholders)

        result = self._restore_null_columns(result, untyped_keys)

        # Inner and left joins keep the left values of a carried key, as does an outer join of two types.
        if jointype in (JoinType.RIGHT, JoinType.OUTER):
            for key, carry in carried.items():
                values = result[carry]
                # A null-typed key holds nothing to keep, and coalesce cannot mix it with another type.
                if jointype == JoinType.OUTER and not pa.types.is_null(result[key].type):
                    if result[key].type != values.type:
                        continue
                    values = pc.coalesce(result[key], values)
                result = result.set_column(result.column_names.index(key), key, values)

        # Drop helpers by index: a shared non-key column name would make a name-based select ambiguous.
        drop = helper_columns | set(carried.values())
        if drop:
            result = result.select([i for i, name in enumerate(result.column_names) if name not in drop])

        return result
