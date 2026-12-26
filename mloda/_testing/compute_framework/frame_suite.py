"""Conformance suites for empty results, ComputeFramework._append_columns, seed_frame and held columns."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any, ClassVar
from zoneinfo import ZoneInfo

import pytest

from mloda._testing.compute_framework.host import ComputeFrameworkSuite
from mloda._testing.compute_framework_shape import serves_column_list, serves_seed
from mloda._testing.framework_adapter import FrameworkAdapter
from mloda._testing.compute_framework.ignore_timezone import IGNORE_TIMEZONE_VALUES, set_ignore_timezone
from mloda._testing.source import reclaim
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.components.divergence import TemporalLimit
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet, TimeValueError
from mloda.user import DataType, Feature

__all__ = ["AppendColumnsSuite", "EmptyResultSuite", "HeldColumnSuite", "SeedSuite"]

_ONE_ROW = TypedTestData(
    {"a": (DataType.INT64, (1,)), "flag": (DataType.BOOLEAN, (True,)), "name": (DataType.STRING, ("x",))}
)
_EMPTY = TypedTestData({"a": (DataType.INT64, ()), "flag": (DataType.BOOLEAN, ()), "name": (DataType.STRING, ())})
_APPENDABLE = TypedTestData(
    {
        "a": (DataType.INT64, (1, 2, 3)),
        "n": (DataType.INT64, (1, None, 3)),
        "flag": (DataType.BOOLEAN, (True, None, False)),
    }
)


def _assert_type(adapter: FrameworkAdapter, frame: Any, column: str, declared: DataType, reference: Any) -> None:
    """has_type must not be False; where the adapter cannot tell (None), the type must equal the reference frame's."""
    exact = adapter.has_type(frame, column, declared)
    if exact is None:
        assert adapter.column_type(frame, column) == adapter.column_type(reference, column), (
            f"column '{column}' changed type from {adapter.column_type(reference, column)}"
        )
    else:
        assert exact, f"column '{column}' lost the declared type {declared}"


class EmptyResultSuite(ComputeFrameworkSuite, suite_base=True):
    """Contract tests of extract_column_names on zero-row and non-empty frames; every framework is served."""

    aspect = "empty result"

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return True

    def test_extract_column_names_on_empty_data(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        columns = framework_instance._extract_column_names(self.frame(adapter, "empty", _EMPTY))
        assert columns, "schema-bearing zero-row frame must expose its columns (state C)"

    def test_empty_frame_keeps_declared_column_types(self, adapter: FrameworkAdapter) -> None:
        empty = self.frame(adapter, "empty", _EMPTY)
        reference = self.frame(adapter, "one_row", _ONE_ROW)
        for column, declared in _EMPTY.types.items():
            _assert_type(adapter, empty, column, declared, reference)

    def test_extract_column_names_on_non_empty_data(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        assert framework_instance._extract_column_names(self.frame(adapter, "non_empty", _ONE_ROW))

    def test_public_extract_column_names_is_instance_free(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        """Public ``extract_column_names`` works on the class and through an instance."""
        empty_data = self.frame(adapter, "empty", _EMPTY)
        non_empty_data = self.frame(adapter, "non_empty", _ONE_ROW)
        framework_cls = type(framework_instance)

        columns = framework_cls.extract_column_names(non_empty_data)
        assert columns
        assert framework_cls.extract_column_names(empty_data)
        assert framework_instance.extract_column_names(non_empty_data) == columns


def _leaf_values(cell: Any, key: str | None) -> list[Any]:
    """The temporal leaves of one read list cell, or the ``key`` field of one read struct cell."""
    if key is not None:
        as_dict = getattr(cell, "asDict", None)
        return [(as_dict() if as_dict is not None else cell)[key]]
    return list(cell)


class _NonRootFeatureGroup:
    @classmethod
    def replaces_rows(cls) -> bool:
        return False

    @classmethod
    def get_class_name(cls) -> str:
        return cls.__name__


class _RowReplacingFeatureGroup(_NonRootFeatureGroup):
    @classmethod
    def replaces_rows(cls) -> bool:
        return True


def _data_creator_stub() -> type[DataCreatorFeatureGroup]:
    """A fresh stub, tracked so it never outlives its test in the class registry."""

    class _DataCreatorStub(DataCreatorFeatureGroup):
        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            return {}

    return reclaim.track(_DataCreatorStub)


class _ReclaimsBuiltClasses:
    """Autouse reclaim of the classes a suite builds."""

    @pytest.fixture(autouse=True)
    # The "_a_" prefix sorts it first among autouse fixtures, so its mark is the outermost.
    def _a_reclaim_suite_built_classes(self) -> Iterator[None]:
        yield from reclaim.reclaimed_scope()


def _returning_group(frame: Any = None) -> type[FeatureGroup]:
    """A fresh tracked group returning ``frame``, or its input data when None."""

    class _ReturningGroup(FeatureGroup):
        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            return data if frame is None else frame

    return reclaim.track(_ReturningGroup)


class HeldColumnSuite(_ReclaimsBuiltClasses, ComputeFrameworkSuite, suite_base=True):
    """Contract tests of _column_list and the refusal of a step repeating a column its input holds."""

    aspect = "held column"

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return serves_column_list(framework)

    def _repeated(self, adapter: FrameworkAdapter) -> Any:
        return self.duplicate_column_frame(adapter, DataType.INT64, DataType.INT64)

    def _run(self, framework_instance: Any, group: type[FeatureGroup], data: Any) -> Any:
        framework_instance.run_calculation(group, FeatureSet([Feature("a")]), location=None, data=data)
        return framework_instance.data

    def test_column_list_keeps_repeats(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> None:
        frame = self._repeated(adapter)

        columns = framework._column_list(frame)

        assert columns is not None
        assert list(columns).count("a") == 2
        assert "a" in framework.extract_column_names(frame)

    def test_step_repeating_a_held_column_is_refused(
        self, adapter: FrameworkAdapter, framework: type[ComputeFramework], framework_instance: Any
    ) -> None:
        data = self.frame(adapter, "single", TypedTestData({"a": (DataType.INT64, (1,))}))
        group = _returning_group(self._repeated(adapter))

        with pytest.raises(ColumnCollisionError) as raised:
            self._run(framework_instance, group, data)

        error = raised.value
        assert error.reason == "held_column"
        assert error.feature == "a"
        assert error.feature_group == group.get_class_name()
        assert error.compute_framework == framework.get_class_name()

    def test_repeat_already_in_the_input_is_not_blamed(
        self, adapter: FrameworkAdapter, framework: type[ComputeFramework], framework_instance: Any
    ) -> None:
        result = self._run(framework_instance, _returning_group(), self._repeated(adapter))

        columns = framework._column_list(result)
        assert columns is not None
        assert list(columns).count("a") == 2


class SeedSuite(ComputeFrameworkSuite, suite_base=True):
    """Contract tests of seed_frame: a seed shares the source's data and is isolated from changes on either side."""

    aspect = "seed"
    required_hooks = ("change_in_place",)

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return serves_seed(framework)

    def change_in_place(self, data: Any, column: str, values: list[Any]) -> Any:
        """Add ``column`` to ``data`` in place where the framework can; return the changed frame (new if it must)."""
        raise NotImplementedError

    def test_changing_a_seed_leaves_source_and_sibling(
        self, adapter: FrameworkAdapter, framework: type[ComputeFramework]
    ) -> None:
        source = self.frame(adapter, "source", _APPENDABLE)
        before = self.rows(adapter, source)
        first = framework.seed_frame(source)
        second = framework.seed_frame(source)
        assert first is not None and second is not None
        assert self.rows(adapter, first) == before

        changed = self.change_in_place(first, "x", list(range(len(before))))

        assert "x" in self.rows(adapter, changed)[0]
        assert self.rows(adapter, source) == before
        assert self.rows(adapter, second) == before

    def test_changing_the_source_leaves_the_seed(
        self, adapter: FrameworkAdapter, framework: type[ComputeFramework]
    ) -> None:
        source = self.frame(adapter, "source", _APPENDABLE)
        before = self.rows(adapter, source)
        seed = framework.seed_frame(source)
        assert seed is not None

        self.change_in_place(source, "x", list(range(len(before))))

        assert self.rows(adapter, seed) == before


class AppendColumnsSuite(_ReclaimsBuiltClasses, ComputeFrameworkSuite, suite_base=True):
    """Contract tests of _append_columns and its callers; hooks cover lazy plans, single columns and foreign data."""

    aspect = "append columns"
    needs_pinned_frame: ClassVar[bool] = False
    case_folds_names: ClassVar[bool] = False
    holds_nanoseconds: ClassVar[bool] = True
    """The backend keeps digits below the microsecond; otherwise it raises naming the column."""
    holds_aware_nanoseconds: ClassVar[bool] = True
    """The backend keeps digits below the microsecond on aware columns too; otherwise it raises naming the column."""
    holds_sub_hour_offsets: ClassVar[bool] = True
    """The backend keeps a UTC offset with minutes; otherwise it raises naming the column and zone."""
    holds_nested_aware: ClassVar[bool] = True
    """The backend keeps aware datetimes inside list and struct cells; otherwise it raises naming the column."""
    ragged_dict_is_malformed: ClassVar[bool] = False
    """The frame type cannot hold ragged columns, so a mixed dict raises a plain ValueError."""
    list_columns_only: ClassVar[bool] = False
    """The backend accepts only list columns; other containers raise a ValueError naming the column."""

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return True

    @classmethod
    def declared_temporal_limits(cls) -> dict[str, frozenset[TemporalLimit]]:
        declared = super().declared_temporal_limits()
        flags = (
            ("holds_nanoseconds", cls.holds_nanoseconds, {TemporalLimit.NANOSECOND_TIMESTAMPS}),
            ("holds_aware_nanoseconds", cls.holds_aware_nanoseconds, {TemporalLimit.NANOSECOND_TIMESTAMPS}),
            (
                "holds_sub_hour_offsets",
                cls.holds_sub_hour_offsets,
                {TemporalLimit.SUB_HOUR_OFFSETS, TemporalLimit.NON_UTC_ZONES},
            ),
            ("holds_nested_aware", cls.holds_nested_aware, {TemporalLimit.NESTED_AWARE_TIMESTAMPS}),
        )
        declared.update({name: frozenset(limits) for name, held, limits in flags if not held})
        return declared

    def single_column(self, values: list[Any]) -> Any | None:
        """Return the framework's single-column type holding ``values``; None when it has no such branch."""
        return None

    def time_values(self, adapter: FrameworkAdapter, result: Any, column: str) -> list[Any]:
        """Read a temporal column keeping nanoseconds; override where the default read drops them."""
        return self.column_values(adapter, result, column)

    def joined_frame(self, adapter: FrameworkAdapter) -> Any | None:
        """Override where the backend holds a lazy join plan; None means no separate plan."""
        return None

    def _joined(self, adapter: FrameworkAdapter) -> Any:
        joined = self.joined_frame(adapter)
        return self._appendable(adapter) if joined is None else joined

    def _single_column_or_fail(self, values: list[Any]) -> Any:
        column = self.single_column(values)
        if column is None:
            pytest.fail("implement single_column on this host or switch the test off with a Cause")
        return column

    def foreign_data(self, adapter: FrameworkAdapter) -> Any:
        """Data that is not this framework's frame type."""
        return {"a": [1, 2]}

    def _appendable(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "appendable", _APPENDABLE)

    def _single_column_keys(self, adapter: FrameworkAdapter, joined: Any) -> tuple[str, list[Any], list[str]]:
        rows = self.rows(adapter, joined)
        key = next(iter(rows[0]))
        keys = [row[key] for row in rows]
        return key, keys, [f"v{k}" for k in keys]

    def _pin(self, adapter: FrameworkAdapter, framework_instance: Any, joined: Any) -> None:
        rows = self.rows(adapter, joined)
        columns = {k: [r[k] for r in rows] for k in rows[0]}
        framework_instance.data = framework_instance._pinned_frame = framework_instance.transform(
            columns, list(columns)
        )

    def test_positional_append_needs_pinned_frame_opt_in(self, framework_instance: Any) -> None:
        assert framework_instance._positional_append_needs_pinned_frame() is self.needs_pinned_frame

    def test_positional_append_on_joined_data_keeps_key_alignment(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        joined = self._joined(adapter)
        rows = self.rows(adapter, joined)
        key = next(iter(rows[0]))
        keys = [row[key] for row in rows]
        values = [f"v{k}" for k in keys]

        if not self.needs_pinned_frame:
            result = framework_instance._append_columns(joined, {"appended": values})
            assert result is not None
            assert [(r[key], r["appended"]) for r in self.rows(adapter, result)] == list(zip(keys, values))
            return

        self._pin(adapter, framework_instance, joined)
        out = framework_instance._append_dict_to_frame(_NonRootFeatureGroup, {"appended": values})

        assert [(r[key], r["appended"]) for r in self.rows(adapter, out)] == list(zip(keys, values))

    def test_single_column_on_unpinned_joined_frame(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        joined = self._joined(adapter)
        key, keys, values = self._single_column_keys(adapter, joined)
        column = self._single_column_or_fail(values)
        framework_instance.data = joined

        if self.needs_pinned_frame:
            with pytest.raises(ValueError, match="appended"):
                framework_instance.transform(column, ["appended"])
            return

        out = framework_instance.transform(column, ["appended"])
        assert [(r[key], r["appended"]) for r in self.rows(adapter, out)] == list(zip(keys, values))

    def test_single_column_on_pinned_frame_appends_aligned(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        joined = self._joined(adapter)
        key, keys, values = self._single_column_keys(adapter, joined)
        column = self._single_column_or_fail(values)
        self._pin(adapter, framework_instance, joined)

        out = framework_instance.transform(column, ["appended"])

        assert [(r[key], r["appended"]) for r in self.rows(adapter, out)] == list(zip(keys, values))

    def test_set_data_to_other_frame_clears_pin(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        joined = self.joined_frame(adapter)
        other = object() if joined is None else joined
        framework_instance.data = framework_instance._pinned_frame = self._appendable(adapter)

        framework_instance.set_data(other)

        assert framework_instance._pinned_frame is None

    def test_dict_append_on_unpinned_joined_frame(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        joined = self._joined(adapter)
        rows = self.row_count(adapter, joined)
        framework_instance.data = joined
        result = {"new_col": list(range(rows))}

        if self.needs_pinned_frame:
            with pytest.raises(ValueError) as raised:
                framework_instance._append_dict_to_frame(_NonRootFeatureGroup, result)
            assert "_NonRootFeatureGroup" in str(raised.value)
            assert "not pinned" in str(raised.value)
            return
        out = framework_instance._append_dict_to_frame(_NonRootFeatureGroup, result)
        assert [r["new_col"] for r in self.rows(adapter, out)] == result["new_col"]

    @pytest.mark.parametrize("replaces", [False, True], ids=["declared_no_replace", "replaces_rows"])
    @pytest.mark.parametrize("kind", ["shorter", "longer", "mixed", "overlap"])
    def test_dict_of_other_row_count_needs_replaces_rows(
        self, adapter: FrameworkAdapter, framework_instance: Any, kind: str, replaces: bool
    ) -> None:
        group = _RowReplacingFeatureGroup if replaces else _NonRootFeatureGroup
        joined = self._joined(adapter)
        rows = self.row_count(adapter, joined)
        existing = next(iter(self.rows(adapter, joined)[0]))
        other = rows - 1 if kind == "shorter" else rows + 1
        dicts = {
            "shorter": {"other_col": list(range(other))},
            "longer": {"other_col": list(range(other))},
            "mixed": {"fit_col": list(range(rows)), "other_col": list(range(other))},
            "overlap": {existing: list(range(other))},
        }
        states = [True, False] if self.needs_pinned_frame else [True]
        for pinned in states:
            framework_instance.data = joined
            framework_instance._pinned_frame = joined if pinned else None
            result = dicts[kind]
            if kind == "mixed" and self.ragged_dict_is_malformed:
                with pytest.raises(ValueError):
                    framework_instance._append_dict_to_frame(group, result)
                continue
            if replaces:
                assert framework_instance._append_dict_to_frame(group, result) is result
                continue
            with pytest.raises(ValueError) as raised:
                framework_instance._append_dict_to_frame(group, result)
            message = str(raised.value)
            counts = sorted({len(values) for values in result.values()})
            for fragment in (
                "_NonRootFeatureGroup",
                f"has {rows} row(s)",
                f"{counts} row(s)",
                "replaces_rows()",
                *result,
            ):
                assert fragment in message

    @pytest.mark.parametrize("group", [_NonRootFeatureGroup, _RowReplacingFeatureGroup], ids=["no_replace", "replaces"])
    def test_dict_repeating_a_column_at_the_frame_length_replaces_the_frame(
        self, adapter: FrameworkAdapter, framework_instance: Any, group: type[_NonRootFeatureGroup]
    ) -> None:
        joined = self._joined(adapter)
        existing = next(iter(self.rows(adapter, joined)[0]))
        result = {existing: list(range(self.row_count(adapter, joined)))}
        for pinned in [True, False] if self.needs_pinned_frame else [True]:
            framework_instance.data = joined
            framework_instance._pinned_frame = joined if pinned else None
            assert framework_instance._append_dict_to_frame(group, result) is result

    def test_dict_append_on_zero_column_frame_returns_the_dict(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        framework_instance.data = adapter.zero_column_frame()
        result = {"new_col": [1, 2, 3]}

        assert framework_instance._append_dict_to_frame(_NonRootFeatureGroup, result) is result

    @pytest.mark.parametrize("group_name, appends", [("_NonRootFeatureGroup", True), ("_DataCreatorStub", False)])
    def test_dict_append_on_pinned_joined_frame(
        self, adapter: FrameworkAdapter, framework_instance: Any, group_name: str, appends: bool
    ) -> None:
        group = _NonRootFeatureGroup if appends else _data_creator_stub()
        joined = self._joined(adapter)
        rows = self.row_count(adapter, joined)
        framework_instance.data = joined
        framework_instance._pinned_frame = framework_instance.data
        values = list(range(rows))

        result = {"new_col": values}
        out = framework_instance._append_dict_to_frame(group, result)

        if not appends:
            assert out is result
            return
        assert out is not result
        assert [r["new_col"] for r in self.rows(adapter, out)] == values

    def test_append_result_is_appendable_again_with_aligned_rows(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        appendable = self._appendable(adapter)
        before = self.rows(adapter, appendable)
        xs = list(range(100, 100 + len(before)))
        ys = list(range(200, 200 + len(before)))

        first = framework_instance._append_columns(appendable, {"x": xs})
        assert first is not None
        second = framework_instance._append_columns(first, {"y": ys})

        assert second is not None
        after = self.rows(adapter, second)
        assert [(r["x"], r["y"]) for r in after] == list(zip(xs, ys))
        assert [{k: v for k, v in r.items() if k not in ("x", "y")} for r in after] == before

    def test_append_columns_keeps_existing_and_adds_new_in_order(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        appendable = self._appendable(adapter)
        before = self.rows(adapter, appendable)
        values = list(range(100, 100 + len(before)))

        result = framework_instance._append_columns(appendable, {"appended_col": values})

        assert result is not None
        after = self.rows(adapter, result)
        assert [row["appended_col"] for row in after] == values
        assert [{k: v for k, v in row.items() if k != "appended_col"} for row in after] == before
        for column, declared in _APPENDABLE.types.items():
            _assert_type(adapter, result, column, declared, appendable)

    def test_append_columns_returns_none_for_foreign_data_type(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        assert framework_instance._append_columns(self.foreign_data(adapter), {"appended_col": [1, 2]}) is None

    def test_append_columns_returns_none_on_length_mismatch(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        appendable = self._appendable(adapter)
        rows = self.row_count(adapter, appendable)

        assert framework_instance._append_columns(appendable, {"appended_col": list(range(rows + 1))}) is None

    def test_append_columns_case_differing_name(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """Case-folding frameworks refuse a name differing only in case; the others append it next to the original."""
        appendable = self._appendable(adapter)
        values = list(range(self.row_count(adapter, appendable)))

        result = framework_instance._append_columns(appendable, {"A": values})

        if self.case_folds_names:
            assert result is None
            return
        assert result is not None
        assert self.column_values(adapter, result, "A") == values
        assert self.column_values(adapter, result, "a") == self.column_values(adapter, appendable, "a")

    @IGNORE_TIMEZONE_VALUES
    @pytest.mark.parametrize("kind", ["single_zone", "sub_hour_offset"])
    def test_append_aware_column_keeps_instants_and_zone(
        self,
        adapter: FrameworkAdapter,
        framework_instance: Any,
        monkeypatch: pytest.MonkeyPatch,
        kind: str,
        ignore_timezone: str | None,
    ) -> None:
        set_ignore_timezone(monkeypatch, ignore_timezone)
        appendable = self._appendable(adapter)
        rows = self.row_count(adapter, appendable)
        start = datetime(2023, 3, 11, 12, 0, tzinfo=ZoneInfo("America/New_York"))
        if kind == "single_zone":
            values = [None if i % 2 else start + timedelta(days=i) for i in range(rows)]
        else:
            offset = timezone(timedelta(hours=5, minutes=30))
            values = [None if i % 2 else (start + timedelta(days=i)).replace(tzinfo=offset) for i in range(rows)]

        if kind == "sub_hour_offset" and not self.holds_sub_hour_offsets:
            with pytest.raises(ValueError) as raised:
                framework_instance._append_columns(appendable, {"zoned": values})
            assert "zoned" in str(raised.value)
            assert "+05:30" in str(raised.value)
            return

        result = framework_instance._append_columns(appendable, {"zoned": values})

        assert result is not None
        got = self.column_values(adapter, result, "zoned")
        assert len(got) == len(values)
        for read, want in zip(got, values):
            if want is None:
                assert read is None
                continue
            assert read == want
            assert read.utcoffset() == want.utcoffset()
            assert (read.tzinfo is None) == (want.tzinfo is None)

    @pytest.mark.parametrize("container", ["list", "tuple", "object_ndarray", "object_series"])
    @pytest.mark.parametrize(
        "kind, words",
        [
            ("naive_and_aware", ["naive", "aware"]),
            ("mixed_zones", ["America/New_York", "Asia/Kolkata"]),
            ("date_datetime", ["date"]),
            ("list_date_datetime", ["date"]),
            ("struct_naive_and_aware", ["naive", "aware"]),
            ("datetime64_day_and_date", ["date"]),
        ],
    )
    def test_append_mixed_time_column_raises(
        self, adapter: FrameworkAdapter, framework_instance: Any, kind: str, words: list[str], container: str
    ) -> None:
        appendable = self._appendable(adapter)
        start = datetime(2023, 3, 11, 12, 0)
        new_york = start.replace(tzinfo=ZoneInfo("America/New_York"))
        values: list[Any]
        if kind == "naive_and_aware":
            values = [new_york, None, start]
        elif kind == "mixed_zones":
            values = [new_york, None, start.replace(tzinfo=ZoneInfo("Asia/Kolkata"))]
        elif kind == "list_date_datetime":
            values = [[start.date()], None, [start]]
        elif kind == "struct_naive_and_aware":
            values = [{"a": start}, None, {"a": new_york}]
        elif kind == "datetime64_day_and_date":
            values = [pytest.importorskip("numpy").datetime64("2024-03-05", "D"), None, start.date()]
        else:
            values = [start.date(), None, start]
        built: Any = values
        if container == "tuple":
            built = tuple(values)
        elif container == "object_ndarray":
            built = pytest.importorskip("numpy").empty(len(values), dtype=object)
            for i, cell in enumerate(values):
                built[i] = cell
        elif container == "object_series":
            built = pytest.importorskip("pandas").Series(values, dtype=object)

        with pytest.raises(TimeValueError) as raised:
            framework_instance._append_columns(appendable, {"zoned": built})

        assert "zoned" in str(raised.value)
        for word in words:
            assert word in str(raised.value)

    @pytest.mark.parametrize("unit", ["D", "M", "Y"])
    def test_append_coarse_datetime64_column(
        self, adapter: FrameworkAdapter, framework_instance: Any, unit: str
    ) -> None:
        """Day, month and year datetime64 cells are naive wall-time datetimes."""
        np = pytest.importorskip("numpy")
        pd = pytest.importorskip("pandas")
        appendable = self._appendable(adapter)
        texts = {"D": ("2024-03-05", "2025-12-31"), "M": ("2024-03", "2025-12"), "Y": ("2024", "2025")}[unit]
        wanted = {
            "D": [datetime(2024, 3, 5), None, datetime(2025, 12, 31)],
            "M": [datetime(2024, 3, 1), None, datetime(2025, 12, 1)],
            "Y": [datetime(2024, 1, 1), None, datetime(2025, 1, 1)],
        }[unit]
        built = [np.datetime64(texts[0], unit), None, np.datetime64(texts[1], unit)]

        result = framework_instance._append_columns(appendable, {"day": built})

        assert result is not None
        got = self.time_values(adapter, result, "day")
        assert len(got) == len(wanted)
        for read, want in zip(got, wanted):
            if want is None:
                assert read is None or pd.isna(read)
                continue
            assert pd.Timestamp(read) == pd.Timestamp(want)
            assert pd.Timestamp(read).utcoffset() is None

    @IGNORE_TIMEZONE_VALUES
    @pytest.mark.parametrize(
        "kind", ["timestamp_naive", "timestamp_aware", "datetime64_cells", "whole_microsecond_cells"]
    )
    def test_append_sub_microsecond_column(
        self,
        adapter: FrameworkAdapter,
        framework_instance: Any,
        monkeypatch: pytest.MonkeyPatch,
        kind: str,
        ignore_timezone: str | None,
    ) -> None:
        set_ignore_timezone(monkeypatch, ignore_timezone)
        np = pytest.importorskip("numpy")
        pd = pytest.importorskip("pandas")
        appendable = self._appendable(adapter)
        digits = ["2024-01-01 12:00:00.123456789", "2024-06-01 00:00:00.000000001"]
        if kind == "timestamp_aware":
            wanted = [
                pd.Timestamp(digits[0], tz="America/New_York"),
                None,
                pd.Timestamp(digits[1], tz="America/New_York"),
            ]
            built: Any = list(wanted)
        elif kind == "whole_microsecond_cells":
            wanted = [pd.Timestamp("2024-01-01 12:00:00.123456"), None, pd.Timestamp("2024-06-01 00:00:00.000001")]
            built = [None if w is None else np.datetime64(w.isoformat(), "ns") for w in wanted]
        else:
            wanted = [pd.Timestamp(digits[0]), None, pd.Timestamp(digits[1])]
            built = list(wanted)
            if kind == "datetime64_cells":
                built = [None if w is None else np.datetime64(w.isoformat(), "ns") for w in wanted]

        raises = (kind != "whole_microsecond_cells" and not self.holds_nanoseconds) or (
            kind == "timestamp_aware" and not self.holds_aware_nanoseconds
        )
        if raises:
            with pytest.raises(TimeValueError) as raised:
                framework_instance._append_columns(appendable, {"ts": built})
            assert "ts" in str(raised.value)
            assert "sub-microsecond" in str(raised.value)
            return

        result = framework_instance._append_columns(appendable, {"ts": built})

        assert result is not None
        got = self.time_values(adapter, result, "ts")
        assert len(got) == len(wanted)
        for read, want in zip(got, wanted):
            if want is None:
                assert read is None or pd.isna(read)
                continue
            assert pd.Timestamp(read).value == want.value
            assert pd.Timestamp(read).utcoffset() == want.utcoffset()

    @IGNORE_TIMEZONE_VALUES
    @pytest.mark.parametrize("container", ["list", "object_series", "object_ndarray"])
    @pytest.mark.parametrize("kind", ["list_timestamp_naive", "list_timestamp_aware", "struct_timestamp_naive"])
    def test_append_nested_sub_microsecond_column(
        self,
        adapter: FrameworkAdapter,
        framework_instance: Any,
        monkeypatch: pytest.MonkeyPatch,
        kind: str,
        container: str,
        ignore_timezone: str | None,
    ) -> None:
        """Nested timestamp leaves with ns digits are held exactly where the host holds nanoseconds, else raise."""
        set_ignore_timezone(monkeypatch, ignore_timezone)
        pd = pytest.importorskip("pandas")
        appendable = self._appendable(adapter)
        zone = "America/New_York" if kind == "list_timestamp_aware" else None
        first = pd.Timestamp("2024-01-01 12:00:00.123456789", tz=zone)
        second = pd.Timestamp("2024-06-01 00:00:00.000000001", tz=zone)
        wanted: list[list[Any] | None]
        if kind == "struct_timestamp_naive":
            built: list[Any] = [{"a": first, "n": 1}, None, {"a": second, "n": 2}]
            wanted = [[first], None, [second]]
        else:
            built = [[first, second], None, [second]]
            wanted = [[first, second], None, [second]]
        cells = built
        if container == "object_series":
            built = pd.Series(cells, dtype=object)
        elif container == "object_ndarray":
            built = pytest.importorskip("numpy").empty(len(cells), dtype=object)
            for i, cell in enumerate(cells):
                built[i] = cell

        if self.list_columns_only and container != "list":
            with pytest.raises(ValueError) as rejected:
                framework_instance._append_columns(appendable, {"ts": built})
            assert "ts" in str(rejected.value)
            return

        if zone is not None and not self.holds_nested_aware:
            with pytest.raises(TimeValueError) as raised:
                framework_instance._append_columns(appendable, {"ts": built})
            assert "ts" in str(raised.value)
            assert "aware" in str(raised.value)
            return

        if not self.holds_nanoseconds or (zone is not None and not self.holds_aware_nanoseconds):
            with pytest.raises(TimeValueError) as raised:
                framework_instance._append_columns(appendable, {"ts": built})
            assert "ts" in str(raised.value)
            assert "sub-microsecond" in str(raised.value)
            return

        result = framework_instance._append_columns(appendable, {"ts": built})

        assert result is not None
        got = self.time_values(adapter, result, "ts")
        assert len(got) == len(wanted)
        for read, want in zip(got, wanted):
            if want is None:
                assert read is None or (not isinstance(read, (list, tuple, dict)) and pd.isna(read))
                continue
            leaves = _leaf_values(read, "a" if kind == "struct_timestamp_naive" else None)
            assert len(leaves) == len(want)
            for leaf, expected in zip(leaves, want):
                assert pd.Timestamp(leaf).value == expected.value
                assert pd.Timestamp(leaf).utcoffset() == expected.utcoffset()

    @pytest.mark.parametrize(
        "kind", ["day_in_list", "day_in_struct", "ns_in_list", "ns_in_struct", "day_mixed_with_datetime"]
    )
    def test_append_nested_datetime64_column(
        self, adapter: FrameworkAdapter, framework_instance: Any, kind: str
    ) -> None:
        """Nested datetime64 leaves: coarse or mixed ones are naive datetimes, nanosecond ones are held or raise."""
        np = pytest.importorskip("numpy")
        pd = pytest.importorskip("pandas")
        appendable = self._appendable(adapter)
        day, later = np.datetime64("2024-03-05", "D"), np.datetime64("2025-12-31", "D")
        nanos = [
            np.datetime64("2024-01-01T12:00:00.123456789", "ns"),
            np.datetime64("2024-06-01T00:00:00.000000001", "ns"),
        ]
        plain = datetime(2024, 3, 5, 1, 2, 3, 123456)
        built: list[Any]
        wanted: list[Any]
        if kind == "day_in_list":
            built, wanted = (
                [[day, later], None, [later]],
                [[datetime(2024, 3, 5), datetime(2025, 12, 31)], None, [datetime(2025, 12, 31)]],
            )
        elif kind == "day_in_struct":
            built = [{"a": day, "n": 1}, None, {"a": later, "n": 2}]
            wanted = [[datetime(2024, 3, 5)], None, [datetime(2025, 12, 31)]]
        elif kind == "ns_in_list":
            built, wanted = (
                [[nanos[0], nanos[1]], None, [nanos[1]]],
                [[pd.Timestamp(n) for n in nanos], None, [pd.Timestamp(nanos[1])]],
            )
        elif kind == "ns_in_struct":
            built = [{"a": nanos[0], "n": 1}, None, {"a": nanos[1], "n": 2}]
            wanted = [[pd.Timestamp(nanos[0])], None, [pd.Timestamp(nanos[1])]]
        else:
            built, wanted = [[day, plain], None, [plain]], [[datetime(2024, 3, 5), plain], None, [plain]]

        if kind.startswith("ns_") and not self.holds_nanoseconds:
            with pytest.raises(TimeValueError) as raised:
                framework_instance._append_columns(appendable, {"ts": built})
            assert "ts" in str(raised.value)
            assert "sub-microsecond" in str(raised.value)
            return

        result = framework_instance._append_columns(appendable, {"ts": built})

        assert result is not None
        got = self.time_values(adapter, result, "ts")
        assert len(got) == len(wanted)
        for read, want in zip(got, wanted):
            if want is None:
                assert read is None or (not isinstance(read, (list, tuple, dict)) and pd.isna(read))
                continue
            leaves = _leaf_values(read, "a" if kind.endswith("struct") else None)
            assert len(leaves) == len(want)
            for leaf, expected in zip(leaves, want):
                assert pd.Timestamp(leaf).value == pd.Timestamp(expected).value
                assert pd.Timestamp(leaf).utcoffset() is None
