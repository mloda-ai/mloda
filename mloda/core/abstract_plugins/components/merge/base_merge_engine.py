import dataclasses
import math
import string
from abc import ABC
from collections.abc import Sequence
from datetime import timedelta
from typing import Any, ClassVar, final

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnClassifier,
    ColumnKind,
    ColumnSemantics,
    TimeValueError,
    _REMOVED_HOOKS,
    classify,
    require_compatible,
)
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType, Link


_MAX_INT64 = 2**63 - 1
_MAX_TOLERANCE = timedelta(microseconds=_MAX_INT64)
_INSTANT_WALL = {ColumnKind.INSTANT, ColumnKind.WALL_TIME}
_PARSED_KINDS = (ColumnKind.DATE, ColumnKind.WALL_TIME, ColumnKind.INSTANT)
_ASCII_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def pick_helper_column_name(taken: set[str], prefix: str = "__mloda_rn") -> str:
    """Return the lowest ``{prefix}{n}__`` name not present in ``taken`` (ASCII case-insensitive).

    The ``prefix`` is ASCII-lowercased, so a mixed-case ``prefix`` cannot return a name
    that collides with an entry in ``taken``.
    """
    prefix_cf = prefix.translate(_ASCII_FOLD)
    taken_cf = {t.translate(_ASCII_FOLD) for t in taken}
    n = 0
    while f"{prefix_cf}{n}__" in taken_cf:
        n += 1
    return f"{prefix_cf}{n}__"


class BaseMergeEngine(ABC):
    """
    Abstract base class for merge operations.

    This class defines the structure for implementing various types of merge operations
    between two datasets, based on the specified join type. Subclasses are expected to
    implement the underscore hooks (_merge_inner, _merge_left, ...) for specific join types as needed.
    """

    column_classifier: ClassVar[ColumnClassifier | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for hook in _REMOVED_HOOKS:
            if hasattr(cls, hook):
                raise TypeError(f"{cls.__name__} defines '{hook}', which was removed; set column_classifier instead.")

    def _classify(self, data: Any, column: str) -> ColumnSemantics | None:
        return classify(type(self).column_classifier, type(self).__name__, data, column)

    def __init__(self, framework_connection: Any | None = None) -> None:
        """
        Initialize the merge engine.

        Args:
            framework_connection: Optional connection object from the compute framework.
                                Some frameworks (e.g., DuckDB, Spark) need to share their
                                connection with merge engines for data consistency.
        """
        self.framework_connection = framework_connection

    def check_import(self) -> None:
        """
        Convenience method to check if the necessary imports are available. This is important for ensuring that not
        installed modules don't break the framework.

        This gets called in the final merge.

        Example:
        if pd is None:
            raise ImportError("Pandas is not installed. To be able to use this framework, please install pandas.")
        """

    def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_inner() after its checks."""
        raise ValueError(f"JoinType inner is not yet implemented in {self.__class__.__name__}")

    def _merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_left() after its checks."""
        raise ValueError(f"JoinType left is not yet implemented in {self.__class__.__name__}")

    def _merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_right() after its checks."""
        raise ValueError(f"JoinType right is not yet implemented in {self.__class__.__name__}")

    def _merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_full_outer() after its checks."""
        raise ValueError(f"JoinType full outer is not yet implemented in {self.__class__.__name__}")

    def _merge_append(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_append() after its checks."""
        raise ValueError(f"JoinType append is not yet implemented in {self.__class__.__name__}")

    def _merge_union(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_union() after its checks."""
        raise ValueError(f"JoinType union is not yet implemented in {self.__class__.__name__}")

    @final
    def merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the join checks, then the engine's _merge_inner."""
        left_data, right_data = self._check_equi_join(left_data, right_data, left_index, right_index)
        return self._merge_inner(left_data, right_data, left_index, right_index)

    @final
    def merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the join checks, then the engine's _merge_left."""
        left_data, right_data = self._check_equi_join(left_data, right_data, left_index, right_index)
        return self._merge_left(left_data, right_data, left_index, right_index)

    @final
    def merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the join checks, then the engine's _merge_right."""
        left_data, right_data = self._check_equi_join(left_data, right_data, left_index, right_index)
        return self._merge_right(left_data, right_data, left_index, right_index)

    @final
    def merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the join checks, then the engine's _merge_full_outer."""
        left_data, right_data = self._check_equi_join(left_data, right_data, left_index, right_index)
        return self._merge_full_outer(left_data, right_data, left_index, right_index)

    @final
    def merge_append(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the import check, then the engine's _merge_append."""
        self.check_import()
        return self._merge_append(left_data, right_data, left_index, right_index)

    @final
    def merge_union(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the import check, then the engine's _merge_union."""
        self.check_import()
        return self._merge_union(left_data, right_data, left_index, right_index)

    def _check_equi_join(
        self, left_data: Any, right_data: Any, left_index: Index, right_index: Index
    ) -> tuple[Any, Any]:
        self.check_import()
        self._check_index_lengths(left_index, right_index)
        self._check_join_columns_unique(left_data, right_data, left_index, right_index)
        self._validate_equi_join_time_columns(left_data, right_data, left_index, right_index)
        pairs = list(zip(left_index.index, right_index.index))
        return self._align_pairs(left_data, right_data, pairs)

    def _align_time_keys(self, left_data: Any, right_data: Any, pairs: list[tuple[str, str]]) -> tuple[Any, Any]:
        """Cast key pairs to the left zone and the finer unit; override if the native join needs identical key types."""
        return left_data, right_data

    def _align_pairs(self, left_data: Any, right_data: Any, pairs: list[tuple[str, str]]) -> tuple[Any, Any]:
        """Keep the same-kind instant or wall-time pairs and run the engine's alignment hook once."""
        if type(self)._align_time_keys is BaseMergeEngine._align_time_keys or type(self).column_classifier is None:
            return left_data, right_data
        left_names = self.get_column_names(left_data)
        right_names = self.get_column_names(right_data)
        kept: list[tuple[str, str]] = []
        for left_col, right_col in pairs:
            if (left_names is not None and left_col not in left_names) or (
                right_names is not None and right_col not in right_names
            ):
                continue
            left_sem = self._classify(left_data, left_col)
            right_sem = self._classify(right_data, right_col)
            if left_sem is None or right_sem is None:
                continue
            if left_sem.kind is right_sem.kind and left_sem.kind in _INSTANT_WALL:
                kept.append((left_col, right_col))
        return self._align_time_keys(left_data, right_data, kept)

    def _merge_asof(
        self,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
        asof_config: AsOfJoinConfig,
    ) -> Any:
        """Engine hook, called by merge_asof() with checked input and a normalized config."""
        raise ValueError(f"JoinType asof is not yet implemented in {self.__class__.__name__}")

    @final
    def merge_asof(
        self,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
        asof_config: AsOfJoinConfig,
    ) -> Any:
        """Runs the as-of checks, then the engine's _merge_asof."""
        self.check_import()
        self._check_index_lengths(left_index, right_index)
        if type(self)._merge_asof is BaseMergeEngine._merge_asof:
            return self._merge_asof(left_data, right_data, left_index, right_index, asof_config)
        self._check_asof_columns_present(left_data, right_data, asof_config)
        self._check_join_columns_unique(left_data, right_data, left_index, right_index, asof_config)
        if type(self).column_classifier is None:
            raise TimeValueError(
                f"{type(self).__name__} has no column_classifier; as-of joins need one to check the time columns."
            )
        left_data, right_data, stashes = self._stash_asof_text(left_data, right_data, asof_config)
        left_data, right_data, asof_config = self.validate_asof_time_columns(left_data, right_data, asof_config)
        if isinstance(asof_config.tolerance, timedelta) and asof_config.tolerance > _MAX_TOLERANCE:
            # No gap the backends can express is that large.
            asof_config = dataclasses.replace(asof_config, tolerance=None)
        if self.get_column_names(left_data) is not None:
            self._validate_equi_join_time_columns(left_data, right_data, left_index, right_index)
        pairs = [(asof_config.left_time_column, asof_config.right_time_column)]
        pairs += list(zip(left_index.index, right_index.index))
        left_data, right_data = self._align_pairs(left_data, right_data, pairs)
        result = self._merge_asof(left_data, right_data, left_index, right_index, asof_config)
        return self._restore_asof_text(result, stashes) if stashes else result

    def _stash_asof_text(
        self, left_data: Any, right_data: Any, asof_config: AsOfJoinConfig
    ) -> tuple[Any, Any, dict[str, tuple[str, str]]]:
        """Copy each text time column to a helper column before coercion; returns {side: (column, helper)}."""
        stashes: dict[str, tuple[str, str]] = {}
        if not asof_config.coerce_time_columns:
            return left_data, right_data, stashes
        left_col, right_col = asof_config.left_time_column, asof_config.right_time_column
        left_names = self.get_column_names(left_data)
        right_names = self.get_column_names(right_data)
        taken = {*(left_names or ()), *(right_names or ())}
        sides = [("left", left_data, left_col, left_names)]
        if right_col != left_col and right_col not in (left_names or ()):
            sides.append(("right", right_data, right_col, right_names))
        data = {"left": left_data, "right": right_data}
        for side, side_data, column, names in sides:
            sem = self._classify(side_data, column)
            if names is None or sem is None or sem.kind is not ColumnKind.TEXT:
                continue
            helper = pick_helper_column_name(taken, "__mloda_asof_text")
            taken.add(helper)
            data[side] = self._project_columns(side_data, [*((n, n) for n in names), (helper, column)])
            stashes[side] = (column, helper)
        return data["left"], data["right"], stashes

    def _restore_asof_text(self, result: Any, stashes: dict[str, tuple[str, str]]) -> Any:
        """Put the stashed text back under the time columns' names and drop the helpers."""
        names = self.get_column_names(result)
        assert names is not None
        helpers = {helper for _, helper in stashes.values()}
        restore = {column: helper for column, helper in stashes.values()}
        return self._project_columns(result, [(n, restore.get(n, n)) for n in names if n not in helpers])

    def _project_columns(self, data: Any, columns: Sequence[tuple[str, str]]) -> Any:
        """Engine hook: the data with one column per (target, source) pair, in the given order."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _project_columns, which as-of coercion of text time columns needs."
        )

    @staticmethod
    def _check_index_lengths(left_index: Index, right_index: Index) -> None:
        if len(left_index.index) != len(right_index.index):
            raise ValueError(
                f"Left and right index lengths must match for join. "
                f"Left has {len(left_index.index)} columns {left_index.index}, "
                f"right has {len(right_index.index)} columns {right_index.index}."
            )

    def validate_asof_time_columns(
        self, left_data: Any, right_data: Any, asof_config: AsOfJoinConfig
    ) -> tuple[Any, Any, AsOfJoinConfig]:
        """Check that as-of time columns are as-of keys (coercing text if configured); returns both sides and config."""
        sides = {"left": left_data, "right": right_data}
        cols = {"left": asof_config.left_time_column, "right": asof_config.right_time_column}
        if asof_config.coerce_time_columns:
            self._coerce_asof_sides(sides, cols)
        sems: dict[str, ColumnSemantics | None] = {}
        for side in ("left", "right"):
            column = cols[side]
            sem = self._classify(sides[side], column)
            if sem is not None and not sem.is_asof_key:
                hint = " Set coerce_time_columns=True for ISO-8601 text." if sem.kind is ColumnKind.TEXT else ""
                raise TimeValueError(
                    f"As-of {side} time column '{column}' must be datetime, numeric, or timedelta, "
                    f"but is a {sem.kind.value} column; cast it before joining.{hint}"
                )
            sems[side] = sem
        left_sem, right_sem = sems["left"], sems["right"]
        known = left_sem or right_sem
        if left_sem is not None and right_sem is not None:
            if left_sem.kind != right_sem.kind and {left_sem.kind, right_sem.kind} != _INSTANT_WALL:
                raise TimeValueError(
                    f"As-of time columns '{cols['left']}' ({left_sem.kind.value}) and '{cols['right']}' "
                    f"({right_sem.kind.value}) differ in kind; cast them to the same kind before joining."
                )
            require_compatible(left_sem, right_sem, cols["left"], cols["right"])
        self._validate_asof_tolerance(known, asof_config, cols["left"], cols["right"])
        tolerance = asof_config.tolerance
        if (
            left_sem is not None
            and right_sem is not None
            and left_sem.is_integer
            and right_sem.is_integer
            and tolerance is not None
            and not isinstance(tolerance, timedelta)
        ):
            asof_config = dataclasses.replace(asof_config, tolerance=min(math.floor(tolerance), _MAX_INT64))
        return sides["left"], sides["right"], asof_config

    def _coerce_asof_sides(self, sides: dict[str, Any], cols: dict[str, str]) -> None:
        """Coerce the text sides; a side without a value then takes the other side's parsed kind."""
        for side in ("left", "right"):
            sem = self._classify(sides[side], cols[side])
            if sem is not None and sem.kind is ColumnKind.TEXT:
                sides[side] = self._coerce_asof_time_column(sides[side], cols[side])
        for side, other in (("left", "right"), ("right", "left")):
            sem = self._classify(sides[side], cols[side])
            if sem is None or sem.kind is not ColumnKind.TEXT:
                continue
            other_sem = self._classify(sides[other], cols[other])
            kind = other_sem.kind if other_sem is not None and other_sem.kind in _PARSED_KINDS else ColumnKind.WALL_TIME
            sides[side] = self._coerce_asof_time_column(sides[side], cols[side], kind)

    @staticmethod
    def _validate_asof_tolerance(
        sem: ColumnSemantics | None, asof_config: AsOfJoinConfig, left_col: str, right_col: str
    ) -> None:
        tolerance = asof_config.tolerance
        if tolerance is None or sem is None:
            return
        if sem.kind is ColumnKind.NUMBER and isinstance(tolerance, timedelta):
            raise TimeValueError(
                f"As-of time columns '{left_col}' and '{right_col}' are number columns; pass the tolerance as a "
                f"number in the columns' unit, not a timedelta."
            )
        if sem.kind is not ColumnKind.NUMBER and not isinstance(tolerance, timedelta):
            raise TimeValueError(
                f"As-of time columns '{left_col}' and '{right_col}' are {sem.kind.value} columns; "
                f"pass the tolerance as a timedelta, not a number."
            )

    def get_column_names(self, data: Any) -> list[str] | None:
        """Column names, or None when the engine cannot tell (skips the missing- and repeated-column checks)."""
        return None

    def _count_column(self, data: Any, column: str) -> int:
        """How often the data holds the column; 0 when get_column_names returns None."""
        names = self.get_column_names(data)
        return 0 if names is None else names.count(column)

    def _check_asof_columns_present(self, left_data: Any, right_data: Any, asof_config: AsOfJoinConfig) -> None:
        for side, data, column in (
            ("left", left_data, asof_config.left_time_column),
            ("right", right_data, asof_config.right_time_column),
        ):
            names = self.get_column_names(data)
            if names is not None and column not in names:
                raise ValueError(f"As-of {side} time column '{column}' is missing; available columns: {sorted(names)}")

    def _check_join_columns_unique(
        self,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
        asof_config: AsOfJoinConfig | None = None,
    ) -> None:
        """Raise when an index or as-of time column occurs more than once on its side."""
        for side, data, index, time_column in (
            ("left", left_data, left_index, asof_config.left_time_column if asof_config else None),
            ("right", right_data, right_index, asof_config.right_time_column if asof_config else None),
        ):
            columns = list(index.index) if time_column is None else [*index.index, time_column]
            for column in columns:
                if self._count_column(data, column) > 1:
                    raise ValueError(
                        f"Cannot join on column '{column}': it occurs more than once in the {side} data; "
                        f"rename or drop one. Left index: {left_index.index}, right index: {right_index.index}."
                    )

    def _coerce_asof_time_column(self, data: Any, column: str, empty_kind: ColumnKind | None = None) -> Any:
        """Parse an ISO-8601 text as-of time column into a DATE, WALL_TIME or INSTANT column.

        Engines override this; it raises TimeValueError naming the column on a cell outside the strict ISO
        profile or a mix of kinds. A column without a value stays as it is, or becomes an all-null column of
        empty_kind. The base implementation raises so engines without coercion support fail loudly.
        """
        raise ValueError(
            f"{self.__class__.__name__} does not support coerce_time_columns; "
            f"cannot coerce as-of time column '{column}'."
        )

    def _validate_equi_join_time_columns(
        self, left_data: Any, right_data: Any, left_index: Index, right_index: Index
    ) -> None:
        """Guard that aligned equi-join key pairs are timezone compatible; skipped without a column_classifier."""
        if type(self).column_classifier is None:
            return
        left_cols = list(left_index.index)
        right_cols = list(right_index.index)
        if len(left_cols) != len(right_cols):
            return
        left_names = self.get_column_names(left_data)
        right_names = self.get_column_names(right_data)
        for left_col, right_col in zip(left_cols, right_cols):
            if (left_names is not None and left_col not in left_names) or (
                right_names is not None and right_col not in right_names
            ):
                continue
            left_sem = self._classify(left_data, left_col)
            if left_sem is None or not left_sem.is_temporal:
                continue
            right_sem = self._classify(right_data, right_col)
            if right_sem is None:
                continue
            require_compatible(left_sem, right_sem, left_col, right_col)

    _PUBLIC_MERGE_METHODS: ClassVar[dict[JoinType, str]] = {
        JoinType.INNER: "merge_inner",
        JoinType.LEFT: "merge_left",
        JoinType.RIGHT: "merge_right",
        JoinType.OUTER: "merge_full_outer",
        JoinType.APPEND: "merge_append",
        JoinType.UNION: "merge_union",
        JoinType.ASOF: "merge_asof",
    }

    def _reject_overridden_public_method(self, name: str) -> None:
        for klass in type(self).__mro__:
            if klass is not BaseMergeEngine and name in vars(klass):
                checks = "as-of checks" if name == "merge_asof" else "join checks"
                raise TypeError(
                    f"{klass.__name__} overrides {name}; implement _{name} instead ({name} runs the {checks} first)."
                )

    @final
    def merge(self, left_data: Any, right_data: Any, link: Link) -> Any:
        self.check_import()

        jointype = link.jointype
        left_index = link.left_index
        right_index = link.right_index

        asof_config = link.asof_config
        if jointype == JoinType.ASOF and asof_config is None:
            raise ValueError("ASOF join requires a Link carrying an asof_config.")
        name = self._PUBLIC_MERGE_METHODS.get(jointype)
        if name is None:
            raise ValueError(f"JoinType {jointype} is not yet implemented {self.__class__.__name__}")
        self._reject_overridden_public_method(name)
        if jointype == JoinType.ASOF and asof_config is not None:
            return self.merge_asof(left_data, right_data, left_index, right_index, asof_config)
        return getattr(self, name)(left_data, right_data, left_index, right_index)
