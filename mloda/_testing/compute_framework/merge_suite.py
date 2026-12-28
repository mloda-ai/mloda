"""Conformance suites for BaseMergeEngine implementations (equi, multi-index and as-of joins), run through an adapter."""

from __future__ import annotations

import collections
import math
import re
import warnings
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypedDict

import pytest

from mloda.core.abstract_plugins.components.divergence import TemporalLimit
from mloda._testing.compute_framework.host import ComputeFrameworkSuite
from mloda._testing.compute_framework_shape import serves_asof_merge
from mloda._testing.framework_adapter import FrameworkAdapter, to_arrow_table
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, TimeValueError
from mloda.core.abstract_plugins.components.contract.time_value import parse_time_column
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinSpec, JoinType, Link
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.optional_dependency import require
from mloda.provider import FeatureGroup

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = [
    "ASOF_SCENARIOS",
    "AsofMergeEngineSuite",
    "AsofScenario",
    "JOIN_TYPE_NAMES",
    "MERGE_CONFORMANCE_SCENARIOS",
    "MergeConformanceScenario",
    "MergeEngineSuite",
    "MergeScenario",
    "PLAIN_COLUMNS",
    "PLAIN_LEFT",
    "PLAIN_RIGHT",
    "Rows",
    "SCENARIOS",
    "make_merge_link",
]

Rows = list[dict[str, Any]]


def make_merge_link(
    jointype: JoinType,
    left_index: Index,
    right_index: Index,
    asof_config: AsOfJoinConfig | None = None,
) -> Link:
    """Minimal Link carrying jointype, indexes and an optional asof_config."""
    return Link(
        jointype,
        JoinSpec(FeatureGroup, left_index),
        JoinSpec(FeatureGroup, right_index),
        asof_config=asof_config,
    )


class MergeScenario(TypedDict):
    description: str
    left: TypedTestData
    right: TypedTestData
    index: tuple[str, ...]
    expected_rows: int
    expected_columns: list[str]


class MergeConformanceScenario(TypedDict):
    description: str
    left: TypedTestData
    right: TypedTestData
    left_index: tuple[str, ...]
    right_index: tuple[str, ...]
    expected: dict[str, Rows]


class _AsofScenarioRequired(TypedDict):
    description: str
    left: TypedTestData
    right: TypedTestData
    left_index: tuple[str, ...]
    right_index: tuple[str, ...]
    left_time_column: str
    right_time_column: str
    cfg_kwargs: dict[str, Any]
    sort_columns: list[str]
    expected_rows: int
    expected_columns: list[str]
    expected_rv: list[Any]


class AsofScenario(_AsofScenarioRequired, total=False):
    """exact_columns: the result's column set must equal expected_columns, not merely contain it.

    arrow_types: column name to a pyarrow type alias (e.g. "duration[us]") that overrides the declared type.
    """

    exact_columns: bool
    arrow_types: dict[str, str]


_I = DataType.INT64
_S = DataType.STRING
_D = DataType.DOUBLE
# Instant row 1 is earlier by instant but later by text than left1 (+02:00 vs Z).
# ISO text per parsed kind: (right1, right2, left1, left2); backward matches left1 to right1 and left2 to right2.
_KIND_TEXT: dict[str, tuple[str, ...]] = {
    "date": ("2025-06-01", "2025-06-04", "2025-06-03", "2025-06-05"),
    "wall": ("2025-06-01T08:00:00", "2025-06-04T08:00:00", "2025-06-03T08:00:00", "2025-06-05T08:00:00"),
    "instant": (
        "2025-06-03T08:30:00+02:00",
        "2025-06-04T08:00:00+00:00",
        "2025-06-03T07:30:00Z",
        "2025-06-05T08:00:00Z",
    ),
}

_ONE_SIDED_LABELS: dict[tuple[str, str], tuple[str, str]] = {
    ("date", "timestamp"): ("date", "wall time"),
    ("wall", "date"): ("wall time", "date"),
    ("wall", "numeric"): ("wall time", "number"),
}

PLAIN_LEFT = TypedTestData({"idx": (_I, [1, 3]), "col1": (_S, ["a", "b"])})
PLAIN_RIGHT = TypedTestData({"idx": (_I, [1, 2]), "col2": (_S, ["x", "z"])})
PLAIN_COLUMNS = {"idx", "col1", "col2"}

SCENARIOS: dict[str, MergeScenario] = {
    "inner_basic": {
        "description": "Basic INNER join with all rows matching on 2-column index",
        "left": TypedTestData(
            {"id": (_I, [1, 2, 3]), "category": (_S, ["A", "B", "C"]), "left_value": (_I, [10, 20, 30])}
        ),
        "right": TypedTestData(
            {"id": (_I, [1, 2, 3]), "category": (_S, ["A", "B", "C"]), "right_value": (_I, [100, 200, 300])}
        ),
        "index": ("id", "category"),
        "expected_rows": 3,
        "expected_columns": ["id", "category", "left_value", "right_value"],
    },
    "left_with_unmatched": {
        "description": "LEFT join with some unmatched rows from left side",
        "left": TypedTestData(
            {"id": (_I, [1, 2, 3, 4]), "category": (_S, ["A", "B", "C", "D"]), "left_value": (_I, [10, 20, 30, 40])}
        ),
        "right": TypedTestData(
            {"id": (_I, [1, 2, 5]), "category": (_S, ["A", "B", "E"]), "right_value": (_I, [100, 200, 500])}
        ),
        "index": ("id", "category"),
        "expected_rows": 4,
        "expected_columns": ["id", "category", "left_value", "right_value"],
    },
    "outer_both_sides": {
        "description": "OUTER join with unmatched rows on both sides",
        "left": TypedTestData(
            {"id": (_I, [1, 2, 3]), "category": (_S, ["A", "B", "C"]), "left_value": (_I, [10, 20, 30])}
        ),
        "right": TypedTestData(
            {"id": (_I, [1, 4, 5]), "category": (_S, ["A", "D", "E"]), "right_value": (_I, [100, 400, 500])}
        ),
        "index": ("id", "category"),
        "expected_rows": 5,
        "expected_columns": ["id", "category", "left_value", "right_value"],
    },
    "append_basic": {
        "description": "APPEND operation concatenating all rows",
        "left": TypedTestData({"id": (_I, [1, 2]), "category": (_S, ["A", "B"]), "value": (_I, [10, 20])}),
        "right": TypedTestData({"id": (_I, [3, 4]), "category": (_S, ["C", "D"]), "value": (_I, [30, 40])}),
        "index": ("id", "category"),
        "expected_rows": 4,
        "expected_columns": ["id", "category", "value"],
    },
    "union_with_duplicates": {
        "description": "UNION operation removing exact duplicate rows",
        "left": TypedTestData({"id": (_I, [1, 2, 3]), "category": (_S, ["A", "B", "C"]), "value": (_I, [10, 20, 30])}),
        "right": TypedTestData({"id": (_I, [1, 4, 5]), "category": (_S, ["A", "D", "E"]), "value": (_I, [10, 40, 50])}),
        "index": ("id", "category"),
        "expected_rows": 5,
        "expected_columns": ["id", "category", "value"],
    },
}

JOIN_TYPE_NAMES: tuple[str, ...] = ("INNER", "LEFT", "RIGHT", "OUTER")
_PUBLIC_METHODS = {
    "INNER": "merge_inner",
    "LEFT": "merge_left",
    "RIGHT": "merge_right",
    "OUTER": "merge_full_outer",
}

MERGE_CONFORMANCE_SCENARIOS: dict[str, MergeConformanceScenario] = {
    "same_key": {
        "description": "Shared key name 'k' on both sides; left keys {1,2,3}, right keys {1,2,4}.",
        "left": TypedTestData({"k": (_I, [1, 2, 3]), "lv": (_S, ["a", "b", "c"])}),
        "right": TypedTestData({"k": (_I, [1, 2, 4]), "rv": (_S, ["x", "y", "z"])}),
        "left_index": ("k",),
        "right_index": ("k",),
        "expected": {
            "INNER": [{"k": 1, "lv": "a", "rv": "x"}, {"k": 2, "lv": "b", "rv": "y"}],
            "LEFT": [
                {"k": 1, "lv": "a", "rv": "x"},
                {"k": 2, "lv": "b", "rv": "y"},
                {"k": 3, "lv": "c", "rv": None},
            ],
            "RIGHT": [
                {"k": 1, "lv": "a", "rv": "x"},
                {"k": 2, "lv": "b", "rv": "y"},
                {"k": 4, "lv": None, "rv": "z"},
            ],
            "OUTER": [
                {"k": 1, "lv": "a", "rv": "x"},
                {"k": 2, "lv": "b", "rv": "y"},
                {"k": 3, "lv": "c", "rv": None},
                {"k": 4, "lv": None, "rv": "z"},
            ],
        },
    },
    "diff_key": {
        "description": "Differing key names 'lk' vs 'rk'; both key columns must survive in the output.",
        "left": TypedTestData({"lk": (_I, [1, 2, 3]), "lv": (_S, ["a", "b", "c"])}),
        "right": TypedTestData({"rk": (_I, [1, 2, 4]), "rv": (_S, ["x", "y", "z"])}),
        "left_index": ("lk",),
        "right_index": ("rk",),
        "expected": {
            "INNER": [
                {"lk": 1, "lv": "a", "rk": 1, "rv": "x"},
                {"lk": 2, "lv": "b", "rk": 2, "rv": "y"},
            ],
            "LEFT": [
                {"lk": 1, "lv": "a", "rk": 1, "rv": "x"},
                {"lk": 2, "lv": "b", "rk": 2, "rv": "y"},
                {"lk": 3, "lv": "c", "rk": None, "rv": None},
            ],
            "RIGHT": [
                {"lk": 1, "lv": "a", "rk": 1, "rv": "x"},
                {"lk": 2, "lv": "b", "rk": 2, "rv": "y"},
                {"lk": None, "lv": None, "rk": 4, "rv": "z"},
            ],
            "OUTER": [
                {"lk": 1, "lv": "a", "rk": 1, "rv": "x"},
                {"lk": 2, "lv": "b", "rk": 2, "rv": "y"},
                {"lk": 3, "lv": "c", "rk": None, "rv": None},
                {"lk": None, "lv": None, "rk": 4, "rv": "z"},
            ],
        },
    },
    "multi_same_key": {
        "description": "Shared key names; each comes back once, filled from the side that has the row.",
        "left": TypedTestData({"k": (_I, [1, 2, 3]), "m": (_I, [10, 20, 30]), "lv": (_S, ["a", "b", "c"])}),
        "right": TypedTestData({"k": (_I, [1, 2, 4]), "m": (_I, [10, 20, 40]), "rv": (_S, ["x", "y", "z"])}),
        "left_index": ("k", "m"),
        "right_index": ("k", "m"),
        "expected": {
            "INNER": [
                {"k": 1, "m": 10, "lv": "a", "rv": "x"},
                {"k": 2, "m": 20, "lv": "b", "rv": "y"},
            ],
            "LEFT": [
                {"k": 1, "m": 10, "lv": "a", "rv": "x"},
                {"k": 2, "m": 20, "lv": "b", "rv": "y"},
                {"k": 3, "m": 30, "lv": "c", "rv": None},
            ],
            "RIGHT": [
                {"k": 1, "m": 10, "lv": "a", "rv": "x"},
                {"k": 2, "m": 20, "lv": "b", "rv": "y"},
                {"k": 4, "m": 40, "lv": None, "rv": "z"},
            ],
            "OUTER": [
                {"k": 1, "m": 10, "lv": "a", "rv": "x"},
                {"k": 2, "m": 20, "lv": "b", "rv": "y"},
                {"k": 3, "m": 30, "lv": "c", "rv": None},
                {"k": 4, "m": 40, "lv": None, "rv": "z"},
            ],
        },
    },
    "multi_diff_key": {
        "description": "Differing key names; both sides' keys survive, null where that side has no row.",
        "left": TypedTestData({"lk1": (_I, [1, 2, 3]), "lk2": (_I, [10, 20, 30]), "lv": (_S, ["a", "b", "c"])}),
        "right": TypedTestData({"rk1": (_I, [1, 2, 4]), "rk2": (_I, [10, 20, 40]), "rv": (_S, ["x", "y", "z"])}),
        "left_index": ("lk1", "lk2"),
        "right_index": ("rk1", "rk2"),
        "expected": {
            "INNER": [
                {"lk1": 1, "lk2": 10, "lv": "a", "rk1": 1, "rk2": 10, "rv": "x"},
                {"lk1": 2, "lk2": 20, "lv": "b", "rk1": 2, "rk2": 20, "rv": "y"},
            ],
            "LEFT": [
                {"lk1": 1, "lk2": 10, "lv": "a", "rk1": 1, "rk2": 10, "rv": "x"},
                {"lk1": 2, "lk2": 20, "lv": "b", "rk1": 2, "rk2": 20, "rv": "y"},
                {"lk1": 3, "lk2": 30, "lv": "c", "rk1": None, "rk2": None, "rv": None},
            ],
            "RIGHT": [
                {"lk1": 1, "lk2": 10, "lv": "a", "rk1": 1, "rk2": 10, "rv": "x"},
                {"lk1": 2, "lk2": 20, "lv": "b", "rk1": 2, "rk2": 20, "rv": "y"},
                {"lk1": None, "lk2": None, "lv": None, "rk1": 4, "rk2": 40, "rv": "z"},
            ],
            "OUTER": [
                {"lk1": 1, "lk2": 10, "lv": "a", "rk1": 1, "rk2": 10, "rv": "x"},
                {"lk1": 2, "lk2": 20, "lv": "b", "rk1": 2, "rk2": 20, "rv": "y"},
                {"lk1": 3, "lk2": 30, "lv": "c", "rk1": None, "rk2": None, "rv": None},
                {"lk1": None, "lk2": None, "lv": None, "rk1": 4, "rk2": 40, "rv": "z"},
            ],
        },
    },
    "multi_mixed_key": {
        "description": "A shared key name 'k' beside differing names 'l2' and 'r2'.",
        "left": TypedTestData({"k": (_I, [1, 2, 3]), "l2": (_I, [10, 20, 30]), "lv": (_S, ["a", "b", "c"])}),
        "right": TypedTestData({"k": (_I, [1, 2, 4]), "r2": (_I, [10, 20, 40]), "rv": (_S, ["x", "y", "z"])}),
        "left_index": ("k", "l2"),
        "right_index": ("k", "r2"),
        "expected": {
            "INNER": [
                {"k": 1, "l2": 10, "lv": "a", "r2": 10, "rv": "x"},
                {"k": 2, "l2": 20, "lv": "b", "r2": 20, "rv": "y"},
            ],
            "LEFT": [
                {"k": 1, "l2": 10, "lv": "a", "r2": 10, "rv": "x"},
                {"k": 2, "l2": 20, "lv": "b", "r2": 20, "rv": "y"},
                {"k": 3, "l2": 30, "lv": "c", "r2": None, "rv": None},
            ],
            "RIGHT": [
                {"k": 1, "l2": 10, "lv": "a", "r2": 10, "rv": "x"},
                {"k": 2, "l2": 20, "lv": "b", "r2": 20, "rv": "y"},
                {"k": 4, "l2": None, "lv": None, "r2": 40, "rv": "z"},
            ],
            "OUTER": [
                {"k": 1, "l2": 10, "lv": "a", "r2": 10, "rv": "x"},
                {"k": 2, "l2": 20, "lv": "b", "r2": 20, "rv": "y"},
                {"k": 3, "l2": 30, "lv": "c", "r2": None, "rv": None},
                {"k": 4, "l2": None, "lv": None, "r2": 40, "rv": "z"},
            ],
        },
    },
    "multi_repeated_key": {
        "description": "A key name repeated on one side comes back once.",
        "left": TypedTestData({"k": (_I, [1, 2]), "lv": (_S, ["a", "b"])}),
        "right": TypedTestData({"k": (_I, [1, 3]), "r2": (_I, [1, 3]), "rv": (_S, ["x", "z"])}),
        "left_index": ("k", "k"),
        "right_index": ("k", "r2"),
        "expected": {
            "INNER": [{"k": 1, "lv": "a", "r2": 1, "rv": "x"}],
            "LEFT": [{"k": 2, "lv": "b", "r2": None, "rv": None}, {"k": 1, "lv": "a", "r2": 1, "rv": "x"}],
            "RIGHT": [{"k": 1, "lv": "a", "r2": 1, "rv": "x"}, {"k": 3, "lv": None, "r2": 3, "rv": "z"}],
            "OUTER": [
                {"k": 2, "lv": "b", "r2": None, "rv": None},
                {"k": 1, "lv": "a", "r2": 1, "rv": "x"},
                {"k": 3, "lv": None, "r2": 3, "rv": "z"},
            ],
        },
    },
    "multi_swapped_key": {
        "description": "(a, b) = (b, a): each name comes back once, filled from the side that has the row.",
        "left": TypedTestData({"a": (_I, [1, 2]), "b": (_I, [10, 20]), "x": (_I, [1, 2])}),
        "right": TypedTestData({"b": (_I, [2, 3]), "a": (_I, [20, 30]), "y": (_I, [2, 3])}),
        "left_index": ("a", "b"),
        "right_index": ("b", "a"),
        "expected": {
            "INNER": [{"a": 2, "b": 20, "x": 2, "y": 2}],
            "LEFT": [{"a": 1, "b": 10, "x": 1, "y": None}, {"a": 2, "b": 20, "x": 2, "y": 2}],
            "RIGHT": [{"a": 20, "b": 2, "x": 2, "y": 2}, {"a": 30, "b": 3, "x": None, "y": 3}],
            "OUTER": [
                {"a": 1, "b": 10, "x": 1, "y": None},
                {"a": 2, "b": 20, "x": 2, "y": 2},
                {"a": 30, "b": 3, "x": None, "y": 3},
            ],
        },
    },
    "multi_chained_key": {
        "description": "(a, b) = (b, c): each name comes back once, filled from the side that has the row.",
        "left": TypedTestData({"a": (_I, [1, 2]), "b": (_I, [10, 20]), "x": (_I, [1, 2])}),
        "right": TypedTestData({"b": (_I, [2, 3]), "c": (_I, [20, 30]), "y": (_I, [2, 3])}),
        "left_index": ("a", "b"),
        "right_index": ("b", "c"),
        "expected": {
            "INNER": [{"a": 2, "b": 20, "c": 20, "x": 2, "y": 2}],
            "LEFT": [{"a": 1, "b": 10, "c": None, "x": 1, "y": None}, {"a": 2, "b": 20, "c": 20, "x": 2, "y": 2}],
            "RIGHT": [{"a": 2, "b": 2, "c": 20, "x": 2, "y": 2}, {"a": None, "b": 3, "c": 30, "x": None, "y": 3}],
            "OUTER": [
                {"a": 1, "b": 10, "c": None, "x": 1, "y": None},
                {"a": 2, "b": 20, "c": 20, "x": 2, "y": 2},
                {"a": None, "b": 3, "c": 30, "x": None, "y": 3},
            ],
        },
    },
    "multi_right_key_is_left_payload": {
        "description": "A right key named like a left non-key column; a pinning engine keeps the left column.",
        "left": TypedTestData(
            {"id": (_I, [1, 2]), "id2": (_I, [10, 20]), "rk": (_I, [100, 200]), "lv": (_S, ["a", "b"])}
        ),
        "right": TypedTestData({"rk": (_I, [2, 3]), "rk2": (_I, [20, 30]), "rv": (_S, ["y", "z"])}),
        "left_index": ("id", "id2"),
        "right_index": ("rk", "rk2"),
        "expected": {
            "INNER": [{"id": 2, "id2": 20, "rk": 200, "lv": "b", "rk2": 20, "rv": "y"}],
            "LEFT": [
                {"id": 1, "id2": 10, "rk": 100, "lv": "a", "rk2": None, "rv": None},
                {"id": 2, "id2": 20, "rk": 200, "lv": "b", "rk2": 20, "rv": "y"},
            ],
            "RIGHT": [
                {"id": 2, "id2": 20, "rk": 200, "lv": "b", "rk2": 20, "rv": "y"},
                {"id": None, "id2": None, "rk": None, "lv": None, "rk2": 30, "rv": "z"},
            ],
            "OUTER": [
                {"id": 1, "id2": 10, "rk": 100, "lv": "a", "rk2": None, "rv": None},
                {"id": 2, "id2": 20, "rk": 200, "lv": "b", "rk2": 20, "rv": "y"},
                {"id": None, "id2": None, "rk": None, "lv": None, "rk2": 30, "rv": "z"},
            ],
        },
    },
}

_ASOF_LEFT = TypedTestData({"k": (_I, [1, 1, 2]), "t": (_I, [10, 20, 15]), "lv": (_I, [100, 200, 300])})
_ASOF_RIGHT_SORTED = TypedTestData({"k": (_I, [1, 1, 2, 2]), "t": (_I, [5, 18, 5, 30]), "rv": (_I, [1, 2, 3, 4])})
_ASOF_EXACT_RIGHT = TypedTestData({"k": (_I, [1, 1]), "t": (_I, [10, 5]), "rv": (_I, [99, 1])})
_ASOF_TOL_LEFT = TypedTestData({"k": (_I, [1, 1]), "t": (_I, [10, 100]), "lv": (_I, [1, 2])})
_ASOF_TOL_RIGHT = TypedTestData({"k": (_I, [1]), "t": (_I, [8]), "rv": (_I, [7])})
_ASOF_COLUMNS = ["k", "t", "lv", "rv"]

ASOF_SCENARIOS: dict[str, AsofScenario] = {
    "backward_single_key": {
        "description": "Vector A: backward, single by-key. Right rows shuffled to prove internal sorting.",
        "left": _ASOF_LEFT,
        "right": TypedTestData({"k": (_I, [2, 1, 1, 2]), "t": (_I, [30, 5, 18, 5]), "rv": (_I, [4, 1, 2, 3])}),
        "left_index": ("k",),
        "right_index": ("k",),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": "backward"},
        "sort_columns": ["k", "t"],
        "expected_rows": 3,
        "expected_columns": _ASOF_COLUMNS,
        "expected_rv": [1, 2, 3],
    },
    "forward_single_key": {
        "description": "Vector B: forward; row (k=1, t=20) has no right_time >= 20 -> null.",
        "left": _ASOF_LEFT,
        "right": _ASOF_RIGHT_SORTED,
        "left_index": ("k",),
        "right_index": ("k",),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": "forward"},
        "sort_columns": ["k", "t"],
        "expected_rows": 3,
        "expected_columns": _ASOF_COLUMNS,
        "expected_rv": [2, None, 4],
    },
    "exact_matches_true": {
        "description": "Vector C: backward + allow_exact_matches=True -> exact-time row matched (rv=99).",
        "left": TypedTestData({"k": (_I, [1]), "t": (_I, [10]), "lv": (_I, [100])}),
        "right": _ASOF_EXACT_RIGHT,
        "left_index": ("k",),
        "right_index": ("k",),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": "backward", "allow_exact_matches": True},
        "sort_columns": ["k", "t"],
        "expected_rows": 1,
        "expected_columns": _ASOF_COLUMNS,
        "expected_rv": [99],
    },
    "exact_matches_false": {
        "description": "Vector C: backward + allow_exact_matches=False -> exact excluded, prior row (rv=1).",
        "left": TypedTestData({"k": (_I, [1]), "t": (_I, [10]), "lv": (_I, [100])}),
        "right": _ASOF_EXACT_RIGHT,
        "left_index": ("k",),
        "right_index": ("k",),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": "backward", "allow_exact_matches": False},
        "sort_columns": ["k", "t"],
        "expected_rows": 1,
        "expected_columns": _ASOF_COLUMNS,
        "expected_rv": [1],
    },
    "tolerance_numeric": {
        "description": "Vector D: backward, tolerance=5 -> row t=100 gap 92 > 5 -> null.",
        "left": _ASOF_TOL_LEFT,
        "right": _ASOF_TOL_RIGHT,
        "left_index": ("k",),
        "right_index": ("k",),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": "backward", "tolerance": 5},
        "sort_columns": ["k", "t"],
        "expected_rows": 2,
        "expected_columns": _ASOF_COLUMNS,
        "expected_rv": [7, None],
    },
    "tolerance_none": {
        "description": "Vector D: backward, tolerance=None -> both rows match (rv=7, rv=7).",
        "left": _ASOF_TOL_LEFT,
        "right": _ASOF_TOL_RIGHT,
        "left_index": ("k",),
        "right_index": ("k",),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": "backward", "tolerance": None},
        "sort_columns": ["k", "t"],
        "expected_rows": 2,
        "expected_columns": _ASOF_COLUMNS,
        "expected_rv": [7, 7],
    },
    "tolerance_fraction_on_integer": {
        "description": "Two integer time columns floor a 2.5 tolerance to 2: gap 2 matches, gap 3 is null.",
        "left": TypedTestData({"k": (_I, [1, 1]), "t": (_I, [10, 11]), "lv": (_I, [1, 2])}),
        "right": _ASOF_TOL_RIGHT,
        "left_index": ("k",),
        "right_index": ("k",),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": "backward", "tolerance": 2.5},
        "sort_columns": ["k", "t"],
        "expected_rows": 2,
        "expected_columns": _ASOF_COLUMNS,
        "expected_rv": [7, None],
    },
    "tolerance_whole_float": {
        "description": "Two integer time columns accept 5.0 as 5: gap 2 matches, gap 92 is null.",
        "left": TypedTestData({"k": (_I, [1, 1]), "t": (_I, [10, 100]), "lv": (_I, [1, 2])}),
        "right": _ASOF_TOL_RIGHT,
        "left_index": ("k",),
        "right_index": ("k",),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": "backward", "tolerance": 5.0},
        "sort_columns": ["k", "t"],
        "expected_rows": 2,
        "expected_columns": _ASOF_COLUMNS,
        "expected_rv": [7, None],
    },
    "multi_by_key": {
        "description": "Vector E: multi by-key (k1, k2), backward.",
        "left": TypedTestData({"k1": (_I, [1, 1]), "k2": (_S, ["a", "b"]), "t": (_I, [10, 10]), "lv": (_I, [1, 2])}),
        "right": TypedTestData({"k1": (_I, [1, 1]), "k2": (_S, ["a", "b"]), "t": (_I, [5, 5]), "rv": (_I, [10, 20])}),
        "left_index": ("k1", "k2"),
        "right_index": ("k1", "k2"),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": "backward"},
        "sort_columns": ["k1", "k2"],
        "expected_rows": 2,
        "expected_columns": ["k1", "k2", "t", "lv", "rv"],
        "expected_rv": [10, 20],
    },
    "differing_names": {
        "description": ("Differing by-key and time-column names, backward; both by-key columns must survive."),
        "left": TypedTestData({"lk": (_I, [1, 1, 2]), "lt": (_I, [10, 20, 15]), "lv": (_I, [100, 200, 300])}),
        "right": TypedTestData({"rk": (_I, [1, 1, 2, 2]), "rt": (_I, [5, 18, 5, 30]), "rv": (_I, [1, 2, 3, 4])}),
        "left_index": ("lk",),
        "right_index": ("rk",),
        "left_time_column": "lt",
        "right_time_column": "rt",
        "cfg_kwargs": {"direction": "backward"},
        "sort_columns": ["lk", "lt"],
        "expected_rows": 3,
        "expected_columns": ["lk", "lt", "lv", "rk", "rt", "rv"],
        "expected_rv": [1, 2, 3],
        "exact_columns": True,
    },
}

_T0 = datetime(2021, 1, 1, 0, 0, 8)
_FIVE_S = timedelta(seconds=5)
_ONE_US = timedelta(microseconds=1)


def _timedelta_scenario(
    description: str,
    left_t: Any,
    right_t: Any,
    time_type: DataType,
    tolerance: timedelta,
    arrow_types: dict[str, str] | None = None,
    direction: str = "backward",
    expected_rv: list[Any] | None = None,
) -> AsofScenario:
    """Two left rows and one right row; expected_rv holds the matched right value per left row."""
    scenario: AsofScenario = {
        "description": description,
        "left": TypedTestData({"k": (_I, [1, 1]), "t": (time_type, left_t), "lv": (_I, [1, 2])}),
        "right": TypedTestData({"k": (_I, [1]), "t": (time_type, right_t), "rv": (_I, [7])}),
        "left_index": ("k",),
        "right_index": ("k",),
        "left_time_column": "t",
        "right_time_column": "t",
        "cfg_kwargs": {"direction": direction, "tolerance": tolerance},
        "sort_columns": ["k", "t"],
        "expected_rows": 2,
        "expected_columns": _ASOF_COLUMNS,
        "expected_rv": expected_rv if expected_rv is not None else [7, None],
    }
    if arrow_types:
        scenario["arrow_types"] = arrow_types
    return scenario


ASOF_SCENARIOS.update(
    {
        "timedelta_naive": _timedelta_scenario(
            "A timedelta tolerance on naive timestamps: gap 2 s matches, gap 92 s is null.",
            [_T0 + timedelta(seconds=2), _T0 + timedelta(seconds=92)],
            [_T0],
            DataType.TIMESTAMP_MICROS,
            timedelta(seconds=5),
        ),
        "timedelta_forward": _timedelta_scenario(
            "A timedelta tolerance, forward: next right row 92 s ahead is null, 2 s ahead matches.",
            [_T0 - timedelta(seconds=92), _T0 - timedelta(seconds=2)],
            [_T0],
            DataType.TIMESTAMP_MICROS,
            timedelta(seconds=5),
            direction="forward",
            expected_rv=[None, 7],
        ),
        "timedelta_aware": _timedelta_scenario(
            "A timedelta tolerance on UTC timestamps: gap 2 s matches, gap 92 s is null.",
            [(_T0 + timedelta(seconds=2)).replace(tzinfo=UTC), (_T0 + timedelta(seconds=92)).replace(tzinfo=UTC)],
            [_T0.replace(tzinfo=UTC)],
            DataType.TIMESTAMP_MICROS_TZ,
            timedelta(seconds=5),
        ),
        "timedelta_date": _timedelta_scenario(
            "A timedelta tolerance on dates: gap 2 days matches, gap 92 days is null.",
            [date(2025, 6, 10), date(2025, 9, 8)],
            [date(2025, 6, 8)],
            DataType.DATE,
            timedelta(days=5),
        ),
        "timedelta_duration": _timedelta_scenario(
            "A timedelta tolerance on durations (microseconds): gap 2 s matches, gap 92 s is null.",
            [10_000_000, 100_000_000],
            [8_000_000],
            DataType.INT64,
            timedelta(seconds=5),
            {"t": "duration[us]"},
        ),
        "timedelta_boundary_naive": _timedelta_scenario(
            "Naive timestamps: a gap equal to the tolerance matches, 1 us past it is null.",
            [_T0 + _FIVE_S, _T0 + _FIVE_S + _ONE_US],
            [_T0],
            DataType.TIMESTAMP_MICROS,
            _FIVE_S,
        ),
        "timedelta_boundary_aware": _timedelta_scenario(
            "UTC timestamps: a gap equal to the tolerance matches, 1 us past it is null.",
            [(_T0 + _FIVE_S).replace(tzinfo=UTC), (_T0 + _FIVE_S + _ONE_US).replace(tzinfo=UTC)],
            [_T0.replace(tzinfo=UTC)],
            DataType.TIMESTAMP_MICROS_TZ,
            _FIVE_S,
        ),
        "timedelta_boundary_forward": _timedelta_scenario(
            "Forward naive timestamps: a gap equal to the tolerance matches, 1 us past it is null.",
            [_T0 - _FIVE_S - _ONE_US, _T0 - _FIVE_S],
            [_T0],
            DataType.TIMESTAMP_MICROS,
            _FIVE_S,
            direction="forward",
            expected_rv=[None, 7],
        ),
        "timedelta_boundary_date": _timedelta_scenario(
            "Dates: a gap equal to the tolerance matches, 1 day past it is null.",
            [date(2025, 6, 13), date(2025, 6, 14)],
            [date(2025, 6, 8)],
            DataType.DATE,
            timedelta(days=5),
        ),
        "timedelta_max_backward": _timedelta_scenario(
            "timedelta.max on timestamps is no limit, backward: both left rows match.",
            [_T0 + timedelta(seconds=2), _T0 + timedelta(seconds=92)],
            [_T0],
            DataType.TIMESTAMP_MICROS,
            timedelta.max,
            expected_rv=[7, 7],
        ),
        "timedelta_max_backward_ns": _timedelta_scenario(
            "timedelta.max on nanosecond timestamps is no limit, backward: both left rows match.",
            [_T0 + timedelta(seconds=2), _T0 + timedelta(seconds=92)],
            [_T0],
            DataType.TIMESTAMP_MICROS,
            timedelta.max,
            {"t": "timestamp[ns]"},
            expected_rv=[7, 7],
        ),
        "timedelta_max_forward": _timedelta_scenario(
            "timedelta.max on timestamps is no limit, forward: both left rows match.",
            [_T0 - timedelta(seconds=92), _T0 - timedelta(seconds=2)],
            [_T0],
            DataType.TIMESTAMP_MICROS,
            timedelta.max,
            direction="forward",
            expected_rv=[7, 7],
        ),
        "timedelta_max_date": _timedelta_scenario(
            "timedelta.max on dates is no limit: both left rows match.",
            [date(2025, 6, 10), date(2025, 9, 8)],
            [date(2025, 6, 8)],
            DataType.DATE,
            timedelta.max,
            expected_rv=[7, 7],
        ),
        "timedelta_max_date_forward": _timedelta_scenario(
            "timedelta.max on dates, forward: both left rows match the later right row.",
            [date(2025, 6, 8), date(2025, 6, 9)],
            [date(2025, 9, 8)],
            DataType.DATE,
            timedelta.max,
            direction="forward",
            expected_rv=[7, 7],
        ),
    }
)


def _norm(value: Any) -> Any:
    """None stays None; float NaN collapses to None so nullable-int widening never matters (numeric/string data only)."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


_Spec = tuple[str, str | None] | str | None
_US = ("us", "UTC")
_T8 = datetime(2025, 6, 1, 8, tzinfo=UTC)
_REPEATED_FIRST = datetime(2025, 10, 26, 0, 30, tzinfo=UTC)
_REPEATED_SECOND = datetime(2025, 10, 26, 1, 30, tzinfo=UTC)
_WRAPPED_2500_NS = 16725225600 * 10**9 - 2**64


def _arrow_table(columns: dict[str, tuple[_Spec, list[Any]]]) -> pa.Table:
    """A table from (spec, values) per column: spec is (unit, tz) for a timestamp, "date", or None to infer."""
    pa = require("pyarrow", "building cross-zone and cross-unit test tables")
    arrays = {}
    for name, (spec, values) in columns.items():
        if spec is None:
            arrays[name] = pa.array(values)
        elif spec == "date":
            arrays[name] = pa.array(values, pa.date32())
        else:
            arrow_type = pa.timestamp(spec[0], tz=spec[1])
            ints = bool(values) and all(isinstance(v, int) for v in values)
            arrays[name] = pa.array(values, pa.int64()).cast(arrow_type) if ints else pa.array(values, arrow_type)
    return pa.table(arrays)


def _matched(rows: Rows) -> Rows:
    return [row for row in rows if _norm(row["lv"]) is not None and _norm(row["rv"]) is not None]


_EQUI_INSTANT_CASES: list[tuple[str, _Spec, _Spec, datetime, datetime, bool]] = [
    ("join_utc_berlin", _US, ("us", "Europe/Berlin"), _T8, _T8, True),
    ("join_utc_plus2", _US, ("us", "+02:00"), _T8, _T8, True),
    ("join_utc_etc_utc", _US, ("us", "Etc/UTC"), _T8, _T8, True),
    ("join_us_ms", _US, ("ms", "UTC"), _T8, _T8, True),
    ("join_us_ns_aware", _US, ("ns", "UTC"), _T8, _T8, True),
    ("join_us_ns_naive", ("us", None), ("ns", None), _T8.replace(tzinfo=None), _T8.replace(tzinfo=None), True),
    ("join_same_aware", _US, _US, _T8, _T8, True),
    ("join_same_naive", ("us", None), ("us", None), _T8.replace(tzinfo=None), _T8.replace(tzinfo=None), True),
    ("join_differing_key_names", _US, ("ms", "Europe/Berlin"), _T8, _T8, True),
    (
        "join_dst_repeated_hour",
        ("us", "Europe/Berlin"),
        ("us", "Europe/Berlin"),
        _REPEATED_FIRST,
        _REPEATED_SECOND,
        False,
    ),
    ("join_dst_utc_vs_berlin", _US, ("us", "Europe/Berlin"), _REPEATED_FIRST, _REPEATED_FIRST, True),
]
_EQUI_SHAPE_CASES = ["join_multi_key", "join_null_key"]
_EQUI_CASE_IDS = (
    frozenset(c[0] for c in _EQUI_INSTANT_CASES)
    | frozenset(_EQUI_SHAPE_CASES)
    | {"join_multi_key_plain", "join_overflow"}
)


_HOUR = timedelta(hours=1)
_BERLIN_US = ("us", "Europe/Berlin")
_AsofZoneCase = tuple[
    str, _Spec, _Spec, bool, Literal["backward", "forward"], timedelta | None, Any, list[Any], int | None
]
_ASOF_AROUND_8 = [_T8 - _HOUR, _T8 + _HOUR]
_ASOF_DST_RIGHT = [_REPEATED_FIRST, _REPEATED_SECOND]
_NAIVE_US = ("us", None)
_T8_NAIVE = _T8.replace(tzinfo=None)
_ASOF_AROUND_8_NAIVE = [_T8_NAIVE - _HOUR, _T8_NAIVE + _HOUR]
_ASOF_ZONE_CASES: list[_AsofZoneCase] = [
    ("asof_utc_berlin", _US, _BERLIN_US, False, "backward", None, _T8, _ASOF_AROUND_8, 8),
    ("asof_us_ms", _US, ("ms", "UTC"), False, "backward", None, _T8, _ASOF_AROUND_8, 8),
    ("asof_us_ns_aware", _US, ("ns", "UTC"), False, "backward", None, _T8, _ASOF_AROUND_8, 8),
    ("asof_us_ns_naive", _NAIVE_US, ("ns", None), False, "backward", None, _T8_NAIVE, _ASOF_AROUND_8_NAIVE, 8),
    ("asof_us_ms_naive", _NAIVE_US, ("ms", None), False, "backward", None, _T8_NAIVE, _ASOF_AROUND_8_NAIVE, 8),
    ("asof_by_key_zones", None, None, True, "backward", None, 10, [5, 15], 8),
    (
        "asof_dst_backward",
        _BERLIN_US,
        _BERLIN_US,
        False,
        "backward",
        None,
        _REPEATED_FIRST + timedelta(minutes=30),
        _ASOF_DST_RIGHT,
        8,
    ),
    (
        "asof_dst_forward",
        _BERLIN_US,
        _BERLIN_US,
        False,
        "forward",
        None,
        _REPEATED_FIRST + timedelta(minutes=30),
        _ASOF_DST_RIGHT,
        9,
    ),
    (
        "asof_dst_tolerance_45",
        _BERLIN_US,
        _BERLIN_US,
        False,
        "backward",
        timedelta(minutes=45),
        _REPEATED_FIRST + timedelta(minutes=30),
        _ASOF_DST_RIGHT,
        8,
    ),
    (
        "asof_dst_tolerance_20",
        _BERLIN_US,
        _BERLIN_US,
        False,
        "backward",
        timedelta(minutes=20),
        _REPEATED_FIRST + timedelta(minutes=30),
        _ASOF_DST_RIGHT,
        None,
    ),
    (
        "asof_dst_tolerance_30",
        _BERLIN_US,
        _BERLIN_US,
        False,
        "backward",
        timedelta(minutes=30),
        _REPEATED_FIRST + timedelta(minutes=30),
        _ASOF_DST_RIGHT,
        8,
    ),
    ("asof_utc_berlin_tolerance_inside", _US, _BERLIN_US, False, "backward", 2 * _HOUR, _T8, _ASOF_AROUND_8, 8),
    ("asof_utc_berlin_tolerance_at", _US, _BERLIN_US, False, "backward", _HOUR, _T8, _ASOF_AROUND_8, 8),
    (
        "asof_utc_berlin_tolerance_outside",
        _US,
        _BERLIN_US,
        False,
        "backward",
        _HOUR - _ONE_US,
        _T8,
        _ASOF_AROUND_8,
        None,
    ),
]
_ASOF_CASE_IDS = frozenset(c[0] for c in _ASOF_ZONE_CASES) | {"asof_untyped_timestamp"}


def _multiset(rows: Rows) -> collections.Counter[frozenset[tuple[str, Any]]]:
    """Order- and column-order-independent, null-normalized bag of rows (1 == 1.0)."""
    return collections.Counter(frozenset((col, _norm(val)) for col, val in row.items()) for row in rows)


def _has_null(rows: Rows, column: str) -> bool:
    return any(_norm(row.get(column)) is None for row in rows)


def _without_rows(data: TypedTestData) -> TypedTestData:
    """The same typed schema with no rows."""
    return TypedTestData({name: (data_type, []) for name, data_type in data.types.items()})


def _data_rows(data: TypedTestData) -> Rows:
    columns = data.to_python_dict()
    return [dict(zip(columns, values)) for values in zip(*columns.values())]


class MergeEngineSuite(ComputeFrameworkSuite, suite_base=True):
    """Contract tests of the host's merge engine."""

    aspect = "merge"
    case_ids = _EQUI_CASE_IDS
    pins_shared_keys: ClassVar[bool] = False
    """True compares a shared name used as a key: inner and left keep the left value, a left non-key column is always
    kept, and a key on both sides takes the right value in a right join and in an outer join's right-only rows."""
    temporal_case_limits = {
        "join_differing_key_names": frozenset({TemporalLimit.NON_UTC_ZONES, TemporalLimit.TIMESTAMP_UNITS}),
        "join_dst_repeated_hour": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "join_dst_utc_vs_berlin": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "join_overflow": frozenset({TemporalLimit.NANOSECOND_RANGE, TemporalLimit.NANOSECOND_TIMESTAMPS}),
        "join_same_aware": frozenset({TemporalLimit.TIMESTAMP_UNITS}),
        "join_same_naive": frozenset({TemporalLimit.TIMESTAMP_UNITS}),
        "join_us_ms": frozenset({TemporalLimit.TIMESTAMP_UNITS}),
        "join_us_ns_aware": frozenset({TemporalLimit.NANOSECOND_TIMESTAMPS}),
        "join_us_ns_naive": frozenset({TemporalLimit.NANOSECOND_TIMESTAMPS}),
        "join_utc_berlin": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "join_utc_etc_utc": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "join_utc_plus2": frozenset({TemporalLimit.NON_UTC_ZONES}),
    }

    @classmethod
    def alignment_overflow_error_types(cls) -> tuple[type[BaseException], ...]:
        """Exception types raised when aligning a key to a finer unit overflows; engines that never align may not raise."""
        return (TimeValueError,)

    @pytest.fixture
    def merge_engine(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> Any:
        return framework.merge_engine()(adapter.connection)

    def _plain(self, adapter: FrameworkAdapter, merge_engine: Any, join_type: JoinType, expected_rows: int) -> None:
        index = Index(("idx",))
        left = self.frame(adapter, "plain_left", PLAIN_LEFT)
        right = self.frame(adapter, "plain_right", PLAIN_RIGHT)
        rows = self.rows(adapter, merge_engine.merge(left, right, make_merge_link(join_type, index, index)))
        assert len(rows) == expected_rows, f"Expected {expected_rows} rows, got {len(rows)}"
        assert set(rows[0]) == PLAIN_COLUMNS, f"Unexpected columns {sorted(rows[0])}"

    def test_merge_inner(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        self._plain(adapter, merge_engine, JoinType.INNER, 1)

    def test_merge_left(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        self._plain(adapter, merge_engine, JoinType.LEFT, 2)

    def test_merge_right(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        self._plain(adapter, merge_engine, JoinType.RIGHT, 2)

    def test_merge_full_outer(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        self._plain(adapter, merge_engine, JoinType.OUTER, 3)

    def test_merge_append(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        self._plain(adapter, merge_engine, JoinType.APPEND, 4)

    def test_merge_union(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        self._plain(adapter, merge_engine, JoinType.UNION, 4)

    def _run_merge_test(
        self,
        adapter: FrameworkAdapter,
        merge_engine: Any,
        scenario_key: str,
        merge_method: str,
        additional_assertions: Callable[[Rows, MergeScenario], None],
    ) -> None:
        scenario = SCENARIOS[scenario_key]
        left = self.frame(adapter, f"{scenario_key}_left", scenario["left"])
        right = self.frame(adapter, f"{scenario_key}_right", scenario["right"])
        index = Index(scenario["index"])

        rows = self.rows(adapter, getattr(merge_engine, merge_method)(left, right, index, index))

        expected = scenario["expected_rows"]
        assert len(rows) == expected, f"Expected {expected} rows, got {len(rows)}"
        actual_columns = set(rows[0]) if rows else set()
        for col in scenario["expected_columns"]:
            assert col in actual_columns, f"Expected column '{col}' not found in result. Available: {actual_columns}"
        additional_assertions(rows, scenario)

    def test_merge_inner_with_multi_index(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        def checks(rows: Rows, scenario: MergeScenario) -> None:
            for row in rows:
                assert row.get("left_value") is not None, "INNER join should not have null left values"
                assert row.get("right_value") is not None, "INNER join should not have null right values"

        self._run_merge_test(adapter, merge_engine, "inner_basic", "merge_inner", checks)

    def test_merge_left_with_multi_index(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        def checks(rows: Rows, scenario: MergeScenario) -> None:
            for row in rows:
                assert row.get("left_value") is not None, "LEFT join should have all left values"
            assert _has_null(rows, "right_value"), "LEFT join should have some null right values"

        self._run_merge_test(adapter, merge_engine, "left_with_unmatched", "merge_left", checks)

    def test_merge_full_outer_with_multi_index(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        def checks(rows: Rows, scenario: MergeScenario) -> None:
            assert _has_null(rows, "left_value"), "OUTER join should have some null left values"
            assert _has_null(rows, "right_value"), "OUTER join should have some null right values"

        self._run_merge_test(adapter, merge_engine, "outer_both_sides", "merge_full_outer", checks)

    def test_merge_append_with_multi_index(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        def checks(rows: Rows, scenario: MergeScenario) -> None:
            for row in rows:
                assert row.get("value") is not None, "APPEND should not have null values"

        self._run_merge_test(adapter, merge_engine, "append_basic", "merge_append", checks)

    def test_merge_union_with_multi_index(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        def checks(rows: Rows, scenario: MergeScenario) -> None:
            for row in rows:
                assert row.get("value") is not None, "UNION should not have null values"
            total = scenario["left"].row_count + scenario["right"].row_count
            assert len(rows) < total, "UNION should remove duplicates"

        self._run_merge_test(adapter, merge_engine, "union_with_duplicates", "merge_union", checks)

    def test_merge_union_keeps_distinct_instants(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """UNION dedups by instant: the repeated hour keeps both rows, a same-instant duplicate collapses."""
        berlin = ("us", "Europe/Berlin")
        left = adapter.from_arrow(_arrow_table({"ts": (berlin, [_REPEATED_FIRST]), "v": (None, [1])}))
        right = adapter.from_arrow(
            _arrow_table({"ts": (berlin, [_REPEATED_SECOND, _REPEATED_FIRST]), "v": (None, [1, 1])})
        )
        index = Index(("ts",))

        rows = self.rows(adapter, merge_engine.merge(left, right, make_merge_link(JoinType.UNION, index, index)))

        assert len(rows) == 2
        assert sorted(row["ts"].astimezone(UTC) for row in rows) == [_REPEATED_FIRST, _REPEATED_SECOND]
        assert {row["ts"].utcoffset() for row in rows} == {timedelta(hours=2), timedelta(hours=1)}

    @pytest.mark.parametrize("repeated_side", ["left", "right"])
    def test_repeated_join_key_raises(self, adapter: FrameworkAdapter, merge_engine: Any, repeated_side: str) -> None:
        """A join key that one side holds twice is rejected, naming the column, side and both indexes."""
        repeated = self.duplicate_column_frame(adapter, DataType.INT64, DataType.INT64)
        other = self.frame(adapter, "repeated_key_other", TypedTestData({"b": (_I, [1])}))
        sides = [(repeated, Index(("a",))), (other, Index(("b",)))]
        (left, left_index), (right, right_index) = sides if repeated_side == "left" else sides[::-1]

        with pytest.raises(ValueError) as excinfo:
            merge_engine.merge(left, right, make_merge_link(JoinType.INNER, left_index, right_index))

        assert str(excinfo.value) == (
            f"Cannot join on column 'a': it occurs more than once in the {repeated_side} data; "
            f"rename or drop one. Left index: {left_index.index}, right index: {right_index.index}."
        )

    @pytest.mark.parametrize("entry", ["merge", "direct"])
    @pytest.mark.parametrize("join_name", JOIN_TYPE_NAMES)
    def test_mismatched_index_lengths_raises(
        self, adapter: FrameworkAdapter, merge_engine: Any, join_name: str, entry: str
    ) -> None:
        left = self.frame(adapter, "mismatch_left", TypedTestData({"a": (_I, [1]), "b": (_I, [2]), "val": (_I, [10])}))
        right = self.frame(adapter, "mismatch_right", TypedTestData({"x": (_I, [1]), "val": (_I, [20])}))
        left_index, right_index = Index(("a", "b")), Index(("x",))

        with pytest.raises(ValueError, match="Left and right index lengths must match for join"):
            if entry == "merge":
                merge_engine.merge(left, right, make_merge_link(JoinType[join_name], left_index, right_index))
            else:
                getattr(merge_engine, _PUBLIC_METHODS[join_name])(left, right, left_index, right_index)

    @pytest.mark.parametrize("entry", ["merge", "direct"])
    @pytest.mark.parametrize("join_name", JOIN_TYPE_NAMES)
    def test_equi_join_timezone_mismatch_raises(
        self, adapter: FrameworkAdapter, merge_engine: Any, join_name: str, entry: str
    ) -> None:
        moment = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
        left = self.frame(
            adapter, "tz_aware_left", TypedTestData({"ts": (DataType.TIMESTAMP_MICROS_TZ, [moment]), "lv": (_I, [1])})
        )
        right = self.frame(
            adapter,
            "tz_naive_right",
            TypedTestData({"ts": (DataType.TIMESTAMP_MICROS, [moment.replace(tzinfo=None)]), "rv": (_I, [2])}),
        )
        index = Index(("ts",))

        with pytest.raises(TimeValueError, match=r"(?i)time[ -]?zone"):
            if entry == "merge":
                merge_engine.merge(left, right, make_merge_link(JoinType[join_name], index, index))
            else:
                getattr(merge_engine, _PUBLIC_METHODS[join_name])(left, right, index, index)

    @pytest.mark.parametrize("join_name", JOIN_TYPE_NAMES)
    @pytest.mark.parametrize(
        ("case_id", "left_spec", "right_spec", "left_value", "right_value", "matches"),
        _EQUI_INSTANT_CASES,
        ids=[c[0] for c in _EQUI_INSTANT_CASES],
    )
    def test_equi_join_matches_by_instant(
        self,
        adapter: FrameworkAdapter,
        merge_engine: Any,
        case_id: str,
        left_spec: _Spec,
        right_spec: _Spec,
        left_value: datetime,
        right_value: datetime,
        matches: bool,
        join_name: str,
    ) -> None:
        """Timestamp keys of differing zone or unit match when they are the same instant, for every join type."""
        left_key, right_key = ("ts_l", "ts_r") if case_id == "join_differing_key_names" else ("ts", "ts")

        def run_declared_join() -> list[dict[str, Any]]:
            left = adapter.from_arrow(_arrow_table({left_key: (left_spec, [left_value]), "lv": (None, [1])}))
            right = adapter.from_arrow(_arrow_table({right_key: (right_spec, [right_value]), "rv": (None, [2])}))
            link = make_merge_link(JoinType[join_name], Index((left_key,)), Index((right_key,)))
            return self.rows(adapter, merge_engine.merge(left, right, link))

        if self.is_unsupported(case_id):
            with self.declared_error(case_id):
                run_declared_join()
            return
        rows = run_declared_join()

        expected_rows = 1 if matches else {"INNER": 0, "LEFT": 1, "RIGHT": 1, "OUTER": 2}[join_name]
        assert len(rows) == expected_rows, rows
        assert [(row["lv"], row["rv"]) for row in _matched(rows)] == ([(1, 2)] if matches else [])

    @pytest.mark.parametrize("case_id", _EQUI_SHAPE_CASES)
    def test_equi_join_aligned_key_with_other_keys_or_nulls(
        self, adapter: FrameworkAdapter, merge_engine: Any, case_id: str
    ) -> None:
        """A temporal key of differing zones joins beside an int key; a null in it matches nothing and does not raise."""
        berlin = ("us", "Europe/Berlin")
        if case_id == "join_multi_key":
            left_cols: dict[str, tuple[_Spec, list[Any]]] = {
                "ts": (_US, [_T8, _T8]),
                "id": (None, [1, 2]),
                "lv": (None, [10, 20]),
            }
            right_cols: dict[str, tuple[_Spec, list[Any]]] = {
                "ts": (berlin, [_T8, _T8]),
                "id": (None, [2, 3]),
                "rv": (None, [7, 8]),
            }
            index, expected = Index(("ts", "id")), [(20, 7)]
        else:
            left_cols = {"ts": (_US, [None, _T8]), "lv": (None, [1, 2])}
            right_cols = {"ts": (berlin, [_T8]), "rv": (None, [9])}
            index, expected = Index(("ts",)), [(2, 9)]

        def run_declared_join() -> list[dict[str, Any]]:
            left, right = adapter.from_arrow(_arrow_table(left_cols)), adapter.from_arrow(_arrow_table(right_cols))
            return self.rows(adapter, merge_engine.merge(left, right, make_merge_link(JoinType.INNER, index, index)))

        if self.is_unsupported(case_id):
            with self.declared_error(case_id):
                run_declared_join()
            return
        rows = run_declared_join()

        assert [(row["lv"], row["rv"]) for row in rows] == expected

    @pytest.mark.parametrize("entry", ["merge", "direct"])
    @pytest.mark.parametrize("join_name", JOIN_TYPE_NAMES)
    def test_equi_join_date_vs_timestamp_raises(
        self, adapter: FrameworkAdapter, merge_engine: Any, join_name: str, entry: str
    ) -> None:
        """A date key against a naive timestamp key raises instead of matching midnight."""
        left = adapter.from_arrow(_arrow_table({"ts": ("date", [date(2025, 6, 1)]), "lv": (None, [1])}))
        right = adapter.from_arrow(_arrow_table({"ts": (("us", None), [datetime(2025, 6, 1)]), "rv": (None, [2])}))
        index = Index(("ts",))

        with pytest.raises(TimeValueError, match="date with a timestamp"):
            if entry == "merge":
                merge_engine.merge(left, right, make_merge_link(JoinType[join_name], index, index))
            else:
                getattr(merge_engine, _PUBLIC_METHODS[join_name])(left, right, index, index)

    def test_equi_join_alignment_overflow_never_wraps(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Widening a us key at year 2500 to ns keeps the left key; a declared case raises the host's error."""
        naive_us, naive_ns = ("us", None), ("ns", None)
        index = Index(("ts",))

        def merge() -> Any:
            left = adapter.from_arrow(_arrow_table({"ts": (naive_us, [datetime(2500, 1, 1)]), "lv": (None, [1])}))
            right = adapter.from_arrow(_arrow_table({"ts": (naive_ns, [_WRAPPED_2500_NS]), "rv": (None, [2])}))
            return merge_engine.merge(left, right, make_merge_link(JoinType.LEFT, index, index))

        if self.is_unsupported("join_overflow"):
            with pytest.raises(self.alignment_overflow_error_types()):
                self.rows(adapter, merge())
            return
        rows = self.rows(adapter, merge())
        assert len(rows) == 1, rows
        assert _norm(rows[0]["ts"]) == datetime(2500, 1, 1), f"the left key was lost or wrapped: {rows}"
        assert _norm(rows[0].get("rv")) is None, f"the ns wrap-around matched the year 2500 key: {rows}"

    @staticmethod
    def _assert_column_names(names: list[str], compared: set[str], ignored: set[str], label: str) -> None:
        """Each compared name exactly once; every other name is an ignored one, prefixed or suffixed, and none is lost."""
        assert sorted(name for name in names if name in compared) == sorted(compared), f"{label} columns: {names}"
        others = [name for name in names if name not in compared]
        for name in others:
            assert any(name.startswith(i) or name.endswith(i) for i in ignored), f"{label} extra column: {names}"
        for i in ignored:
            assert any(name.startswith(i) or name.endswith(i) for name in others), f"{label} lost '{i}': {names}"

    @pytest.mark.parametrize("scenario_key", list(MERGE_CONFORMANCE_SCENARIOS))
    @pytest.mark.parametrize("join_name", JOIN_TYPE_NAMES)
    def test_merge_conformance(
        self, adapter: FrameworkAdapter, merge_engine: Any, scenario_key: str, join_name: str
    ) -> None:
        """Equi-joins give one canonical result, compared as a null-normalized bag."""
        scenario = MERGE_CONFORMANCE_SCENARIOS[scenario_key]
        left = self.frame(adapter, f"{scenario_key}_left", scenario["left"])
        right = self.frame(adapter, f"{scenario_key}_right", scenario["right"])
        link = make_merge_link(JoinType[join_name], Index(scenario["left_index"]), Index(scenario["right_index"]))

        left_names, right_names = set(scenario["left"].types), set(scenario["right"].types)
        same_name_keys = {lk for lk, rk in zip(scenario["left_index"], scenario["right_index"]) if lk == rk}
        contested = (left_names & right_names) - same_name_keys
        columns = left_names | right_names
        compared = columns if self.pins_shared_keys else columns - contested

        def read(result: Any) -> Rows:
            names = adapter.column_names(result)
            if len(names) == len(set(names)):
                return [{n: v for n, v in row.items() if n in compared} for row in self.rows(adapter, result)]
            # Per column only for a repeated name: a lazy engine may reorder rows between reads.
            values = [self.column_values(adapter, result, name) for name in compared]
            return [dict(zip(compared, row)) for row in zip(*values, strict=True)]

        if len(scenario["left_index"]) > 1 and self.is_unsupported("join_multi_key_plain"):
            with self.declared_error("join_multi_key_plain"):
                read(merge_engine.merge(left, right, link))
            return
        result = merge_engine.merge(left, right, link)

        label = f"Merge conformance [{scenario_key} / {join_name}]"
        self._assert_column_names(adapter.column_names(result), compared, columns - compared, label)
        actual = read(result)
        expected = [{n: v for n, v in row.items() if n in compared} for row in scenario["expected"][join_name]]
        assert _multiset(actual) == _multiset(expected), f"{label}:\n  expected={expected}\n  actual={actual}"

    @pytest.mark.parametrize("empty_side", ["left", "right", "both"])
    @pytest.mark.parametrize("scenario_key", ["same_key", "diff_key", "multi_diff_key"])
    @pytest.mark.parametrize("join_name", JOIN_TYPE_NAMES)
    def test_join_with_empty_side_returns_both_sides_columns(
        self, adapter: FrameworkAdapter, merge_engine: Any, join_name: str, scenario_key: str, empty_side: str
    ) -> None:
        """A side with a schema and no rows keeps its columns; kept rows of the other side get nulls in them."""
        self._join_with_empty_side(adapter, merge_engine, join_name, scenario_key, empty_side, untyped=False)

    @pytest.mark.parametrize("empty_side", ["left", "right", "both"])
    @pytest.mark.parametrize("scenario_key", ["same_key", "multi_mixed_key"])
    @pytest.mark.parametrize("join_name", JOIN_TYPE_NAMES)
    def test_join_with_untyped_empty_side_returns_both_sides_columns(
        self, adapter: FrameworkAdapter, merge_engine: Any, join_name: str, scenario_key: str, empty_side: str
    ) -> None:
        """The same when every column of an empty side is null-typed."""
        self._join_with_empty_side(adapter, merge_engine, join_name, scenario_key, empty_side, untyped=True)

    def _join_with_empty_side(
        self,
        adapter: FrameworkAdapter,
        merge_engine: Any,
        join_name: str,
        scenario_key: str,
        empty_side: str,
        untyped: bool,
    ) -> None:
        scenario = MERGE_CONFORMANCE_SCENARIOS[scenario_key]
        empty = ("left", "right") if empty_side == "both" else (empty_side,)
        data = {"left": scenario["left"], "right": scenario["right"]}
        data = {side: _without_rows(table) if side in empty else table for side, table in data.items()}

        def build(side: str) -> Any:
            if untyped and side in empty:
                pa = require("pyarrow", "building null-typed test columns")
                return adapter.from_typed(data[side], {column: pa.null() for column in data[side].types})
            return self.frame(adapter, f"{scenario_key}_{empty_side}_{side}", data[side])

        left, right = build("left"), build("right")
        link = make_merge_link(JoinType[join_name], Index(scenario["left_index"]), Index(scenario["right_index"]))

        if len(scenario["left_index"]) > 1 and self.is_unsupported("join_multi_key_plain"):
            with self.declared_error("join_multi_key_plain"):
                self.rows(adapter, merge_engine.merge(left, right, link))
            return
        result = merge_engine.merge(left, right, link)

        columns = {*data["left"].types, *data["right"].types}
        assert sorted(adapter.column_names(result)) == sorted(columns)
        kept_sides = {"INNER": (), "LEFT": ("left",), "RIGHT": ("right",), "OUTER": ("left", "right")}[join_name]
        expected = [{**dict.fromkeys(columns), **row} for side in kept_sides for row in _data_rows(data[side])]
        actual = self.rows(adapter, result)
        assert _multiset(actual) == _multiset(expected), f"expected={expected}\n  actual={actual}"


class AsofMergeEngineSuite(ComputeFrameworkSuite, suite_base=True):
    """Contract tests of the host's as-of join; hosts without _merge_asof are not served."""

    aspect = "asof merge"
    case_ids = _ASOF_CASE_IDS
    temporal_case_limits = {
        "asof_by_key_zones": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "asof_dst_backward": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "asof_dst_forward": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "asof_dst_tolerance_20": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "asof_dst_tolerance_30": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "asof_dst_tolerance_45": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "asof_us_ms": frozenset({TemporalLimit.TIMESTAMP_UNITS}),
        "asof_us_ms_naive": frozenset({TemporalLimit.TIMESTAMP_UNITS}),
        "asof_us_ns_aware": frozenset({TemporalLimit.NANOSECOND_TIMESTAMPS}),
        "asof_us_ns_naive": frozenset({TemporalLimit.NANOSECOND_TIMESTAMPS}),
        "asof_utc_berlin": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "asof_utc_berlin_tolerance_at": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "asof_utc_berlin_tolerance_inside": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "asof_utc_berlin_tolerance_outside": frozenset({TemporalLimit.NON_UTC_ZONES}),
    }

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return serves_asof_merge(framework)

    @pytest.fixture
    def merge_engine(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> Any:
        return framework.merge_engine()(adapter.connection)

    def _normalize_time_value(self, value: Any) -> Any:
        """Normalize None, NaN and NaT (unequal to itself) to None."""
        normalized = _norm(value)
        if normalized is None:
            return None
        if normalized != normalized:
            return None
        return normalized

    def _scenario_frame(
        self, adapter: FrameworkAdapter, name: str, data: TypedTestData, aliases: dict[str, str]
    ) -> Any:
        if not aliases:
            return self.frame(adapter, name, data)
        pa = require("pyarrow", "building duration test columns")
        return adapter.from_arrow(to_arrow_table(data, {col: pa.type_for_alias(a) for col, a in aliases.items()}))

    @staticmethod
    def _asof(merge_engine: Any, left: Any, right: Any, left_index: Index, right_index: Index, cfg: Any) -> Any:
        """The as-of join through merge(), the single gate for validation, coercion and tolerance rules."""
        return merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, left_index, right_index, cfg))

    @classmethod
    def _asof_entry(
        cls, entry: str, merge_engine: Any, left: Any, right: Any, left_index: Index, right_index: Index, cfg: Any
    ) -> Any:
        """The as-of join through merge() or straight through merge_asof()."""
        if entry == "merge_asof":
            return merge_engine.merge_asof(left, right, left_index, right_index, cfg)
        return cls._asof(merge_engine, left, right, left_index, right_index, cfg)

    def _run_asof_test(self, adapter: FrameworkAdapter, merge_engine: Any, scenario_key: str) -> None:
        scenario = ASOF_SCENARIOS[scenario_key]
        aliases = scenario.get("arrow_types", {})
        left = self._scenario_frame(adapter, f"{scenario_key}_left", scenario["left"], aliases)
        right = self._scenario_frame(adapter, f"{scenario_key}_right", scenario["right"], aliases)
        cfg = AsOfJoinConfig(
            left_time_column=scenario["left_time_column"],
            right_time_column=scenario["right_time_column"],
            **scenario["cfg_kwargs"],
        )

        result = self._asof(
            merge_engine, left, right, Index(scenario["left_index"]), Index(scenario["right_index"]), cfg
        )
        rows = self.rows(adapter, result)

        sort_columns = scenario["sort_columns"]
        rows.sort(key=lambda row: tuple((row.get(c) is None, row.get(c)) for c in sort_columns))

        expected_rows = scenario["expected_rows"]
        assert len(rows) == expected_rows, f"Expected {expected_rows} rows, got {len(rows)}"
        self._assert_left_rows_preserved(scenario["left"].to_python_dict()["lv"], rows)
        if scenario.get("exact_columns"):
            self._assert_exact_columns(rows, scenario["expected_columns"])
        else:
            self._assert_columns_exist(rows, scenario["expected_columns"])
        actual_rv = [_norm(row.get("rv")) for row in rows]
        normalized_expected = [_norm(v) for v in scenario["expected_rv"]]
        assert actual_rv == normalized_expected, f"rv mismatch: got {actual_rv}, expected {normalized_expected}"

    def _assert_left_rows_preserved(self, left_lv: list[Any], rows: Rows) -> None:
        """ASOF is a LEFT join: the multiset of lv is identical in the left input and the output."""
        expected = collections.Counter(_norm(v) for v in left_lv)
        actual = collections.Counter(_norm(row.get("lv")) for row in rows)
        assert actual == expected, (
            f"Left rows not preserved: lv multiset mismatch. expected {dict(expected)}, got {dict(actual)}"
        )

    def _assert_columns_exist(self, rows: Rows, expected_columns: list[str]) -> None:
        if not rows:
            return
        actual_columns = set(rows[0])
        for col in expected_columns:
            assert col in actual_columns, f"Expected column '{col}' not found. Available: {actual_columns}"

    def _assert_exact_columns(self, rows: Rows, expected_columns: list[str]) -> None:
        if not rows:
            return
        actual_columns = set(rows[0])
        assert actual_columns == set(expected_columns), (
            f"Column set mismatch: got {sorted(actual_columns)}, expected {sorted(expected_columns)}"
        )

    @pytest.mark.parametrize("repeated_side", ["left", "right"])
    def test_repeated_asof_column_raises(
        self, adapter: FrameworkAdapter, merge_engine: Any, repeated_side: str
    ) -> None:
        """A by-key or time column that one side holds twice is rejected, naming column, side and both indexes."""
        repeated = self.duplicate_column_frame(adapter, DataType.INT64, DataType.INT64)
        other = self.frame(adapter, "repeated_asof_other", TypedTestData({"b": (_I, [1])}))
        sides = [(repeated, "a"), (other, "b")]
        (left, left_key), (right, right_key) = sides if repeated_side == "left" else sides[::-1]
        left_index, right_index = Index((left_key,)), Index((right_key,))
        cfg = AsOfJoinConfig(left_time_column=left_key, right_time_column=right_key)

        with pytest.raises(ValueError) as excinfo:
            self._asof(merge_engine, left, right, left_index, right_index, cfg)

        assert str(excinfo.value) == (
            f"Cannot join on column 'a': it occurs more than once in the {repeated_side} data; "
            f"rename or drop one. Left index: {left_index.index}, right index: {right_index.index}."
        )

    def test_backward_single_key(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Backward, single by-key, right rows shuffled."""
        self._run_asof_test(adapter, merge_engine, "backward_single_key")

    def test_forward_single_key(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Forward; a row with no later right time is null."""
        self._run_asof_test(adapter, merge_engine, "forward_single_key")

    def test_allow_exact_matches_true(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Exact-time row matches with allow_exact_matches=True."""
        self._run_asof_test(adapter, merge_engine, "exact_matches_true")

    def test_allow_exact_matches_false(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Exact-time row is excluded with allow_exact_matches=False."""
        self._run_asof_test(adapter, merge_engine, "exact_matches_false")

    @pytest.mark.parametrize(
        "scenario_key", ["tolerance_numeric", "tolerance_fraction_on_integer", "tolerance_whole_float"]
    )
    def test_tolerance_numeric(self, adapter: FrameworkAdapter, merge_engine: Any, scenario_key: str) -> None:
        """A gap beyond the tolerance is null; integer columns floor a fractional tolerance."""
        self._run_asof_test(adapter, merge_engine, scenario_key)

    def test_tolerance_none(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Without tolerance both rows match."""
        self._run_asof_test(adapter, merge_engine, "tolerance_none")

    def test_multi_by_key(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Multi by-key, backward."""
        self._run_asof_test(adapter, merge_engine, "multi_by_key")

    def test_differing_names(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Differing by-key and time-column names."""
        self._run_asof_test(adapter, merge_engine, "differing_names")

    def test_timedelta_tolerance_naive_timestamp(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """A timedelta tolerance on naive timestamps: gap 2 s matches, gap 92 s is null."""
        self._run_asof_test(adapter, merge_engine, "timedelta_naive")

    def test_timedelta_tolerance_forward(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """A timedelta tolerance with direction forward: next row 2 s ahead matches, 92 s ahead is null."""
        self._run_asof_test(adapter, merge_engine, "timedelta_forward")

    def test_timedelta_tolerance_aware_timestamp(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """A timedelta tolerance on UTC timestamps: gap 2 s matches, gap 92 s is null."""
        self._run_asof_test(adapter, merge_engine, "timedelta_aware")

    def test_timedelta_tolerance_date(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """A timedelta tolerance on date columns: gap 2 days matches, gap 92 days is null."""
        self._run_asof_test(adapter, merge_engine, "timedelta_date")

    @pytest.mark.parametrize(
        "scenario_key",
        [
            "timedelta_boundary_naive",
            "timedelta_boundary_aware",
            "timedelta_boundary_forward",
            "timedelta_boundary_date",
        ],
    )
    def test_timedelta_tolerance_boundary(
        self, adapter: FrameworkAdapter, merge_engine: Any, scenario_key: str
    ) -> None:
        """A gap equal to the tolerance matches; 1 us (1 day for dates) past it is null."""
        self._run_asof_test(adapter, merge_engine, scenario_key)

    @pytest.mark.parametrize(
        "scenario_key", ["timedelta_max_backward", "timedelta_max_backward_ns", "timedelta_max_forward"]
    )
    def test_timedelta_max_tolerance_is_no_limit(
        self, adapter: FrameworkAdapter, merge_engine: Any, scenario_key: str
    ) -> None:
        """timedelta.max on timestamps matches every left row."""
        self._run_asof_test(adapter, merge_engine, scenario_key)

    @pytest.mark.parametrize("scenario_key", ["timedelta_max_date", "timedelta_max_date_forward"])
    def test_timedelta_max_date(self, adapter: FrameworkAdapter, merge_engine: Any, scenario_key: str) -> None:
        """timedelta.max on date columns matches every left row."""
        self._run_asof_test(adapter, merge_engine, scenario_key)

    def test_timedelta_tolerance_duration(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """A timedelta tolerance on duration columns: gap 2 s matches, gap 92 s is null."""
        self._run_asof_test(adapter, merge_engine, "timedelta_duration")

    @pytest.mark.parametrize(
        (
            "case_id",
            "left_spec",
            "right_spec",
            "by_zones",
            "direction",
            "tolerance",
            "left_time",
            "right_times",
            "expected",
        ),
        _ASOF_ZONE_CASES,
        ids=[c[0] for c in _ASOF_ZONE_CASES],
    )
    def test_asof_across_zones_and_units(
        self,
        adapter: FrameworkAdapter,
        merge_engine: Any,
        case_id: str,
        left_spec: _Spec,
        right_spec: _Spec,
        by_zones: bool,
        direction: Literal["backward", "forward"],
        tolerance: timedelta | None,
        left_time: Any,
        right_times: list[Any],
        expected: int | None,
    ) -> None:
        """Time columns or by-keys of differing zone or unit join by instant; the repeated DST hour stays ordered."""
        left_key: _Spec = _US if by_zones else None
        right_key: _Spec = _BERLIN_US if by_zones else None
        key = _T8
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction=direction, tolerance=tolerance)

        def run_declared_join() -> list[dict[str, Any]]:
            left = adapter.from_arrow(
                _arrow_table(
                    {"k": (left_key, [key if by_zones else 1]), "t": (left_spec, [left_time]), "lv": (None, [1])}
                )
            )
            right = adapter.from_arrow(
                _arrow_table(
                    {
                        "k": (right_key, [key if by_zones else 1] * 2),
                        "t": (right_spec, right_times),
                        "rv": (None, [8, 9]),
                    }
                )
            )
            return self.rows(adapter, self._asof(merge_engine, left, right, Index(("k",)), Index(("k",)), cfg))

        if self.is_unsupported(case_id):
            with self.declared_error(case_id):
                run_declared_join()
            return
        rows = run_declared_join()

        assert [_norm(row["rv"]) for row in rows] == [expected]

    @pytest.mark.parametrize(
        ("left_spec", "right_spec", "message"),
        [
            ("date", ("us", None), "date with a timestamp"),
            (("us", None), ("us", "UTC"), "timezone awareness"),
        ],
        ids=["date_vs_naive", "naive_vs_aware"],
    )
    def test_asof_by_key_follows_equi_join_temporal_rules(
        self, adapter: FrameworkAdapter, merge_engine: Any, left_spec: _Spec, right_spec: _Spec, message: str
    ) -> None:
        """An as-of by-key of mismatched temporal kinds raises the equi-join TimeValueError."""
        left_key: Any = date(2025, 6, 1) if left_spec == "date" else datetime(2025, 6, 1)
        right_key = datetime(2025, 6, 1, tzinfo=UTC) if right_spec == ("us", "UTC") else datetime(2025, 6, 1)
        left = adapter.from_arrow(_arrow_table({"k": (left_spec, [left_key]), "t": (None, [10]), "lv": (None, [1])}))
        right = adapter.from_arrow(_arrow_table({"k": (right_spec, [right_key]), "t": (None, [8]), "rv": (None, [2])}))
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")

        with pytest.raises(TimeValueError, match=message):
            self._asof(merge_engine, left, right, Index(("k",)), Index(("k",)), cfg)

    @staticmethod
    def _typed_pair(
        left_type: DataType, left_values: list[Any], right_type: DataType, right_values: list[Any]
    ) -> tuple[Any, Any]:
        left = TypedTestData({"k": (_I, [1]), "lt": (left_type, left_values), "lv": (_I, [1])})
        right = TypedTestData({"k": (_I, [1]), "rt": (right_type, right_values), "rv": (_I, [2])})
        return left, right

    @pytest.mark.parametrize(
        ("left_type", "left_values", "right_type", "right_values", "tolerance", "expected"),
        [
            (
                DataType.TIMESTAMP_MICROS,
                [datetime(2025, 6, 1, 10)],
                DataType.TIMESTAMP_MICROS,
                [datetime(2025, 6, 1, 9)],
                5,
                "As-of time columns 'lt' and 'rt' are wall time columns; pass the tolerance as a timedelta, not a number.",
            ),
            (
                _I,
                [10],
                _I,
                [8],
                timedelta(seconds=5),
                "As-of time columns 'lt' and 'rt' are number columns; pass the tolerance as a number in the columns' unit, "
                "not a timedelta.",
            ),
        ],
        ids=["number_on_timestamp", "timedelta_on_numeric"],
    )
    @pytest.mark.parametrize("entry", ["merge", "merge_asof"])
    def test_tolerance_type_violation_raises(
        self,
        adapter: FrameworkAdapter,
        merge_engine: Any,
        entry: str,
        left_type: DataType,
        left_values: list[Any],
        right_type: DataType,
        right_values: list[Any],
        tolerance: Any,
        expected: str,
    ) -> None:
        """A number on a temporal column and a timedelta on a numeric one raise the same TimeValueError text."""
        left, right = self._typed_pair(left_type, left_values, right_type, right_values)
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=tolerance)

        with pytest.raises(TimeValueError) as excinfo:
            self._asof_entry(
                entry,
                merge_engine,
                self.frame(adapter, "tol_left", left),
                self.frame(adapter, "tol_right", right),
                Index(("k",)),
                Index(("k",)),
                cfg,
            )
        assert str(excinfo.value) == expected

    def test_number_tolerance_on_date_raises(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """A number tolerance on date columns raises the same TimeValueError text."""
        left, right = self._typed_pair(DataType.DATE, [date(2025, 6, 1)], DataType.DATE, [date(2025, 5, 30)])
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=5)

        with pytest.raises(TimeValueError) as excinfo:
            self._asof(
                merge_engine,
                self.frame(adapter, "tol_date_left", left),
                self.frame(adapter, "tol_date_right", right),
                Index(("k",)),
                Index(("k",)),
                cfg,
            )
        assert str(excinfo.value) == (
            "As-of time columns 'lt' and 'rt' are date columns; pass the tolerance as a timedelta, not a number."
        )

    @pytest.mark.parametrize("tolerance", [None, timedelta(days=1)], ids=["no_tolerance", "timedelta_tolerance"])
    @pytest.mark.parametrize(
        ("left_empty", "right_empty"),
        [(False, True), (True, False), (True, True)],
        ids=["right_empty", "left_empty", "both_empty"],
    )
    def test_zero_row_date_side(
        self, adapter: FrameworkAdapter, merge_engine: Any, left_empty: bool, right_empty: bool, tolerance: Any
    ) -> None:
        """A zero-row typed date side joins: left rows are kept with null right values, an empty left gives no rows."""
        left_days = [] if left_empty else [date(2025, 6, 1), date(2025, 6, 2)]
        right_days = [] if right_empty else [date(2025, 5, 31)]
        left = TypedTestData(
            {
                "k": (_I, [1] * len(left_days)),
                "lt": (DataType.DATE, left_days),
                "lv": (_I, list(range(len(left_days)))),
            }
        )
        right = TypedTestData(
            {
                "k": (_I, [1] * len(right_days)),
                "rt": (DataType.DATE, right_days),
                "rv": (_I, [7] * len(right_days)),
            }
        )
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=tolerance)

        result = self._asof(
            merge_engine,
            self.frame(adapter, "zero_left", left),
            self.frame(adapter, "zero_right", right),
            Index(("k",)),
            Index(("k",)),
            cfg,
        )
        rows = self.rows(adapter, result)

        assert len(rows) == len(left_days)
        if right_empty:
            assert [_norm(row.get("rv")) for row in rows] == [None] * len(left_days)

    @pytest.mark.parametrize("side", ["left", "right", "both", "both_left_untyped"])
    @pytest.mark.parametrize(
        ("scenario_key", "untyped"),
        [
            ("number", "all"),
            ("number_tolerance", "all"),
            ("timestamp_tolerance", "all"),
            ("timestamp_tolerance", "key"),
            ("timestamp_tolerance", "time"),
        ],
    )
    def test_untyped_empty_side(
        self, adapter: FrameworkAdapter, merge_engine: Any, scenario_key: str, untyped: str, side: str
    ) -> None:
        """An empty side with untyped columns joins: left rows are kept with nulls in every right-only column."""
        text_key = scenario_key == "number"
        timed = scenario_key == "timestamp_tolerance"
        right_key, right_time = ("rk", "rt") if timed else ("k", "t")
        key_type, keys = (_S, ["a", "b"]) if text_key else (_I, [1, 2])
        time_type: DataType = DataType.TIMESTAMP_MICROS if timed else _I
        times: list[Any] = [datetime(2025, 6, 1), datetime(2025, 6, 2)] if timed else [10, 20]
        tolerance: Any = {"number": None, "number_tolerance": 5, "timestamp_tolerance": timedelta(days=1)}[scenario_key]
        data = {
            "left": TypedTestData({"k": (key_type, keys), "t": (time_type, times), "lv": (_I, [1, 2])}),
            "right": TypedTestData(
                {right_key: (key_type, keys[:1]), right_time: (time_type, times[:1]), "rv": (_I, [7])}
            ),
        }
        empty = ("left", "right") if side.startswith("both") else (side,)
        untyped_sides = ("left",) if side == "both_left_untyped" else empty
        data = {name: _without_rows(table) if name in empty else table for name, table in data.items()}

        def build(name: str) -> Any:
            if name not in untyped_sides:
                return self.frame(adapter, f"untyped_{scenario_key}_{untyped}_{side}_{name}", data[name])
            pa = require("pyarrow", "building null-typed test columns")
            key, time = ("k", "t") if name == "left" else (right_key, right_time)
            columns = {"all": list(data[name].types), "key": [key], "time": [time]}[untyped]
            return adapter.from_typed(data[name], {column: pa.null() for column in columns})

        cfg = AsOfJoinConfig(left_time_column="t", right_time_column=right_time, tolerance=tolerance)

        def run_declared_join() -> Any:
            return self._asof(merge_engine, build("left"), build("right"), Index(("k",)), Index((right_key,)), cfg)

        if timed and untyped in ("all", "time") and self.is_unsupported("asof_untyped_timestamp"):
            with self.declared_error("asof_untyped_timestamp", "t"):
                run_declared_join()
            return
        result = run_declared_join()

        columns = {*data["left"].types, *data["right"].types}
        assert sorted(adapter.column_names(result)) == sorted(columns)
        expected = [{**dict.fromkeys(columns), **row} for row in _data_rows(data["left"])]
        actual = self.rows(adapter, result)
        assert _multiset(actual) == _multiset(expected), f"expected={expected}\n  actual={actual}"

    @staticmethod
    def _kind_values(kind: str) -> tuple[DataType, list[Any]]:
        if kind == "date":
            return DataType.DATE, [date(2025, 6, 1)]
        if kind == "timestamp":
            return DataType.TIMESTAMP_MICROS, [datetime(2025, 6, 1, 9)]
        return _I, [5]

    def _pair_kind_mismatch(
        self, adapter: FrameworkAdapter, merge_engine: Any, left_kind: str, right_kind: str
    ) -> None:
        (lt, lv), (rt, rv) = self._kind_values(left_kind), self._kind_values(right_kind)
        left, right = self._typed_pair(lt, lv, rt, rv)
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")

        with pytest.raises(TimeValueError) as excinfo:
            self._asof(
                merge_engine,
                self.frame(adapter, "pair_left", left),
                self.frame(adapter, "pair_right", right),
                Index(("k",)),
                Index(("k",)),
                cfg,
            )
        labels = {"date": "date", "timestamp": "wall time", "numeric": "number"}
        assert str(excinfo.value) == (
            f"As-of time columns 'lt' ({labels[left_kind]}) and 'rt' ({labels[right_kind]}) differ in kind; "
            f"cast them to the same kind before joining."
        )

    @pytest.mark.parametrize("kinds", [("date", "timestamp"), ("timestamp", "date")])
    def test_date_vs_timestamp_raises(
        self, adapter: FrameworkAdapter, merge_engine: Any, kinds: tuple[str, str]
    ) -> None:
        """A date column against a timestamp column raises the same TimeValueError text."""
        self._pair_kind_mismatch(adapter, merge_engine, *kinds)

    @pytest.mark.parametrize("kinds", [("timestamp", "numeric"), ("numeric", "timestamp")])
    def test_timestamp_vs_numeric_raises(
        self, adapter: FrameworkAdapter, merge_engine: Any, kinds: tuple[str, str]
    ) -> None:
        """A timestamp column against a numeric column raises the same TimeValueError text."""
        self._pair_kind_mismatch(adapter, merge_engine, *kinds)

    @pytest.mark.parametrize("entry", ["merge", "merge_asof"])
    @pytest.mark.parametrize("side", ["left", "right"])
    def test_missing_time_column_raises(
        self, adapter: FrameworkAdapter, merge_engine: Any, side: str, entry: str
    ) -> None:
        """A time column the side does not hold raises ValueError naming the side, the column and what is there."""
        left = self.frame(adapter, "missing_left", TypedTestData({"k": (_I, [1]), "lt": (_I, [5]), "lv": (_I, [1])}))
        right = self.frame(adapter, "missing_right", TypedTestData({"k": (_I, [1]), "rt": (_I, [3]), "rv": (_I, [9])}))
        cfg = AsOfJoinConfig(
            left_time_column="gone" if side == "left" else "lt",
            right_time_column="gone" if side == "right" else "rt",
        )
        available = ["k", "lt", "lv"] if side == "left" else ["k", "rt", "rv"]

        expected = f"As-of {side} time column 'gone' is missing; available columns: {available}"
        with pytest.raises(ValueError, match=re.escape(expected)):
            self._asof_entry(entry, merge_engine, left, right, Index(("k",)), Index(("k",)), cfg)

    def test_no_sortedness_warning_with_by_groups(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """An ASOF join with `by` groups must not emit a 'Sortedness' warning (polars warns, lazily at collect)."""
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            self._run_asof_test(adapter, merge_engine, "multi_by_key")

        offending = [str(w.message) for w in recorded if "Sortedness" in str(w.message)]
        assert not offending, f"Unexpected 'Sortedness' warning(s) emitted: {offending}"

    def test_string_time_column_raises_clear_error(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """A non-ordered (string) time column must raise a ValueError naming the column and the requirement."""
        left = self.frame(
            adapter,
            "string_time_left",
            TypedTestData({"k": (_S, ["a"]), "t": (_S, ["2025-06-01"]), "lv": (_I, [1])}),
        )
        right = self.frame(
            adapter,
            "string_time_right",
            TypedTestData({"k": (_S, ["a"]), "t": (_S, ["2025-05-01"]), "rv": (_D, [1.0])}),
        )
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")

        # The quoted column name rules out pandas' own MergeError ("both sides must have numeric dtype").
        with pytest.raises(ValueError, match=r"'t'.*(datetime|numeric)"):
            self._asof(merge_engine, left, right, Index(("k",)), Index(("k",)), cfg)

    def _iso_frames(
        self,
        adapter: FrameworkAdapter,
        right_t: list[str],
        right_rv: list[float],
        left_t: list[str] | None = None,
        column: str = "t",
    ) -> tuple[Any, Any]:
        left_t = left_t or ["2025-06-03", "2025-06-05"]
        left = TypedTestData(
            {"k": (_S, ["a"] * len(left_t)), column: (_S, left_t), "lv": (_I, list(range(1, len(left_t) + 1)))}
        )
        right = TypedTestData({"k": (_S, ["a"] * len(right_t)), column: (_S, right_t), "rv": (_D, right_rv)})
        return self.frame(adapter, "iso_left", left), self.frame(adapter, "iso_right", right)

    @staticmethod
    def _coerce_cfg(left_column: str = "t", right_column: str = "t", **kwargs: Any) -> AsOfJoinConfig:
        return AsOfJoinConfig(
            left_time_column=left_column,
            right_time_column=right_column,
            direction="backward",
            coerce_time_columns=True,
            **kwargs,
        )

    @staticmethod
    def _typed_time(kind: str, texts: tuple[str, ...]) -> tuple[DataType, list[Any]]:
        if kind == "date":
            return DataType.DATE, [date.fromisoformat(t) for t in texts]
        return DataType.TIMESTAMP_MICROS, [datetime.fromisoformat(t) for t in texts]

    def _kind_frames(
        self,
        adapter: FrameworkAdapter,
        kind: str,
        left_column: str,
        right_column: str,
        left_text: bool = True,
        right_text: bool = True,
        prefix: str = "kind",
    ) -> tuple[Any, Any]:
        """Left and right frames (2 rows each, by key 'a'); a side is ISO text or the same times typed."""
        right1, right2, left1, left2 = _KIND_TEXT[kind]

        def column(texts: tuple[str, ...], as_text: bool) -> tuple[DataType, list[Any]]:
            return (_S, list(texts)) if as_text else self._typed_time(kind, texts)

        left = TypedTestData(
            {
                "k": (_S, ["a", "a"]),
                left_column: column((left1, left2), left_text),
                "lv": (_I, [1, 2]),
            }
        )
        right = TypedTestData(
            {
                "k": (_S, ["a", "a"]),
                right_column: column((right1, right2), right_text),
                "rv": (_D, [1.0, 2.0]),
            }
        )
        return self.frame(adapter, f"{prefix}_left", left), self.frame(adapter, f"{prefix}_right", right)

    @pytest.mark.parametrize(
        ("kind", "shape"),
        [
            (kind, shape)
            for kind in ("date", "wall", "instant")
            for shape in ("same_name", "different_names", "one_sided_left", "one_sided_right")
            if kind != "instant" or not shape.startswith("one_sided")
        ],
    )
    def test_coerce_result_keeps_the_original_text(
        self, adapter: FrameworkAdapter, merge_engine: Any, kind: str, shape: str
    ) -> None:
        """The as-of result holds the user's text time column, not the parsed one, and no helper column."""
        left_column, right_column = ("t", "t") if shape == "same_name" else ("lt", "rt")
        left_text, right_text = shape != "one_sided_right", shape != "one_sided_left"
        left, right = self._kind_frames(adapter, kind, left_column, right_column, left_text, right_text)
        right1, right2, left1, left2 = _KIND_TEXT[kind]

        rows = self.rows(
            adapter,
            self._asof(
                merge_engine, left, right, Index(("k",)), Index(("k",)), self._coerce_cfg(left_column, right_column)
            ),
        )
        rows.sort(key=lambda row: row["lv"])

        assert [_norm(row["rv"]) for row in rows] == [1.0, 2.0]
        if left_text:
            assert [row[left_column] for row in rows] == [left1, left2]
        if right_text and left_column != right_column:
            assert [row[right_column] for row in rows] == [right1, right2]
        expected_columns = {"k", "lv", "rv", left_column, right_column}
        assert set(rows[0]) == expected_columns, f"helper columns left in the result: {sorted(rows[0])}"
        if kind != "instant":
            twin_left, twin_right = self._kind_frames(adapter, kind, left_column, right_column, False, False, "twin")
            twin_cfg = AsOfJoinConfig(
                left_time_column=left_column, right_time_column=right_column, direction="backward"
            )
            twin_rows = self.rows(
                adapter, self._asof(merge_engine, twin_left, twin_right, Index(("k",)), Index(("k",)), twin_cfg)
            )
            assert list(rows[0]) == list(twin_rows[0]), "the coerced join must keep the uncoerced join's column order"

    def test_coerce_restore_keeps_a_left_column_named_like_the_right_time_column(
        self, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        """With lt != rt and a non-time left column named rt, that column keeps its left values."""
        right1, right2, left1, left2 = _KIND_TEXT["wall"]

        def frames(as_text: bool, prefix: str) -> tuple[Any, Any]:
            def col(texts: tuple[str, ...]) -> tuple[DataType, list[Any]]:
                return (_S, list(texts)) if as_text else self._typed_time("wall", texts)

            left = TypedTestData(
                {
                    "k": (_S, ["a", "a"]),
                    "lt": col((left1, left2)),
                    "rt": (_I, [10, 20]),
                    "lv": (_I, [1, 2]),
                }
            )
            right = TypedTestData({"k": (_S, ["a", "a"]), "rt": col((right1, right2)), "rv": (_D, [1.0, 2.0])})
            return self.frame(adapter, f"{prefix}_left", left), self.frame(adapter, f"{prefix}_right", right)

        left, right = frames(True, "clash")
        cfg = self._coerce_cfg("lt", "rt")
        rows = self.rows(adapter, self._asof(merge_engine, left, right, Index(("k",)), Index(("k",)), cfg))
        rows.sort(key=lambda row: row["lv"])

        assert [row["rt"] if "rt" in row else row["rt_x"] for row in rows] == [10, 20]  # pandas suffixes a clash
        twin_left, twin_right = frames(False, "clash_twin")
        twin_cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", direction="backward")
        twin_rows = self.rows(
            adapter, self._asof(merge_engine, twin_left, twin_right, Index(("k",)), Index(("k",)), twin_cfg)
        )
        assert list(rows[0]) == list(twin_rows[0]), "the coerced join must keep the uncoerced join's column order"

    @pytest.mark.parametrize(
        ("texts", "kind"),
        [
            pytest.param(["2025-06-01", None, "2025-06-02"], ColumnKind.DATE, id="date"),
            pytest.param(["2025-06-01", "", None, "2025-06-02"], ColumnKind.DATE, id="date_empty_cell"),
            pytest.param(["2025-06-01T08:30:00", None], ColumnKind.WALL_TIME, id="wall"),
            pytest.param(
                ["2025-06-01T08:30:00", "", "2025-06-01T08:30:00.5"], ColumnKind.WALL_TIME, id="wall_empty_cell"
            ),
            pytest.param(
                ["2025-06-01 08:30:00", "2025-06-01T08:30:00.123456000", None], ColumnKind.WALL_TIME, id="wall_variants"
            ),
            pytest.param(
                ["2025-06-01T08:30:00.5", "2025-06-01T08:30:00.123456", None], ColumnKind.WALL_TIME, id="wall_fraction"
            ),
            pytest.param(["2025-06-01T08:30:00Z", "2025-06-01T10:30:00+02:00", None], ColumnKind.INSTANT, id="instant"),
            pytest.param(
                ["2025-06-01T08:30:00-05:30", "2025-06-01T10:30:00+02:00"], ColumnKind.INSTANT, id="instant_offsets"
            ),
            pytest.param(
                ["2025-06-01T08:30:00Z", "", "2025-06-01T10:30:00+02:00"], ColumnKind.INSTANT, id="instant_empty_cell"
            ),
            pytest.param(["2025-06-01T08:30:00+00:00", None], ColumnKind.INSTANT, id="instant_zero_offset"),
        ],
    )
    def test_coerce_gives_the_kind_of_the_text_and_keeps_nulls(
        self, adapter: FrameworkAdapter, merge_engine: Any, texts: list[str | None], kind: ColumnKind
    ) -> None:
        """Kind follows the text; null and empty cells stay null; each cell equals the core parse."""
        frame = self.frame(adapter, "kinds", TypedTestData({"t": (_S, texts), "lv": (_I, list(range(len(texts))))}))

        out = merge_engine._coerce_asof_time_column(frame, "t")

        sem = merge_engine._classify(out, "t")
        assert sem is not None and sem.kind is kind
        expected = parse_time_column(texts, "t")
        by_lv = {row["lv"]: row["t"] for row in self.rows(adapter, out)}
        for lv, text in enumerate(texts):
            assert (self._normalize_time_value(by_lv[lv]) is None) == (text is None or text == "")
            assert self._comparable_time(by_lv[lv], kind) == self._comparable_time(expected[lv], kind)

    def _comparable_time(self, value: Any, kind: ColumnKind) -> Any:
        """The cell as a plain date, naive datetime or UTC datetime, whatever the engine returned."""
        value = self._normalize_time_value(value)
        if value is None:
            return None
        if hasattr(value, "to_pydatetime"):
            value = value.to_pydatetime()
        if kind is ColumnKind.DATE:
            return value.date() if isinstance(value, datetime) else value
        if kind is ColumnKind.INSTANT:
            return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
        return value.replace(tzinfo=None)

    @pytest.mark.parametrize("empty_kind", [ColumnKind.DATE, ColumnKind.WALL_TIME, ColumnKind.INSTANT])
    @pytest.mark.parametrize(
        "cells", [[None, None], [], ["", ""], ["", None]], ids=["all_null", "zero_rows", "all_empty", "empty_and_null"]
    )
    def test_coerce_text_column_without_values_takes_the_empty_kind(
        self, adapter: FrameworkAdapter, merge_engine: Any, cells: list[str | None], empty_kind: ColumnKind
    ) -> None:
        """No non-null cell: the hook returns the column as it is, or typed as empty_kind with every cell null."""
        frame = self.frame(
            adapter, "empty_kinds", TypedTestData({"t": (_S, cells), "lv": (_I, list(range(len(cells))))})
        )

        unchanged = merge_engine._coerce_asof_time_column(frame, "t")
        sem = merge_engine._classify(unchanged, "t")
        assert sem is None or sem.kind is ColumnKind.TEXT

        typed = merge_engine._coerce_asof_time_column(frame, "t", empty_kind)
        sem = merge_engine._classify(typed, "t")
        assert sem is None or sem.kind is empty_kind
        assert [self._normalize_time_value(row["t"]) for row in self.rows(adapter, typed)] == [None] * len(cells)

    def test_coerce_time_columns_with_timedelta_tolerance(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Coerced ISO strings are temporal, so a timedelta tolerance applies: gap 2 days is null, gap 1 day matches."""
        left, right = self._iso_frames(adapter, ["2025-06-01", "2025-06-04"], [1.0, 2.0])
        cfg = self._coerce_cfg(tolerance=timedelta(days=1))

        rows = self.rows(adapter, self._asof(merge_engine, left, right, Index(("k",)), Index(("k",)), cfg))
        rows.sort(key=lambda row: row["lv"])

        assert [_norm(row["rv"]) for row in rows] == [None, 2.0]

    @pytest.mark.parametrize("kind", ["date", "wall", "instant"])
    def test_coerce_number_tolerance_raises(self, adapter: FrameworkAdapter, merge_engine: Any, kind: str) -> None:
        """A coerced column is temporal, so a number tolerance raises."""
        left, right = self._kind_frames(adapter, kind, "t", "t")

        with pytest.raises(TimeValueError, match="timedelta"):
            self._asof(merge_engine, left, right, Index(("k",)), Index(("k",)), self._coerce_cfg(tolerance=1))

    @pytest.mark.parametrize(
        ("kind", "bad"),
        [
            pytest.param("wall", "not-a-date", id="not_a_date"),
            pytest.param("wall", "06/03/2025", id="mixed_format"),
            pytest.param("wall", "2025-06-04T08:00:00.1234567", id="sub_microsecond_digits"),
            pytest.param("wall", "2025-06-04T24:00:00", id="hour_24"),
            pytest.param("wall", "2025-06-04T10", id="hour_only"),
            pytest.param("instant", "2025-06-04T08:00:00+24:00", id="offset_24"),
            pytest.param("instant", "20250604T000000+0000", id="basic_form_instant"),
            pytest.param("date", "2024-02-30", id="feb_30"),
            pytest.param("date", "2025-06-04Z", id="date_only_z"),
            pytest.param("date", "20250604", id="basic_form"),
            pytest.param("date", "0000-01-01", id="year_zero_date"),
            pytest.param("wall", "0000-01-01T08:00:00", id="year_zero_wall"),
            pytest.param("instant", "0000-01-01T08:00:00Z", id="year_zero_instant"),
            pytest.param("date", "2025-06-04\n", id="trailing_newline_date"),
            pytest.param("wall", "2025-06-04T08:00:00\n", id="trailing_newline_wall"),
            pytest.param("instant", "2025-06-04T08:00:00Z\n", id="trailing_newline_instant"),
        ],
    )
    def test_coerce_unparseable_string_raises(
        self, adapter: FrameworkAdapter, merge_engine: Any, kind: str, bad: str
    ) -> None:
        """A cell outside the ISO profile raises TimeValueError naming the user's column (lazy engines on read)."""
        right1, _right2, left1, left2 = _KIND_TEXT[kind]
        left, right = self._iso_frames(adapter, [right1, bad], [1.0, 9.0], left_t=[left1, left2], column="event_ts")

        with pytest.raises(TimeValueError, match="event_ts") as excinfo:
            result = self._asof(
                merge_engine, left, right, Index(("k",)), Index(("k",)), self._coerce_cfg("event_ts", "event_ts")
            )
            self.rows(adapter, result)
        assert "mloda" not in str(excinfo.value), "the error must name the user's column, not a helper"
        assert "differ in kind" not in str(excinfo.value)

    @pytest.mark.parametrize("side", ["left", "right"])
    @pytest.mark.parametrize(
        "mixed",
        [
            pytest.param(["2025-06-01", "2025-06-02T08:00:00"], id="date_and_wall"),
            pytest.param(["2025-06-01T08:00:00", "2025-06-02T08:00:00Z"], id="wall_and_instant"),
            pytest.param(["2025-06-01", "2025-06-02T08:00:00+02:00"], id="date_and_instant"),
        ],
    )
    def test_coerce_mixed_kinds_raise(
        self, adapter: FrameworkAdapter, merge_engine: Any, mixed: list[str], side: str
    ) -> None:
        """A column mixing date, naive and offset text raises TimeValueError naming the user's column."""
        other = [mixed[0], mixed[0]]
        left, right = self._iso_frames(
            adapter,
            mixed if side == "right" else other,
            [1.0, 2.0],
            left_t=mixed if side == "left" else other,
            column="event_ts",
        )

        with pytest.raises(TimeValueError, match="event_ts") as excinfo:
            result = self._asof(
                merge_engine, left, right, Index(("k",)), Index(("k",)), self._coerce_cfg("event_ts", "event_ts")
            )
            self.rows(adapter, result)
        assert "mloda" not in str(excinfo.value)

    @pytest.mark.parametrize(
        ("text_side", "text_kind", "other_kind", "message"),
        [
            *(
                pytest.param(
                    side,
                    text_kind,
                    other_kind,
                    "differ in kind",
                    id=f"{side}_{text_kind}_text_vs_{other_kind}",
                )
                for side in ("left", "right")
                for text_kind, other_kind in (("date", "timestamp"), ("wall", "date"), ("wall", "numeric"))
            ),
            pytest.param("both", "wall", "instant", "both naive or both aware", id="both_text_wall_vs_instant"),
            pytest.param("both", "instant", "wall", "both naive or both aware", id="both_text_instant_vs_wall"),
        ],
    )
    def test_coerce_text_of_another_kind_raises(
        self,
        adapter: FrameworkAdapter,
        merge_engine: Any,
        text_side: str,
        text_kind: str,
        other_kind: str,
        message: str,
    ) -> None:
        """A parsed text side meeting a side of another kind raises the kind mismatch, one text side or both."""
        if text_side == "both":
            left, _ = self._kind_frames(adapter, text_kind, "lt", "rt", prefix="first")
            _, right = self._kind_frames(adapter, other_kind, "lt", "rt", prefix="second")
            expected_message = message
        else:
            labels = _ONE_SIDED_LABELS[(text_kind, other_kind)]
            text_type, text_values = _S, list(_KIND_TEXT[text_kind][2:3])
            other_type, other_values = self._kind_values(other_kind)
            if text_side == "left":
                left_data, right_data = self._typed_pair(text_type, text_values, other_type, other_values)
                shown = labels
            else:
                left_data, right_data = self._typed_pair(other_type, other_values, text_type, text_values)
                shown = (labels[1], labels[0])
            left = self.frame(adapter, "one_sided_left", left_data)
            right = self.frame(adapter, "one_sided_right", right_data)
            expected_message = re.escape(
                f"As-of time columns 'lt' ({shown[0]}) and 'rt' ({shown[1]}) differ in kind; "
                f"cast them to the same kind before joining."
            )

        with pytest.raises(TimeValueError, match=expected_message):
            self._asof(merge_engine, left, right, Index(("k",)), Index(("k",)), self._coerce_cfg("lt", "rt"))

    @pytest.mark.parametrize("text_side", ["left", "right"])
    @pytest.mark.parametrize("cells", [[None, None], []], ids=["all_null", "zero_rows"])
    @pytest.mark.parametrize("other_kind", ["date", "timestamp"])
    def test_coerce_text_side_without_values_joins_a_typed_side(
        self, adapter: FrameworkAdapter, merge_engine: Any, text_side: str, cells: list[None], other_kind: str
    ) -> None:
        """An all-null or zero-row text side takes the typed side's kind and joins without error."""
        other_type, other_values = self._kind_values(other_kind)
        n = len(cells)
        text: dict[str, tuple[DataType, Any]] = {"k": (_I, [1] * n), "t": (_S, cells)}
        typed: dict[str, tuple[DataType, Any]] = {"k": (_I, [1]), "t": (other_type, other_values)}
        if text_side == "left":
            left = TypedTestData({**text, "lv": (_I, list(range(n)))})
            right = TypedTestData({**typed, "rv": (_I, [7])})
        else:
            left = TypedTestData({**typed, "lv": (_I, [0])})
            right = TypedTestData({**text, "rv": (_I, [7] * n)})

        result = self._asof(
            merge_engine,
            self.frame(adapter, "empty_text_left", left),
            self.frame(adapter, "empty_text_right", right),
            Index(("k",)),
            Index(("k",)),
            self._coerce_cfg(),
        )
        rows = self.rows(adapter, result)

        assert len(rows) == (n if text_side == "left" else 1)
        if text_side == "right":
            assert [_norm(row["rv"]) for row in rows] == [None]

    def test_coerce_flag_noop_on_ordered_columns(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """coerce_time_columns=True is a no-op when the time columns are already ordered."""
        left = self.frame(adapter, "noop_left", TypedTestData({"k": (_I, [1]), "t": (_I, [10]), "lv": (_I, [100])}))
        right = self.frame(adapter, "noop_right", TypedTestData({"k": (_I, [1]), "t": (_I, [5]), "rv": (_D, [1.0])}))

        result = self._asof(merge_engine, left, right, Index(("k",)), Index(("k",)), self._coerce_cfg())
        rows = self.rows(adapter, result)

        assert len(rows) == 1
        actual_rv = [_norm(row["rv"]) for row in rows]
        assert actual_rv == [1.0], f"rv mismatch with no-op coercion flag: got {actual_rv}, expected [1.0]"
