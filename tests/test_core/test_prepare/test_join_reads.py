"""A join hands a reader the side it asked for, or refuses with ColumnCollisionError(reason="join")."""

from __future__ import annotations

import cProfile
import pstats
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from mloda.core.prepare.join_reads import stamp_join_reads
from mloda.provider import ComputeFramework, DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import (
    ColumnCollisionError,
    Feature,
    FeatureName,
    GlobalFilter,
    Index,
    JoinSpec,
    Link,
    Options,
    ParallelizationMode,
    PluginCollector,
    mloda,
)
from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_merge_engine import (
    PythonDictMergeEngine,
)
from tests.helpers.column_twin_groups import append_column, read_column

K = Index(("jr_k",))
BOTH: set[type[ComputeFramework]] = {PythonDictFramework, PolarsDataFrame}
NEEDS_POLARS = pytest.mark.skipif(not PolarsDataFrame.is_available(), reason="Polars is not installed")
POLARS = pytest.param(PolarsDataFrame, id="polars", marks=NEEDS_POLARS)
FRAMEWORKS = pytest.mark.parametrize("framework", [pytest.param(PythonDictFramework, id="dict"), POLARS])

# (feature name, scoping group, index, 'side' option)
Input = tuple[str, "type[FeatureGroup] | None", "Index | None", "str | None"]


def _in(name: str, group: type[FeatureGroup] | None = None, index: Index | None = K, side: str | None = None) -> Input:
    return name, group, index, side


def _root(name: str, columns: dict[str, list[Any]], frameworks: set[type[ComputeFramework]] = BOTH) -> Any:
    """A module-level data creator; bind it under `name` so it stays picklable."""
    namespace = {
        "__module__": __name__,
        "feature_names_supported": classmethod(lambda cls: set(columns)),
        "calculate_feature": classmethod(lambda cls, data, features: dict(columns)),
        "compute_framework_rule": classmethod(lambda cls: set(frameworks)),
    }
    return type(name, (DataCreatorFeatureGroup,), namespace)


def _reader(
    name: str,
    inputs: list[Input],
    shows: tuple[str, ...],
    frameworks: set[type[ComputeFramework]] = BOTH,
    replaces: bool = False,
) -> Any:
    """Writes column `name`: the '|'-joined values of `shows`, row by row."""

    def input_features(self: Any, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature(n, feature_group=g, index=i, options={"side": s} if s else None) for n, g, i, s in inputs}

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        rows = zip(*(read_column(data, column) for column in shows))
        values = ["|".join(str(v) for v in row) for row in rows]
        return {name: values} if replaces else append_column(data, name, values)

    namespace = {
        "__module__": __name__,
        "input_features": input_features,
        "calculate_feature": classmethod(calculate_feature),
        "compute_framework_rule": classmethod(lambda cls: set(frameworks)),
        "match_feature_group_criteria": classmethod(lambda cls, feature_name, *args, **kw: str(feature_name) == name),
        "replaces_rows": classmethod(lambda cls: replaces),
    }
    return type(name, (FeatureGroup,), namespace)


def _inner(left: Any, right: Any, left_key: Any = K, right_key: Any = K) -> Link:
    return Link.inner(JoinSpec(left, left_key), JoinSpec(right, right_key))


JrA = _root("JrA", {"jr_k": [1, 2], "jr_x": ["ax1", "ax2"], "jr_a": [1, 2]})
JrB = _root("JrB", {"jr_k": [1, 2], "jr_x": ["bx1", "bx2"], "jr_b": [1, 2]})
JrD = _root("JrD", {"jr_k": [1, 2], "jr_x": ["dx1", "dx2"], "jr_d": [1, 2]})

AX = _in("jr_x", JrA)
BX = _in("jr_x", JrB)
DX = _in("jr_x", JrD)
AA = _in("jr_a", JrA)
BB = _in("jr_b", JrB)
DD = _in("jr_d", JrD)


def _ab() -> set[Link]:
    return {_inner(JrA, JrB)}


def _chain() -> set[Link]:
    return {_inner(JrA, JrB), _inner(JrB, JrD)}


def _star() -> set[Link]:
    return {_inner(JrA, JrB), _inner(JrA, JrD)}


def _triangle() -> set[Link]:
    return {_inner(JrA, JrB), _inner(JrB, JrD), _inner(JrA, JrD)}


def _request(
    features: list[Any], groups: set[Any], links: set[Link], framework: type[ComputeFramework] = PythonDictFramework
) -> dict[str, Any]:
    return {
        "features": features,
        "compute_frameworks": [framework],
        "links": links,
        "plugin_collector": PluginCollector.enabled_feature_groups(groups),
    }


def _columns(results: Any, name: str) -> list[list[str]]:
    """Every result frame carrying `name`, its values sorted: join row order is the engine's."""
    found = []
    for frame in results:
        names = frame.column_names if hasattr(frame, "column_names") else getattr(frame, "columns", frame)
        if name in names:
            found.append(sorted(str(v) for v in read_column(frame, name)))
    return sorted(found)


# Refused at prepare.

JrBothReader = _reader("JrBothReader", [_in("jr_x", JrA, side="l"), _in("jr_x", JrB, side="r")], ("jr_x",))
JrLeftReader = _reader("JrLeftReader", [AX, BB], ("jr_x",))
JrRightReader = _reader("JrRightReader", [AA, BX], ("jr_x",))
JrDownstream = _reader("JrDownstream", [_in("JrRightReader", None, None), AX], ("jr_x",))
JrKeyed = _root("JrKeyed", {"jr_dk": ["ax1", "ax2"], "jr_dd": [1, 2]})
JrLaterKeyReader = _reader("JrLaterKeyReader", [AA, BX, _in("jr_dd", JrKeyed, Index(("jr_dk",)))], ("jr_x",))
JrKeeper = _reader("JrKeeper", [AA, BB], ("jr_a",))


def _parts_root(name: str, prefix: str, parts: tuple[str, ...]) -> Any:
    """Supports 'jr_t' and returns it as the '~' parts, values tagged with `prefix`."""
    columns: dict[str, list[Any]] = {"jr_k": [1, 2], f"jr_{prefix}": [1, 2]}
    columns.update({f"jr_t~{part}": [f"{prefix}{part}x1", f"{prefix}{part}x2"] for part in parts})
    group = _root(name, columns)
    group.feature_names_supported = classmethod(lambda cls: {"jr_k", "jr_t", f"jr_{prefix}"})
    return group


JrPartsA = _parts_root("JrPartsA", "pa", ("0", "1"))
JrPartsB = _parts_root("JrPartsB", "pb", ("0", "1"))
_PARTS = {JrPartsA, JrPartsB}

JrWholeLeft = _reader("JrWholeLeft", [_in("jr_t", JrPartsA), _in("jr_pb", JrPartsB)], ("jr_t~0",))
JrWholeRight = _reader("JrWholeRight", [_in("jr_pa", JrPartsA), _in("jr_t", JrPartsB)], ("jr_t~0",))
JrWholeAndPart = _reader("JrWholeAndPart", [_in("jr_t", JrPartsA), _in("jr_t~0", JrPartsB)], ("jr_t~0",))
JrTwoParts = _reader("JrTwoParts", [_in("jr_t~0", JrPartsA), _in("jr_t~1", JrPartsB)], ("jr_t~0", "jr_t~1"))


def _parts_link() -> set[Link]:
    return {_inner(JrPartsA, JrPartsB)}


JrAsofA = _root("JrAsofA", {"jr_k": [1, 1], "jr_ts": [10, 20], "jr_aa": [1, 2]})
JrAsofB = _root("JrAsofB", {"jr_k": [1, 1], "jr_ts": [9, 19], "jr_ab": [1, 2]})
JrAsofBoth = _reader("JrAsofBoth", [_in("jr_ts", JrAsofA, side="l"), _in("jr_ts", JrAsofB, side="r")], ("jr_ts",))


def _asof() -> set[Link]:
    return {
        Link.asof(
            JoinSpec(JrAsofA, K),
            JoinSpec(JrAsofB, K),
            left_time_column="jr_ts",
            right_time_column="jr_ts",
            direction="backward",
        )
    }


JrOrders = _root("JrOrders", {"jr_id": [11, 12], "jr_customer_id": [1, 2]})
JrCustomers = _root("JrCustomers", {"jr_id": [1, 2], "jr_region_id": [7, 8], "jr_name": ["n1", "n2"]})
JrRegions = _root("JrRegions", {"jr_id": [7, 8], "jr_title": ["t1", "t2"]})


def _fk() -> set[Link]:
    return {
        _inner(JrOrders, JrCustomers, "jr_customer_id", "jr_id"),
        _inner(JrCustomers, JrRegions, "jr_region_id", "jr_id"),
    }


# Only the far table's jr_id is read; the join to reach it reads the customers' jr_id as its key.
JrFarReader = _reader(
    "JrFarReader",
    [_in("jr_id", JrRegions, None), _in("jr_name", JrCustomers, None), _in("jr_customer_id", JrOrders, None)],
    ("jr_id",),
)

# case -> (requested features, groups, links, column, clashing groups, one reader named)
REFUSED: dict[str, Callable[[], tuple[list[Any], set[Any], set[Link], str, set[str], str]]] = {
    "one_consumer_reads_both": lambda: (
        ["JrBothReader"],
        {JrA, JrB, JrBothReader},
        _ab(),
        "jr_x",
        {"JrA", "JrB"},
        "JrBothReader",
    ),
    "two_consumers": lambda: (
        ["JrLeftReader", "JrRightReader"],
        {JrA, JrB, JrLeftReader, JrRightReader},
        _ab(),
        "jr_x",
        {"JrA", "JrB"},
        "JrRightReader",
    ),
    "downstream_reader": lambda: (
        ["JrDownstream"],
        {JrA, JrB, JrRightReader, JrDownstream},
        _ab(),
        "jr_x",
        {"JrA", "JrB"},
        "JrDownstream",
    ),
    "later_join_key": lambda: (
        ["JrLaterKeyReader"],
        {JrA, JrB, JrKeyed, JrLaterKeyReader},
        _ab() | {_inner(JrA, JrKeyed, "jr_x", "jr_dk")},
        "jr_x",
        {"JrA", "JrB"},
        "JrLaterKeyReader",
    ),
    "id_of_the_far_table": lambda: (
        ["JrFarReader"],
        {JrOrders, JrCustomers, JrRegions, JrFarReader},
        _fk(),
        "jr_id",
        {"JrCustomers", "JrRegions"},
        "JrFarReader",
    ),
    "keep_index": lambda: (
        [Feature("JrKeeper", index=Index(("jr_x",)), keep_index=True), "JrRightReader"],
        {JrA, JrB, JrKeeper, JrRightReader},
        _ab(),
        "jr_x",
        {"JrA", "JrB"},
        "JrRightReader",
    ),
    "whole_name_and_one_part": lambda: (
        ["JrWholeAndPart"],
        {*_PARTS, JrWholeAndPart},
        _parts_link(),
        "jr_t",
        {"JrPartsA", "JrPartsB"},
        "JrWholeAndPart",
    ),
    "asof_time_column_read_on_both_sides": lambda: (
        ["JrAsofBoth"],
        {JrAsofA, JrAsofB, JrAsofBoth},
        _asof(),
        "jr_ts",
        {"JrAsofA", "JrAsofB"},
        "JrAsofBoth",
    ),
}


def _assert_join_error(error: ColumnCollisionError, column: str, groups: set[str], framework: str) -> None:
    message = str(error)
    assert error.reason == "join"
    assert column in message
    assert all(group in message for group in groups)
    assert "rename" in message.lower()
    assert error.feature == column
    assert set(error.feature_group.split(", ")) == groups
    assert error.compute_framework == framework


@pytest.mark.parametrize(
    ("case", "framework"),
    [(case, PythonDictFramework) for case in REFUSED]
    + [pytest.param("two_consumers", PolarsDataFrame, marks=NEEDS_POLARS)],
)
def test_reading_both_sides_is_refused_at_prepare(case: str, framework: type[ComputeFramework]) -> None:
    features, groups, links, column, clashing, reader = REFUSED[case]()

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**_request(features, groups, links, framework))

    error = raised.value
    _assert_join_error(error, column, clashing, framework.get_class_name())
    assert reader in str(error)
    assert column in {*error.planned_names, *error.inputs}
    assert error.resolving_paths
    if case in ("later_join_key", "id_of_the_far_table"):
        assert "joins they need" in str(error)


# Planned: each reader gets the side it asked for.

JrStarD = _reader("JrStarD", [AA, DX], ("jr_x",))
JrKReader = _reader("JrKReader", [_in("jr_k", JrA, side="l"), _in("jr_k", JrB, side="r")], ("jr_k",))
JrOutsideLeft = _reader("JrOutsideLeft", [_in("jr_x", JrA, None)], ("jr_x",))
JrOutsideRight = _reader("JrOutsideRight", [_in("jr_x", JrB, None)], ("jr_x",))
JrOwnLeft = _reader("JrOwnLeft", [AX, BB], ("jr_x",), replaces=True)
JrOwnRight = _reader("JrOwnRight", [AA, BX], ("jr_x",), replaces=True)
JrChainA = _reader("JrChainA", [AX, BB, DD], ("jr_x",))
JrChainB = _reader("JrChainB", [AA, BX, DD], ("jr_x",))
JrChainD = _reader("JrChainD", [AA, BB, DX], ("jr_x",))

JrFkReader = _reader(
    "JrFkReader",
    [_in("jr_id", JrOrders, None), _in("jr_name", JrCustomers, None), _in("jr_title", JrRegions, None)],
    ("jr_id", "jr_name", "jr_title"),
)

A_VALUES = ["ax1", "ax2"]
B_VALUES = ["bx1", "bx2"]
D_VALUES = ["dx1", "dx2"]

# Multi-column keys. JrMultiN holds the same rows as JrMultiM with jr_k1 and jr_k2 exchanged.
JrMultiM = _root("JrMultiM", {"jr_k1": [1, 2], "jr_k2": [3, 4], "jr_v": ["mv1", "mv2"], "jr_ma": [1, 2]})
JrMultiS = _root("JrMultiS", {"jr_k1": [1, 2], "jr_k2": [3, 4], "jr_v": ["sv1", "sv2"], "jr_sa": [1, 2]})
JrMultiN = _root("JrMultiN", {"jr_k1": [3, 4], "jr_k2": [1, 2], "jr_na": [1, 2]})
_K12 = Index(("jr_k1", "jr_k2"))
_K21 = Index(("jr_k2", "jr_k1"))
JrMultiLeft = _reader("JrMultiLeft", [_in("jr_v", JrMultiM, None), _in("jr_sa", JrMultiS, None)], ("jr_v",))
JrMultiRight = _reader("JrMultiRight", [_in("jr_ma", JrMultiM, None), _in("jr_v", JrMultiS, None)], ("jr_v",))
JrSwapLeft = _reader("JrSwapLeft", [_in("jr_k1", JrMultiM, None), _in("jr_na", JrMultiN, None)], ("jr_k1",))
JrSwapRight = _reader("JrSwapRight", [_in("jr_ma", JrMultiM, None), _in("jr_k1", JrMultiN, None)], ("jr_k1",))


def _multi() -> set[Link]:
    return {_inner(JrMultiM, JrMultiS, _K12, _K12)}


def _swapped() -> set[Link]:
    return {_inner(JrMultiM, JrMultiN, _K12, _K21)}


# Two readers with overlapping inputs over shared joins: each gets its own side.
JrViewB = _reader("JrViewB", [AA, BX, DD], ("jr_x",))
JrViewA = _reader("JrViewA", [AA, AX, DD], ("jr_x",))

# No clash: only JrViewInner reads JrRowsB, whose inner join removes a row.
JrRowsA = _root("JrRowsA", {"jr_k": [1, 2], "jr_ra": [1, 2], "jr_rp": ["p1", "p2"]})
JrRowsB = _root("JrRowsB", {"jr_k": [1], "jr_rb": [1]})
JrRowsD = _root("JrRowsD", {"jr_k": [1, 2], "jr_rd": [1, 2]})
JrViewInner = _reader("JrViewInner", [_in("jr_ra", JrRowsA), _in("jr_rb", JrRowsB), _in("jr_rd", JrRowsD)], ("jr_ra",))
JrViewAll = _reader("JrViewAll", [_in("jr_ra", JrRowsA), _in("jr_rp", JrRowsA), _in("jr_rd", JrRowsD)], ("jr_rp",))


def _views(first: Any, second: Any) -> Callable[[], Planned]:
    """Both view readers over the links (A, second side) named by `first` and `second`."""
    return lambda: (
        ["JrViewB", "JrViewA"],
        {JrA, JrB, JrD, JrViewB, JrViewA},
        {_inner(*first), _inner(*second)},
        {"JrViewB": [B_VALUES], "JrViewA": [A_VALUES]},
    )


def _row_views(second: Any) -> Callable[[], Planned]:
    return lambda: (
        ["JrViewInner", "JrViewAll"],
        {JrRowsA, JrRowsB, JrRowsD, JrViewInner, JrViewAll},
        {_inner(JrRowsA, JrRowsB), _inner(*second)},
        {"JrViewInner": [["1"]], "JrViewAll": [["p1", "p2"]]},
    )


# case -> (requested features, groups, links, {column: values of each result frame carrying it})
Planned = tuple[list[Any], set[Any], set[Link], dict[str, list[list[str]]]]


def _one(reader: Any, groups: set[Any], links: set[Link], values: list[str]) -> Planned:
    name = reader.get_class_name()
    return [name], {*groups, reader}, links, {name: [values]}


PLANNED: dict[str, Callable[[], Planned]] = {
    "two_consumers_with_own_joins": lambda: (
        ["JrLeftReader", "JrStarD"],
        {JrA, JrB, JrD, JrLeftReader, JrStarD},
        _star(),
        {"JrLeftReader": [A_VALUES], "JrStarD": [D_VALUES]},
    ),
    "outside_reader_of_the_left_side": lambda: (
        ["JrRightReader", "JrOutsideLeft"],
        {JrA, JrB, JrRightReader, JrOutsideLeft},
        _ab(),
        {"JrRightReader": [B_VALUES], "JrOutsideLeft": [A_VALUES]},
    ),
    "outside_reader_of_the_right_side": lambda: (
        ["JrLeftReader", "JrOutsideRight"],
        {JrA, JrB, JrLeftReader, JrOutsideRight},
        _ab(),
        {"JrLeftReader": [A_VALUES], "JrOutsideRight": [B_VALUES]},
    ),
    "direct_request_of_the_left_side": lambda: (
        ["JrRightReader", Feature("jr_x", feature_group=JrA)],
        {JrA, JrB, JrRightReader},
        _ab(),
        {"JrRightReader": [B_VALUES], "jr_x": [A_VALUES]},
    ),
    "direct_request_of_the_right_side": lambda: (
        ["JrLeftReader", Feature("jr_x", feature_group=JrB)],
        {JrA, JrB, JrLeftReader},
        _ab(),
        {"JrLeftReader": [A_VALUES], "jr_x": [B_VALUES]},
    ),
    "equi_key_read_on_both_sides": lambda: _one(JrKReader, {JrA, JrB}, _ab(), ["1", "2"]),
    "fk_chain": lambda: _one(
        JrFkReader,
        {JrOrders, JrCustomers, JrRegions},
        _fk(),
        ["11|n1|t1", "12|n2|t2"],
    ),
    "chain_read_first": lambda: _one(JrChainA, {JrA, JrB, JrD}, _chain(), A_VALUES),
    "chain_read_middle": lambda: _one(JrChainB, {JrA, JrB, JrD}, _chain(), B_VALUES),
    "chain_read_last": lambda: _one(JrChainD, {JrA, JrB, JrD}, _chain(), D_VALUES),
    "star_read_hub": lambda: _one(JrChainA, {JrA, JrB, JrD}, _star(), A_VALUES),
    "star_read_first_spoke": lambda: _one(JrChainB, {JrA, JrB, JrD}, _star(), B_VALUES),
    "star_read_second_spoke": lambda: _one(JrChainD, {JrA, JrB, JrD}, _star(), D_VALUES),
    "own_frame_consumer_read_left": lambda: _one(JrOwnLeft, {JrA, JrB}, _ab(), A_VALUES),
    "own_frame_consumer_read_right": lambda: _one(JrOwnRight, {JrA, JrB}, _ab(), B_VALUES),
    "parts_of_the_left_side": lambda: _one(JrWholeLeft, _PARTS, _parts_link(), ["pa0x1", "pa0x2"]),
    "parts_of_the_right_side": lambda: _one(JrWholeRight, _PARTS, _parts_link(), ["pb0x1", "pb0x2"]),
    "one_part_from_each_side": lambda: _one(JrTwoParts, _PARTS, _parts_link(), ["pa0x1|pb1x1", "pa0x2|pb1x2"]),
    "multi_key_read_left": lambda: _one(JrMultiLeft, {JrMultiM, JrMultiS}, _multi(), ["mv1", "mv2"]),
    "multi_key_read_right": lambda: _one(JrMultiRight, {JrMultiM, JrMultiS}, _multi(), ["sv1", "sv2"]),
    "swapped_multi_key_read_left": lambda: _one(JrSwapLeft, {JrMultiM, JrMultiN}, _swapped(), ["1", "2"]),
    "swapped_multi_key_read_right": lambda: _one(JrSwapRight, {JrMultiM, JrMultiN}, _swapped(), ["3", "4"]),
    "two_views_links_ab_ad": _views((JrA, JrB), (JrA, JrD)),
    "two_views_links_ab_da": _views((JrA, JrB), (JrD, JrA)),
    "two_views_links_ba_ad": _views((JrB, JrA), (JrA, JrD)),
    "two_views_links_ba_da": _views((JrB, JrA), (JrD, JrA)),
    "two_views_row_loss_links_ab_ad": _row_views((JrRowsA, JrRowsD)),
    "two_views_row_loss_links_ab_da": _row_views((JrRowsD, JrRowsA)),
}


@pytest.mark.parametrize(
    ("case", "framework"),
    [
        pytest.param(case, framework, id=f"{case}-{label}", marks=marks)
        for case in PLANNED
        for framework, label, marks in ((PythonDictFramework, "dict", ()), (PolarsDataFrame, "polars", NEEDS_POLARS))
        # Polars drops the right key columns of a multi-column join with differently named keys.
        if (case, framework) != ("swapped_multi_key_read_right", PolarsDataFrame)
    ],
)
def test_each_reader_gets_the_side_it_asked_for(case: str, framework: type[ComputeFramework]) -> None:
    features, groups, links, expected = PLANNED[case]()

    results = mloda.run_all(**_request(features, groups, links, framework))

    assert {column: _columns(results, column) for column in expected} == expected


LINKS: dict[str, Callable[[], Link]] = {
    "inner_ba": lambda: Link.inner(JoinSpec(JrB, K), JoinSpec(JrA, K)),
    "left_ba": lambda: Link.left(JoinSpec(JrB, K), JoinSpec(JrA, K)),
    "right_ab": lambda: Link.right(JoinSpec(JrA, K), JoinSpec(JrB, K)),
    "right_ba": lambda: Link.right(JoinSpec(JrB, K), JoinSpec(JrA, K)),
}


@FRAMEWORKS
@pytest.mark.parametrize(("reader", "values"), [(JrLeftReader, A_VALUES), (JrRightReader, B_VALUES)], ids=["a", "b"])
@pytest.mark.parametrize("link", list(LINKS))
def test_the_declared_side_order_does_not_change_the_side_read(
    link: str, reader: Any, values: list[str], framework: type[ComputeFramework]
) -> None:
    name = reader.get_class_name()

    results = mloda.run_all(**_request([name], {JrA, JrB, reader}, {LINKS[link]()}, framework))

    assert _columns(results, name) == [values]


# Cross-framework: the sides live on different engines.

JrPolarsSide = _root("JrPolarsSide", {"jr_k": [1, 2], "jr_x": ["px1", "px2"], "jr_p": [1, 2]}, {PolarsDataFrame})
JrDictSide = _root("JrDictSide", {"jr_k": [1, 2], "jr_x": ["qx1", "qx2"], "jr_q": [1, 2]}, {PythonDictFramework})
JrCrossLeft = _reader("JrCrossLeft", [_in("jr_x", JrPolarsSide), _in("jr_q", JrDictSide)], ("jr_x",))
JrCrossRight = _reader("JrCrossRight", [_in("jr_p", JrPolarsSide), _in("jr_x", JrDictSide)], ("jr_x",))


@NEEDS_POLARS
@pytest.mark.parametrize(
    ("reader", "values"), [(JrCrossLeft, ["px1", "px2"]), (JrCrossRight, ["qx1", "qx2"])], ids=["left", "right"]
)
def test_a_cross_framework_join_hands_over_the_side_read(reader: Any, values: list[str]) -> None:
    name = reader.get_class_name()
    request = _request([name], {JrPolarsSide, JrDictSide, reader}, {_inner(JrPolarsSide, JrDictSide)})
    request["compute_frameworks"] = [PythonDictFramework, PolarsDataFrame]

    results = mloda.run_all(**request)

    assert _columns(results, name) == [values]


# keep_index reads the kept column from the root it was injected into.


@FRAMEWORKS
@pytest.mark.parametrize(
    ("reader", "values"),
    # JrKeeper reads no jr_x, so it is injected into JrA, the first root that has it.
    [(JrLeftReader, A_VALUES), (JrRightReader, B_VALUES), (JrKeeper, A_VALUES)],
    ids=["read_left", "read_right", "injected"],
)
def test_keep_index_returns_the_side_read(reader: Any, values: list[str], framework: type[ComputeFramework]) -> None:
    name = reader.get_class_name()
    requested = Feature(name, index=Index(("jr_x",)), keep_index=True)

    results = mloda.run_all(**_request([requested], {JrA, JrB, reader}, _ab(), framework))

    assert _columns(results, "jr_x") == [values]


# Self-join: every column clashes. jr_mgr joins jr_id, so row 'l' matches row id=2 as 'r'.

JrStaff = _root("JrStaff", {"jr_id": [1, 2], "jr_mgr": [2, 2], "jr_n": ["n1", "n2"], "jr_m": [7, 8]})
_MGR = Index(("jr_mgr",))
_ID = Index(("jr_id",))


def _self_reader(name: str, left: str, right: str) -> Any:
    inputs = [_in(left, None, _MGR, side="l"), _in(right, None, _ID, side="r")]
    return _reader(name, inputs, (left, right))


JrSelfNM = _self_reader("JrSelfNM", "jr_n", "jr_m")
JrSelfMN = _self_reader("JrSelfMN", "jr_m", "jr_n")
JrSelfIdN = _self_reader("JrSelfIdN", "jr_id", "jr_n")
JrSelfNId = _self_reader("JrSelfNId", "jr_n", "jr_id")


@pytest.mark.parametrize(
    ("framework", "reader", "values"),
    [
        (PythonDictFramework, JrSelfNM, ["n1|8", "n2|8"]),
        (PythonDictFramework, JrSelfMN, ["7|n2", "8|n2"]),
        (PythonDictFramework, JrSelfIdN, ["1|n2", "2|n2"]),
        (PythonDictFramework, JrSelfNId, ["n1|2", "n2|2"]),
        pytest.param(PolarsDataFrame, JrSelfIdN, ["1|n2", "2|n2"], marks=NEEDS_POLARS),
        pytest.param(PolarsDataFrame, JrSelfNId, ["n1|2", "n2|2"], marks=NEEDS_POLARS),
    ],
    ids=["dict-n_m", "dict-m_n", "dict-id_n", "dict-n_id", "polars-id_n", "polars-n_id"],
)
def test_a_self_join_reads_each_side(framework: type[ComputeFramework], reader: Any, values: list[str]) -> None:
    name = reader.get_class_name()
    link = Link(
        "inner",
        JoinSpec(JrStaff, "jr_mgr"),
        JoinSpec(JrStaff, "jr_id"),
        left_discriminator={"side": "l"},
        right_discriminator={"side": "r"},
    )

    results = mloda.run_all(**_request([name], {JrStaff, reader}, {link}, framework))

    assert _columns(results, name) == [values]


# An engine that cannot list its columns can neither drop nor rename the losing one.

JrOrderIdReader = _reader(
    "JrOrderIdReader", [_in("jr_id", JrOrders, None), _in("jr_name", JrCustomers, None)], ("jr_id", "jr_name")
)


@pytest.mark.parametrize(
    ("reader", "groups", "link", "column"),
    [
        (JrLeftReader, {JrA, JrB}, lambda: _inner(JrA, JrB), "jr_x"),
        (
            JrOrderIdReader,
            {JrOrders, JrCustomers},
            lambda: _inner(JrOrders, JrCustomers, "jr_customer_id", "jr_id"),
            "jr_id",
        ),
    ],
    ids=["drop", "rename_link_key"],
)
def test_an_engine_without_column_names_refuses_a_side_it_cannot_drop_or_rename(
    reader: Any, groups: set[Any], link: Callable[[], Link], column: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(PythonDictMergeEngine, "get_column_names", lambda self, data: None)

    with pytest.raises(ValueError) as raised:
        mloda.run_all(**_request([reader.get_class_name()], {*groups, reader}, {link()}))

    message = str(raised.value)
    assert all(part in message for part in ("PythonDictMergeEngine", "get_column_names", column))


JrUnmatchedOrders = _root("JrUnmatchedOrders", {"jr_id": [11, 12], "jr_customer_id": [3, 4]})
JrUnmatchedReader = _reader(
    "JrUnmatchedReader",
    [_in("jr_id", JrUnmatchedOrders, None), _in("jr_name", JrCustomers, None)],
    ("jr_id", "jr_name"),
)


def test_a_renamed_link_key_with_no_matching_rows_stays_an_empty_result() -> None:
    link = _inner(JrUnmatchedOrders, JrCustomers, "jr_customer_id", "jr_id")
    groups = {JrUnmatchedOrders, JrCustomers, JrUnmatchedReader}

    results = mloda.run_all(**_request(["JrUnmatchedReader"], groups, {link}))

    assert _columns(results, "JrUnmatchedReader") == [[]]


# Undecided: the plan cannot tell the side, so the join checks the frames at run time.

JrTriangleA = _reader("JrTriangleA", [AX, BB, DD], ("jr_x",))
JrTriangleB = _reader("JrTriangleB", [AA, BX, DD], ("jr_x",))
JrTriangleD = _reader("JrTriangleD", [AA, BB, DX], ("jr_x",))

JrUpstream = _root("JrUpstream", {"jr_k": [1, 2], "jr_x": ["rx1", "rx2"]})


def _derived(name: str) -> Any:
    group = _reader(name, [_in("jr_x", JrUpstream), _in("jr_k", JrUpstream)], ("jr_x",))
    group.index_columns = classmethod(lambda cls: [K])
    return group


JrBranchOne = _derived("JrBranchOne")
JrBranchTwo = _derived("JrBranchTwo")
JrDiamondReader = _reader(
    "JrDiamondReader",
    [_in("JrBranchOne", JrBranchOne), _in("JrBranchTwo", JrBranchTwo), _in("jr_x", JrUpstream)],
    ("jr_x",),
)


def _own_branch(name: str) -> Any:
    """A replaces_rows() branch: its own frame, which still returns the upstream jr_x."""

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        return {"jr_k": read_column(data, "jr_k"), "jr_x": read_column(data, "jr_x"), name: [1, 2]}

    group = _reader(name, [_in("jr_x", JrUpstream), _in("jr_k", JrUpstream)], ("jr_x",), replaces=True)
    group.calculate_feature = classmethod(calculate_feature)
    group.index_columns = classmethod(lambda cls: [K])
    return group


JrOwnBranchOne = _own_branch("JrOwnBranchOne")
JrOwnBranchTwo = _own_branch("JrOwnBranchTwo")
JrTwoFrameReader = _reader(
    "JrTwoFrameReader",
    [_in("JrOwnBranchOne", JrOwnBranchOne), _in("JrOwnBranchTwo", JrOwnBranchTwo), _in("jr_x", JrUpstream)],
    ("jr_x",),
)


def _keyed_branch(name: str, key: str, extra: tuple[Input, ...] = ()) -> Any:
    """A branch on the upstream frame that writes its own copy of the key under `key`."""

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        return append_column(append_column(data, key, read_column(data, "jr_k")), name, [1, 2])

    group = _reader(name, [_in("jr_x", JrUpstream), _in("jr_k", JrUpstream), *extra], ("jr_x",))
    group.calculate_feature = classmethod(calculate_feature)
    group.index_columns = classmethod(lambda cls: [Index((key,))])
    return group


JrKeyOne = _keyed_branch("JrKeyOne", "jr_k_one")
JrKeyTwo = _keyed_branch("JrKeyTwo", "jr_k_two")


def _keyed_link() -> Link:
    return _inner(JrKeyOne, JrKeyTwo, "jr_k_one", "jr_k_two")


JrKeyReader = _reader(
    "JrKeyReader", [_in("JrKeyOne", JrKeyOne), _in("JrKeyTwo", JrKeyTwo), _in("jr_x", JrUpstream)], ("jr_x",)
)
JrOtherX = _root("JrOtherX", {"jr_k": [1, 2], "jr_x": ["ox1", "ox2"], "jr_o": [1, 2]})
JrLateOne = _keyed_branch("JrLateOne", "jr_k_one", (_in("jr_o", JrOtherX),))
JrLateTwo = _keyed_branch("JrLateTwo", "jr_k_two", (_in("jr_o", JrOtherX),))
JrDroppedReader = _reader(
    "JrDroppedReader", [_in("JrLateOne", JrLateOne), _in("JrLateTwo", JrLateTwo), _in("jr_x", JrUpstream)], ("jr_x",)
)

# case -> (reader, groups, links, clashing groups)
UNDECIDED: dict[str, Callable[[], tuple[str, set[Any], set[Link], set[str]]]] = {
    "triangle_read_a": lambda: ("JrTriangleA", {JrA, JrB, JrD, JrTriangleA}, _triangle(), {"JrB", "JrD"}),
    "triangle_read_b": lambda: ("JrTriangleB", {JrA, JrB, JrD, JrTriangleB}, _triangle(), {"JrA", "JrD"}),
    "triangle_read_d": lambda: ("JrTriangleD", {JrA, JrB, JrD, JrTriangleD}, _triangle(), {"JrA", "JrB"}),
    "shared_upstream_column_on_two_frames": lambda: (
        "JrTwoFrameReader",
        {JrUpstream, JrOwnBranchOne, JrOwnBranchTwo, JrTwoFrameReader},
        {_inner(JrOwnBranchOne, JrOwnBranchTwo), _inner(JrUpstream, JrOwnBranchOne)},
        {"JrOwnBranchOne", "JrOwnBranchTwo"},
    ),
    # The join with JrOtherX drops its jr_x, then the frame merges with itself.
    "column_dropped_by_an_earlier_join": lambda: (
        "JrDroppedReader",
        {JrUpstream, JrOtherX, JrLateOne, JrLateTwo, JrDroppedReader},
        {_inner(JrUpstream, JrOtherX), _inner(JrLateOne, JrLateTwo, "jr_k_one", "jr_k_two")},
        {"JrLateOne", "JrLateTwo"},
    ),
}


@pytest.mark.parametrize(
    ("reader", "branches", "link"),
    [
        (JrDiamondReader, {JrBranchOne, JrBranchTwo}, lambda: _inner(JrBranchOne, JrBranchTwo)),
        (JrKeyReader, {JrKeyOne, JrKeyTwo}, _keyed_link),
    ],
    ids=["same_named_keys", "differently_named_keys"],
)
def test_a_shared_upstream_column_on_one_frame_is_read_as_one_column(
    reader: Any, branches: set[Any], link: Callable[[], Link]
) -> None:
    name = reader.get_class_name()

    results = mloda.run_all(**_request([name], {JrUpstream, *branches, reader}, {link()}))

    assert _columns(results, name) == [["rx1", "rx2"]]


@pytest.mark.parametrize("case", list(UNDECIDED))
def test_an_undecided_read_is_refused_when_the_join_runs(case: str) -> None:
    reader, groups, links, clashing = UNDECIDED[case]()
    request = _request([reader], groups, links)
    mloda.prepare(**request)

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.run_all(**request)

    _assert_join_error(raised.value, "jr_x", clashing, "PythonDictFramework")


JrPlainB = _root("JrPlainB", {"jr_k": [1, 2], "jr_b": [1, 2]})
JrPlainD = _root("JrPlainD", {"jr_k": [1, 2], "jr_d": [1, 2]})
JrLoneX = _reader("JrLoneX", [AX, _in("jr_b", JrPlainB), _in("jr_d", JrPlainD)], ("jr_x",))


@FRAMEWORKS
def test_an_undecided_read_passes_when_only_one_frame_holds_the_column(framework: type[ComputeFramework]) -> None:
    links = {_inner(JrA, JrPlainB), _inner(JrPlainB, JrPlainD), _inner(JrA, JrPlainD)}

    results = mloda.run_all(**_request(["JrLoneX"], {JrA, JrPlainB, JrPlainD, JrLoneX}, links, framework))

    assert _columns(results, "JrLoneX") == [A_VALUES]


def test_the_run_time_refusal_survives_multiprocessing(flight_server: Any) -> None:
    reader, groups, links, clashing = UNDECIDED["triangle_read_b"]()

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.run_all(
            **_request([reader], groups, links),
            parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            flight_server=flight_server,
        )

    _assert_join_error(raised.value, "jr_x", clashing, "PythonDictFramework")
    assert "jr_x" in {*raised.value.planned_names, *raised.value.inputs}


# A global filter on the clashing column: distinct values per side, and the same key survives on both.

JrNumA = _root("JrNumA", {"jr_k": [1, 2], "jr_v": [5, 50], "jr_na": [1, 2]})
JrNumB = _root("JrNumB", {"jr_k": [1, 2], "jr_v": [6, 60], "jr_nb": [1, 2]})
JrNumLeft = _reader("JrNumLeft", [_in("jr_v", JrNumA), _in("jr_nb", JrNumB)], ("jr_v",))
JrNumRight = _reader("JrNumRight", [_in("jr_na", JrNumA), _in("jr_v", JrNumB)], ("jr_v",))
JrNumNeither = _reader("JrNumNeither", [_in("jr_na", JrNumA), _in("jr_nb", JrNumB)], ("jr_na",))


@FRAMEWORKS
@pytest.mark.parametrize(
    ("reader", "values"),
    [(JrNumLeft, ["50"]), (JrNumRight, ["60"]), (JrNumNeither, ["2"])],
    ids=["read_left", "read_right", "read_neither"],
)
def test_a_global_filter_on_a_clashing_column_filters_the_side_read(
    reader: Any, values: list[str], framework: type[ComputeFramework]
) -> None:
    name = reader.get_class_name()
    global_filter = GlobalFilter()
    global_filter.add_filter("jr_v", "min", {"value": 10})

    results = mloda.run_all(
        **_request([name], {JrNumA, JrNumB, reader}, {_inner(JrNumA, JrNumB)}, framework), global_filter=global_filter
    )

    assert _columns(results, name) == [values]


# Append and union stack a same-named column.


@FRAMEWORKS
@pytest.mark.parametrize("jointype", [Link.append, Link.union], ids=["append", "union"])
def test_append_and_union_still_stack_a_same_named_column(
    jointype: Callable[..., Link], framework: type[ComputeFramework]
) -> None:
    link = jointype(JoinSpec(JrA, K), JoinSpec(JrB, K))

    results = mloda.run_all(**_request(["JrLeftReader"], {JrA, JrB, JrLeftReader}, {link}, framework))

    assert _columns(results, "JrLeftReader") == [["ax1", "ax2", "bx1", "bx2"]]


# A key renamed to a helper for the merge is named as the user knows it.

JrTextTimes = _root("JrTextTimes", {"jr_k": [1, 1], "jr_ts": ["2024-01-02", "2024-01-05"], "jr_ta": [1, 2]})
JrRealTimes = _root(
    "JrRealTimes", {"jr_k": [1, 1], "jr_ts": [datetime(2024, 1, 1), datetime(2024, 1, 4)], "jr_tb": [1, 2]}
)
JrTimeReader = _reader("JrTimeReader", [_in("jr_ta", JrTextTimes), _in("jr_ts", JrRealTimes)], ("jr_ts",))

JrNaive = _root("JrNaive", {"jr_w": ["a", "b"], "jr_lw": [datetime(2024, 1, 1), datetime(2024, 1, 2)]})
JrAware = _root(
    "JrAware",
    {"jr_w": [datetime(2024, 1, d, tzinfo=UTC) for d in (1, 2)], "jr_av": [1, 2]},
)
JrZoneReader = _reader("JrZoneReader", [_in("jr_w", JrNaive, None), _in("jr_av", JrAware, None)], ("jr_w",))


@FRAMEWORKS
@pytest.mark.parametrize(
    ("reader", "groups", "link", "column"),
    [
        (
            JrTimeReader,
            {JrTextTimes, JrRealTimes},
            lambda: Link.asof(
                JoinSpec(JrTextTimes, K),
                JoinSpec(JrRealTimes, K),
                left_time_column="jr_ts",
                right_time_column="jr_ts",
                direction="backward",
            ),
            "jr_ts",
        ),
        (JrZoneReader, {JrNaive, JrAware}, lambda: _inner(JrNaive, JrAware, "jr_lw", "jr_w"), "jr_w"),
    ],
    ids=["asof_text_time", "naive_and_aware_key"],
)
def test_a_merge_error_names_the_column_not_its_helper(
    reader: Any, groups: set[Any], link: Callable[[], Link], column: str, framework: type[ComputeFramework]
) -> None:
    with pytest.raises(ValueError) as raised:
        mloda.run_all(**_request([reader.get_class_name()], {*groups, reader}, {link()}, framework))

    assert column in str(raised.value)
    assert "__mloda_join" not in str(raised.value)


# Planning cost: one reader over a chain of groups.

JR_CHAIN = [_root(f"JrLink{i}", {"jr_k": [1], f"jr_c{i}": [i]}) for i in range(10)]
JrChain5 = _reader("JrChain5", [_in(f"jr_c{i}", JR_CHAIN[i]) for i in range(5)], ("jr_c0",))
JrChain10 = _reader("JrChain10", [_in(f"jr_c{i}", JR_CHAIN[i]) for i in range(10)], ("jr_c0",))
# Doubling the chain: cubic work is 8 times, the bound leaves room above it.
MAX_CALL_RATIO_FOR_DOUBLED_CHAIN = 12


def test_stamping_work_does_not_explode_with_the_chain_length(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def counted(steps: Any, graph: Any) -> None:
        profiler = cProfile.Profile()
        profiler.runcall(stamp_join_reads, steps, graph)
        calls.append(int(pstats.Stats(profiler).total_calls))  # type: ignore[attr-defined]

    monkeypatch.setattr("mloda.core.prepare.execution_plan.stamp_join_reads", counted)

    for size, reader in ((5, JrChain5), (10, JrChain10)):
        links = {_inner(JR_CHAIN[i], JR_CHAIN[i + 1]) for i in range(size - 1)}
        mloda.prepare(**_request([reader.get_class_name()], {*JR_CHAIN[:size], reader}, links))

    at_base, at_double = calls
    assert at_double < MAX_CALL_RATIO_FOR_DOUBLED_CHAIN * at_base, f"calls at 5: {at_base}, at 10: {at_double}"
