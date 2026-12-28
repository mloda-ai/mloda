"""Every reader (a feature group with several inputs) gets the rows of its own joins."""

from typing import Any, ClassVar, NamedTuple, cast

import pytest

from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import Feature, FeatureName, Index, JoinSpec, Link, Options, ParallelizationMode, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame  # noqa: F401
from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable  # noqa: F401
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (  # noqa: F401
    PythonDictFramework,
)
from tests.helpers.frame_records import records_from_frame


PANDAS = "PandasDataFrame"
POLARS = pytest.param(
    "PolarsDataFrame",
    marks=pytest.mark.skipif(not PolarsDataFrame.is_available(), reason="Polars is not installed."),
)
FRAMEWORKS = ["PandasDataFrame", POLARS, "PyArrowTable", "PythonDictFramework"]
# PyArrow has no union, and append needs equal schemas.
STACK_FRAMEWORKS = ["PandasDataFrame", POLARS, "PythonDictFramework"]


class _RjSource(DataCreatorFeatureGroup):
    """Returns only the requested columns of TABLE, so a key nobody asked for is missing."""

    TABLE: ClassVar[dict[str, list[Any]]] = {}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(cls.TABLE)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        requested = {str(name) for name in features.get_all_names()}
        return {column: list(values) for column, values in cls.TABLE.items() if column in requested}


class RjLeft(_RjSource):
    TABLE = {"rj_a": [1, 2, 3], "rj_b": [3, 1, 9], "rj_t": [5, 6, 7], "rj_lv": ["l1", "l2", "l3"]}


class RjLeftSub(RjLeft):
    pass


class RjRight(_RjSource):
    TABLE = {
        "rj_ra": [1, 2, 4],
        "rj_rb": [1, 3, 5],
        "rj_rt": [1, 2, 3],
        "rj_rv": ["r1", "r2", "r3"],
        "rj_rw": ["s1", "s2", "s3"],
    }


class RjThird(_RjSource):
    TABLE = {"rj_xa": [1, 2, 3], "rj_xv": ["x1", "x2", "x3"]}


class RjJan(_RjSource):
    TABLE = {"rj_jan_id": [1, 2], "rj_jan_v": [10, 20]}


class RjFeb(_RjSource):
    TABLE = {"rj_feb_id": [3, 4], "rj_feb_v": [30, 40]}


class RjMar(_RjSource):
    TABLE = {"rj_mar_id": [5, 6], "rj_mar_v": [50, 60]}


class RjNames(_RjSource):
    TABLE = {"rj_nam_id": [1, 2, 3], "rj_nam_v": ["n1", "n2", "n3"]}


class RjFact(_RjSource):
    TABLE = {"rj_k": [1, 2], "rj_v": ["v1", "v2"]}


class RjAggBase(_RjSource):
    pass


class RjSumAgg(RjAggBase):
    TABLE = {"rj_sk": [1, 2]}


class RjCountAgg(RjAggBase):
    TABLE = {"rj_ck": [2, 1]}


class _In(NamedTuple):
    name: str
    link: Link | None = None
    key: str | None = None
    options: dict[str, Any] | None = None


def _feature(spec: _In) -> Feature:
    index = None if spec.key is None else Index((spec.key,))
    return Feature(spec.name, options=spec.options, link=spec.link, index=index)


def _cell(value: Any) -> str:
    """One text per value on every backend: nulls are '-', floats from null filling are ints."""
    if value is None or value != value:
        return "-"
    return str(int(value)) if isinstance(value, float) else str(value)


def _joined(data: Any, columns: tuple[str, ...]) -> list[str]:
    return ["|".join(_cell(row[column]) for column in columns) for row in records_from_frame(data)]


class _RjReader(FeatureGroup):
    """Reads INPUTS and emits one text per row of the SHOWS columns."""

    INPUTS: ClassVar[tuple[_In, ...]] = ()
    SHOWS: ClassVar[tuple[str, ...]] = ()

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {_feature(spec) for spec in self.INPUTS}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): _joined(data, cls.SHOWS)}


def _reader(class_name: str, shows: tuple[str, ...], *inputs: _In) -> type[_RjReader]:
    namespace = {"INPUTS": inputs, "SHOWS": shows, "__module__": __name__}
    return cast(type[_RjReader], type(class_name, (_RjReader,), namespace))


def _run(
    requests: list[str],
    groups: set[type[FeatureGroup]],
    links: set[Link] | None,
    framework: str,
    modes: set[ParallelizationMode] | None = None,
    flight_server: Any = None,
) -> dict[str, list[str]]:
    result = mloda.run_all(
        [Feature(name) for name in requests],
        links=links,
        compute_frameworks=[framework],
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
        parallelization_modes=modes or {ParallelizationMode.SYNC},
        flight_server=flight_server,
    )
    values: dict[str, list[str]] = {}
    for frame in result:
        rows = records_from_frame(frame)
        for name in requests:
            found = [row[name] for row in rows if name in row]
            if found:
                values[name] = sorted(found)
    return values


def _ordered(names: list[str], reverse: bool) -> list[str]:
    return names[::-1] if reverse else names


_STACK_LINKS = {
    kind: factory(JoinSpec(RjJan, "rj_jan_id"), JoinSpec(RjFeb, "rj_feb_id"))
    for kind, factory in (("append", Link.append), ("union", Link.union))
}
_NAMES_LINKS = {
    join: factory(JoinSpec(RjJan, "rj_jan_id"), JoinSpec(RjNames, "rj_nam_id"))
    for join, factory in (("left", Link.left), ("inner", Link.inner))
}

_STACK_INPUTS = (_In("rj_jan_v", key="rj_jan_id"), _In("rj_feb_v", key="rj_feb_id"))

RjJanOnly = _reader("RjJanOnly", ("rj_jan_v",), _In("rj_jan_v"))
RjJanOnlyIndexed = _reader("RjJanOnlyIndexed", ("rj_jan_v",), _In("rj_jan_v", key="rj_jan_id"))
RjStack = _reader("RjStack", ("rj_jan_v", "rj_feb_v"), *_STACK_INPUTS)
RjStackNames = _reader("RjStackNames", ("rj_jan_v", "rj_feb_v", "rj_nam_v"), *_STACK_INPUTS, _In("rj_nam_v"))
RjJanNames = _reader("RjJanNames", ("rj_jan_v", "rj_nam_v"), _In("rj_jan_v"), _In("rj_nam_v"))

_STACK_GROUPS: set[type[FeatureGroup]] = {
    RjJan,
    RjFeb,
    RjNames,
    RjJanOnly,
    RjJanOnlyIndexed,
    RjStack,
    RjStackNames,
    RjJanNames,
}

_STACK_ROWS = {
    "RjJanOnly": ["10", "20"],
    "RjJanOnlyIndexed": ["10", "20"],
    "RjStack": sorted(["10|-", "20|-", "-|30", "-|40"]),
    "RjStackNames": sorted(["10|-|n1", "20|-|n2", "-|30|-", "-|40|-"]),
    "RjJanNames": ["10|n1", "20|n2"],
}


def _assert_stack_run(requests: list[str], kind: str, framework: str) -> None:
    got = _run(requests, _STACK_GROUPS, {_STACK_LINKS[kind], _NAMES_LINKS["left"]}, framework)
    assert got == {name: _STACK_ROWS[name] for name in requests}


@pytest.mark.parametrize("framework", STACK_FRAMEWORKS)
@pytest.mark.parametrize("kind", ["append", "union"])
@pytest.mark.parametrize("january", ["RjJanOnly", "RjJanOnlyIndexed"])
@pytest.mark.parametrize("reverse", [False, True], ids=["january_first", "stack_first"])
def test_january_reader_next_to_a_stack_reads_january_only(
    framework: str, kind: str, january: str, reverse: bool
) -> None:
    _assert_stack_run(_ordered([january, "RjStack"], reverse), kind, framework)


@pytest.mark.parametrize("framework", STACK_FRAMEWORKS)
@pytest.mark.parametrize("kind", ["append", "union"])
@pytest.mark.parametrize(
    "join, rows",
    [("left", _STACK_ROWS["RjStackNames"]), ("inner", ["10|-|n1", "20|-|n2"])],
    ids=["left", "inner"],
)
def test_stack_joined_with_names_alone(framework: str, kind: str, join: str, rows: list[str]) -> None:
    got = _run(["RjStackNames"], _STACK_GROUPS, {_STACK_LINKS[kind], _NAMES_LINKS[join]}, framework)

    assert got == {"RjStackNames": rows}


@pytest.mark.parametrize("framework", STACK_FRAMEWORKS)
@pytest.mark.parametrize("kind", ["append", "union"])
@pytest.mark.parametrize(
    "join, rows",
    [("left", _STACK_ROWS["RjStackNames"]), ("inner", ["10|-|n1", "20|-|n2"])],
    ids=["left", "inner"],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "backward"])
def test_stack_joined_with_names_next_to_other_readers(
    framework: str, kind: str, join: str, rows: list[str], reverse: bool
) -> None:
    requests = _ordered(["RjStackNames", "RjStack", "RjJanNames", "RjJanOnly"], reverse)
    expected = {**_STACK_ROWS, "RjStackNames": rows}

    got = _run(requests, _STACK_GROUPS, {_STACK_LINKS[kind], _NAMES_LINKS[join]}, framework)

    assert got == {name: expected[name] for name in requests}


_MONTHS: dict[str, tuple[type[FeatureGroup], str]] = {
    "jan": (RjJan, "rj_jan_id"),
    "feb": (RjFeb, "rj_feb_id"),
    "mar": (RjMar, "rj_mar_id"),
}
_MAR_INPUT = _In("rj_mar_v", key="rj_mar_id")

RjStackJanMar = _reader("RjStackJanMar", ("rj_jan_v", "rj_mar_v"), _STACK_INPUTS[0], _MAR_INPUT)
RjStackQuarter = _reader("RjStackQuarter", ("rj_jan_v", "rj_feb_v", "rj_mar_v"), *_STACK_INPUTS, _MAR_INPUT)

_QUARTER_ROWS = {
    "RjStack": _STACK_ROWS["RjStack"],
    "RjStackJanMar": sorted(["10|-", "20|-", "-|50", "-|60"]),
    "RjStackQuarter": sorted(["10|-|-", "20|-|-", "-|30|-", "-|40|-", "-|-|50", "-|-|60"]),
}


@pytest.mark.parametrize("framework", STACK_FRAMEWORKS)
@pytest.mark.parametrize("kind", ["append", "union"])
@pytest.mark.parametrize(
    "pairs, others",
    [
        ((("jan", "feb"), ("mar", "jan")), ["RjStackJanMar"]),
        ((("feb", "jan"), ("jan", "mar")), ["RjStack"]),
        ((("feb", "jan"), ("jan", "mar")), ["RjStack", "RjStackJanMar"]),
    ],
    ids=["next_to_jan_mar", "next_to_jan_feb", "next_to_both"],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["quarter_first", "quarter_last"])
def test_three_stacked_months_next_to_a_stack_of_two(
    framework: str, kind: str, pairs: tuple[tuple[str, str], ...], others: list[str], reverse: bool
) -> None:
    factory = {"append": Link.append, "union": Link.union}[kind]
    links = {factory(JoinSpec(*_MONTHS[left]), JoinSpec(*_MONTHS[right])) for left, right in pairs}
    requests = _ordered(["RjStackQuarter", *others], reverse)

    got = _run(requests, {RjJan, RjFeb, RjMar, RjStack, RjStackJanMar, RjStackQuarter}, links, framework)

    assert got == {name: _QUARTER_ROWS[name] for name in requests}


def _own_stack_reader(class_name: str, link: Link) -> type[_RjReader]:
    january, february = _STACK_INPUTS
    return _reader(class_name, ("rj_jan_v", "rj_feb_v"), january._replace(link=link), february)


RjJanThenFeb = _own_stack_reader("RjJanThenFeb", _STACK_LINKS["append"])
RjFebThenJan = _own_stack_reader(
    "RjFebThenJan", Link.append(JoinSpec(RjFeb, "rj_feb_id"), JoinSpec(RjJan, "rj_jan_id"))
)


@pytest.mark.parametrize("framework", STACK_FRAMEWORKS)
@pytest.mark.parametrize("reverse", [False, True], ids=["january_on_top_first", "february_on_top_first"])
def test_two_readers_stacking_in_opposite_directions(framework: str, reverse: bool) -> None:
    names = ["RjJanThenFeb", "RjFebThenJan"]

    got = _run(_ordered(names, reverse), {RjJan, RjFeb, RjJanThenFeb, RjFebThenJan}, None, framework)

    assert got == {name: _STACK_ROWS["RjStack"] for name in names}


# ---------------------------------------------------------------------------
# Links: A joins on rj_a = rj_ra, B on rj_b = rj_rb
# ---------------------------------------------------------------------------
_ON_A = (JoinSpec(RjLeft, "rj_a"), JoinSpec(RjRight, "rj_ra"))
_ON_B = (JoinSpec(RjLeft, "rj_b"), JoinSpec(RjRight, "rj_rb"))

_LA = Link.inner(*_ON_A)
_LB = Link.inner(*_ON_B)
_LX = Link.inner(JoinSpec(RjLeft, "rj_a"), JoinSpec(RjThird, "rj_xa"))

_PAIRS: dict[str, tuple[Link, Link]] = {
    "inner": (_LA, _LB),
    "asof": (
        Link.asof(*_ON_A, left_time_column="rj_t", right_time_column="rj_rt"),
        Link.asof(*_ON_B, left_time_column="rj_t", right_time_column="rj_rt"),
    ),
}

_A_ROWS = ["l1|r1", "l2|r2"]
_B_ROWS = ["l1|r2", "l2|r1"]
_PAIR_ROWS: dict[str, tuple[list[str], list[str]]] = {
    "inner": (_A_ROWS, _B_ROWS),
    "asof": ([*_A_ROWS, "l3|-"], [*_B_ROWS, "l3|-"]),
}

_LV_RV = ("rj_lv", "rj_rv")


def _typed_reader(kind: str, side: int) -> type[_RjReader]:
    times = (_In("rj_t"), _In("rj_rt")) if kind == "asof" else ()
    name = f"RjTyped{kind.title()}{'AB'[side]}"
    return _reader(name, _LV_RV, _In("rj_lv", link=_PAIRS[kind][side]), _In("rj_rv"), *times)


_TYPED = {kind: (_typed_reader(kind, 0), _typed_reader(kind, 1)) for kind in _PAIRS}

RjPlain = _reader("RjPlain", _LV_RV, _In("rj_lv"), _In("rj_rv"))
RjOnA = _reader("RjOnA", _LV_RV, _In("rj_lv", link=_LA), _In("rj_rv"))
RjOnB = _reader("RjOnB", _LV_RV, _In("rj_lv", link=_LB), _In("rj_rv"))
RjBothLinks = _reader("RjBothLinks", _LV_RV, _In("rj_lv", link=_LA), _In("rj_rv", link=_LB))

_LINK_GROUPS: set[type[FeatureGroup]] = {RjLeft, RjRight, RjPlain, RjOnA, RjOnB, RjBothLinks}
_SUB_GROUPS: set[type[FeatureGroup]] = {RjLeftSub, RjRight, RjPlain}


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("kind", list(_PAIRS))
@pytest.mark.parametrize("in_run", [False, True], ids=["links_on_inputs", "links_also_in_run"])
@pytest.mark.parametrize("reverse", [False, True], ids=["a_first", "b_first"])
def test_two_readers_with_one_own_link_each(framework: str, kind: str, in_run: bool, reverse: bool) -> None:
    reader_a, reader_b = _TYPED[kind]
    names = [reader_a.get_class_name(), reader_b.get_class_name()]

    got = _run(
        _ordered(names, reverse),
        {RjLeft, RjRight, reader_a, reader_b},
        set(_PAIRS[kind]) if in_run else None,
        framework,
    )

    assert got == dict(zip(names, _PAIR_ROWS[kind]))


@pytest.mark.parametrize("linked, rows", [("RjOnA", _A_ROWS), ("RjOnB", _B_ROWS)], ids=["on_a", "on_b"])
@pytest.mark.parametrize("reverse", [False, True], ids=["plain_first", "linked_first"])
def test_reader_without_a_link_gets_the_link_of_the_run(linked: str, rows: list[str], reverse: bool) -> None:
    got = _run(_ordered(["RjPlain", linked], reverse), _LINK_GROUPS, None, PANDAS)

    assert got == {"RjPlain": rows, linked: rows}


_AMBIGUOUS = r"(?s)(?=.*\brj_a\b)(?=.*\brj_b\b)(?=.*link=)"


@pytest.mark.parametrize(
    "requests",
    [["RjPlain", "RjOnA", "RjOnB"], ["RjOnA", "RjOnB", "RjPlain"]],
    ids=["plain_first", "plain_last"],
)
def test_reader_without_a_link_next_to_two_links_raises(requests: list[str]) -> None:
    with pytest.raises(ValueError, match=_AMBIGUOUS):
        _run(requests, _LINK_GROUPS, None, PANDAS)


@pytest.mark.parametrize("groups", [_LINK_GROUPS, _SUB_GROUPS], ids=["exact_classes", "base_class_links"])
def test_reader_without_a_link_with_two_links_in_the_run_raises(groups: set[type[FeatureGroup]]) -> None:
    with pytest.raises(ValueError, match=_AMBIGUOUS):
        _run(["RjPlain"], groups, {_LA, _LB}, PANDAS)


def test_reader_writing_two_links_for_one_pair_raises() -> None:
    with pytest.raises(ValueError, match=_AMBIGUOUS + r"(?=.*\bRjBothLinks\b)"):
        _run(["RjBothLinks"], _LINK_GROUPS, None, PANDAS)


_THREE = ("rj_lv", "rj_rv", "rj_xv")
RjThreeOnA = _reader("RjThreeOnA", _THREE, _In("rj_lv", link=_LA), _In("rj_rv"), _In("rj_xv"))
RjThreeOnB = _reader("RjThreeOnB", _THREE, _In("rj_lv", link=_LB), _In("rj_rv"), _In("rj_xv"))

_THREE_GROUPS: set[type[FeatureGroup]] = {RjLeft, RjRight, RjThird, RjOnA, RjOnB, RjThreeOnA, RjThreeOnB}
_THREE_ROWS = {
    "RjThreeOnA": ["l1|r1|x1", "l2|r2|x2"],
    "RjThreeOnB": ["l1|r2|x1", "l2|r1|x2"],
    "RjOnA": _A_ROWS,
    "RjOnB": _B_ROWS,
}


@pytest.mark.parametrize(
    "links",
    [{_LX}, {_LX, _LA}, {_LX, _LB}, {_LX, _LA, _LB}],
    ids=["no_pair_link_in_run", "a_in_run", "b_in_run", "both_in_run"],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["a_first", "b_first"])
def test_two_readers_of_three_groups_with_own_links(links: set[Link], reverse: bool) -> None:
    names = ["RjThreeOnA", "RjThreeOnB"]

    got = _run(_ordered(names, reverse), _THREE_GROUPS, set(links), PANDAS)

    assert got == {name: _THREE_ROWS[name] for name in names}


@pytest.mark.parametrize("names", [["RjThreeOnA", "RjOnB"], ["RjThreeOnB", "RjOnA"]], ids=["three_on_a", "three_on_b"])
@pytest.mark.parametrize("reverse", [False, True], ids=["three_first", "two_first"])
def test_reader_of_three_groups_next_to_a_reader_of_two(names: list[str], reverse: bool) -> None:
    got = _run(_ordered(names, reverse), _THREE_GROUPS, {_LX}, PANDAS)

    assert got == {name: _THREE_ROWS[name] for name in names}


_KEYS = ("rj_a", "rj_ra")
RjKeysOnA = _reader("RjKeysOnA", _KEYS, _In("rj_a", link=_LA), _In("rj_ra"))
RjKeysOnB = _reader("RjKeysOnB", _KEYS, _In("rj_a", link=_LB), _In("rj_ra"))
RjKeysIndexA = _reader("RjKeysIndexA", _KEYS, _In("rj_a", key="rj_a"), _In("rj_ra", key="rj_ra"))
RjKeysIndexB = _reader("RjKeysIndexB", _KEYS, _In("rj_a", key="rj_b"), _In("rj_ra", key="rj_rb"))


RjIndexA = _reader("RjIndexA", _LV_RV, _In("rj_lv", key="rj_a"), _In("rj_rv", key="rj_ra"))
RjIndexB = _reader("RjIndexB", _LV_RV, _In("rj_lv", key="rj_b"), _In("rj_rv", key="rj_rb"))

_KEY_ROWS = (["1|1", "2|2"], ["1|2", "2|1"])


@pytest.mark.parametrize(
    "readers, links, rows",
    [
        ((RjKeysOnA, RjKeysOnB), None, _KEY_ROWS),
        ((RjKeysOnA, RjKeysOnB), {_LA, _LB}, _KEY_ROWS),
        ((RjKeysIndexA, RjKeysIndexB), {_LA, _LB}, _KEY_ROWS),
        ((RjIndexA, RjIndexB), {_LA, _LB}, (_A_ROWS, _B_ROWS)),
    ],
    ids=["keys_by_own_link", "keys_by_own_link_also_in_run", "keys_by_index", "values_by_index"],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["a_first", "b_first"])
def test_two_readers_join_the_same_groups_on_their_own_keys(
    readers: tuple[type[_RjReader], type[_RjReader]],
    links: set[Link] | None,
    rows: tuple[list[str], list[str]],
    reverse: bool,
) -> None:
    names = [reader.get_class_name() for reader in readers]

    got = _run(_ordered(names, reverse), {RjLeft, RjRight, *readers}, None if links is None else set(links), PANDAS)

    assert got == dict(zip(names, rows))


class RjTwoOutputs(FeatureGroup):
    """rj_two_a reads through the link on a, rj_two_b through the link on b."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        link = _LA if str(feature_name) == "rj_two_a" else _LB
        return {Feature("rj_lv", link=link), Feature("rj_rv")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"rj_two_a", "rj_two_b"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        rows = _joined(data, _LV_RV)
        return {str(name): rows for name in features.get_all_names()}


@pytest.mark.parametrize(
    "requests",
    [["rj_two_a"], ["rj_two_b"], ["rj_two_a", "rj_two_b"], ["rj_two_b", "rj_two_a"]],
    ids=["a_alone", "b_alone", "a_first", "b_first"],
)
def test_two_outputs_of_one_feature_group_with_a_link_each(requests: list[str]) -> None:
    got = _run(requests, {RjLeft, RjRight, RjTwoOutputs}, None, PANDAS)

    expected = {"rj_two_a": _A_ROWS, "rj_two_b": _B_ROWS}
    assert got == {name: expected[name] for name in requests}


_SUB_ON_B = Link.inner(JoinSpec(RjLeftSub, "rj_b"), JoinSpec(RjRight, "rj_rb"))
RjSubOnB = _reader("RjSubOnB", _LV_RV, _In("rj_lv", link=_SUB_ON_B), _In("rj_rv"))


@pytest.mark.parametrize("reverse", [False, True], ids=["base_first", "subclass_first"])
def test_own_base_class_link_wins_over_another_readers_subclass_link(reverse: bool) -> None:
    names = ["RjOnA", "RjSubOnB"]

    got = _run(_ordered(names, reverse), {RjLeftSub, RjRight, RjOnA, RjSubOnB}, None, PANDAS)

    assert got == {"RjOnA": _A_ROWS, "RjSubOnB": _B_ROWS}


_SUM_LINK = Link.inner(JoinSpec(RjFact, "rj_k"), JoinSpec(RjAggBase, "rj_sk"))
_COUNT_LINK = Link.inner(JoinSpec(RjFact, "rj_k"), JoinSpec(RjAggBase, "rj_ck"))
RjBothAggs = _reader(
    "RjBothAggs",
    ("rj_v", "rj_sk", "rj_ck"),
    _In("rj_k"),
    _In("rj_v"),
    _In("rj_sk", link=_SUM_LINK),
    _In("rj_ck"),
)


def test_reader_of_two_subclasses_with_one_base_link_per_subclass_key() -> None:
    got = _run(["RjBothAggs"], {RjFact, RjSumAgg, RjCountAgg, RjBothAggs}, {_COUNT_LINK}, PANDAS)

    assert got == {"RjBothAggs": ["v1|1|1", "v2|2|2"]}


RjOnTopOfA = _reader("RjOnTopOfA", ("RjOnA", "rj_lv", "rj_rv"), _In("RjOnA"), _In("rj_lv"), _In("rj_rv"))
_ON_TOP_ROWS = ["l1|r1|l1|r1", "l2|r2|l2|r2"]


@pytest.mark.parametrize(
    "extra, links",
    [([], {_LB}), (["RjOnB"], None)],
    ids=["other_link_in_run", "other_link_on_a_reader"],
)
@pytest.mark.parametrize("reverse", [False, True], ids=["top_first", "top_last"])
def test_reader_gets_the_link_of_the_reader_it_builds_on(
    extra: list[str], links: set[Link] | None, reverse: bool
) -> None:
    requests = _ordered(["RjOnTopOfA", *extra], reverse)

    got = _run(requests, {RjLeft, RjRight, RjOnA, RjOnB, RjOnTopOfA}, None if links is None else set(links), PANDAS)

    expected = {"RjOnTopOfA": _ON_TOP_ROWS, "RjOnB": _B_ROWS}
    assert got == {name: expected[name] for name in requests}


RjVariantOne = _reader("RjVariantOne", _LV_RV, _In("rj_lv", options={"rj_variant": 1}), _In("rj_rv"))
RjVariantTwo = _reader("RjVariantTwo", _LV_RV, _In("rj_lv", options={"rj_variant": 2}), _In("rj_rv"))


@pytest.mark.parametrize("reverse", [False, True], ids=["one_first", "two_first"])
def test_option_variants_get_the_link_of_their_discriminator(reverse: bool) -> None:
    links = {
        Link.inner(*_ON_A, left_discriminator={"rj_variant": 1}),
        Link.inner(*_ON_B, left_discriminator={"rj_variant": 2}),
    }
    names = ["RjVariantOne", "RjVariantTwo"]

    got = _run(_ordered(names, reverse), {RjLeft, RjRight, RjVariantOne, RjVariantTwo}, links, PANDAS)

    assert got == {"RjVariantOne": _A_ROWS, "RjVariantTwo": _B_ROWS}


RjOnTopOfBoth = _reader("RjOnTopOfBoth", _LV_RV, _In("RjOnA"), _In("RjOnB"), _In("rj_lv"), _In("rj_rv"))


def test_reader_on_top_of_readers_with_different_links_raises() -> None:
    with pytest.raises(ValueError, match=_AMBIGUOUS):
        _run(["RjOnTopOfBoth"], {RjLeft, RjRight, RjOnA, RjOnB, RjOnTopOfBoth}, None, PANDAS)


RjOnBOverOnA = _reader("RjOnBOverOnA", _LV_RV, _In("RjOnA"), _In("rj_lv", link=_LB), _In("rj_rv"))
_NAMES_BOTH_READERS = r"(?s)(?=.*\bRjOnA\b)(?=.*\bRjOnBOverOnA\b)"


@pytest.mark.parametrize(
    "requests",
    [["RjOnBOverOnA"], ["RjOnBOverOnA", "RjOnA"], ["RjOnA", "RjOnBOverOnA"]],
    ids=["top_alone", "top_first", "top_last"],
)
def test_own_link_on_top_of_a_reader_with_another_link_raises(requests: list[str]) -> None:
    with pytest.raises(ValueError, match=_NAMES_BOTH_READERS):
        mloda.prepare(
            [Feature(name) for name in requests],
            compute_frameworks=[PANDAS],
            plugin_collector=PluginCollector.enabled_feature_groups({RjLeft, RjRight, RjOnA, RjOnBOverOnA}),
        )


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "mode", [ParallelizationMode.THREADING, ParallelizationMode.MULTIPROCESSING], ids=["threading", "multiprocessing"]
)
def test_two_readers_with_own_links_in_parallel_modes(mode: ParallelizationMode, flight_server: Any) -> None:
    got = _run(["RjOnA", "RjOnB"], {RjLeft, RjRight, RjOnA, RjOnB}, None, PANDAS, {mode}, flight_server)

    assert got == {"RjOnA": _A_ROWS, "RjOnB": _B_ROWS}


# ---------------------------------------------------------------------------
# Readers built on joined readers
# ---------------------------------------------------------------------------
_NAMES_FIRST = Link.left(JoinSpec(RjNames, "rj_nam_id"), JoinSpec(RjJan, "rj_jan_id"))

RjUpOnA = _reader("RjUpOnA", ("RjOnA", "rj_lv"), _In("RjOnA"), _In("rj_lv"))
RjUpOnPlain = _reader("RjUpOnPlain", ("RjPlain", "rj_lv"), _In("RjPlain"), _In("rj_lv"))
RjPlainThree = _reader("RjPlainThree", _THREE, _In("rj_lv"), _In("rj_rv"), _In("rj_xv"))
RjUpOnStack = _reader("RjUpOnStack", ("RjStack", "rj_jan_v"), _In("RjStack"), _In("rj_jan_v"))
RjUpOnStackNames = _reader(
    "RjUpOnStackNames", ("RjStack", "rj_jan_v", "rj_nam_v"), _In("RjStack"), _In("rj_jan_v"), _In("rj_nam_v")
)
RjStackOnJanOnly = _reader("RjStackOnJanOnly", ("RjJanOnly", "rj_jan_v", "rj_feb_v"), _In("RjJanOnly"), *_STACK_INPUTS)
RjStackOnJanOnlyIndexed = _reader(
    "RjStackOnJanOnlyIndexed", ("RjJanOnlyIndexed", "rj_jan_v", "rj_feb_v"), _In("RjJanOnlyIndexed"), *_STACK_INPUTS
)
RjStackTwin = _reader("RjStackTwin", ("rj_jan_v", "rj_feb_v"), *_STACK_INPUTS)
RjNamesOnStack = _reader(
    "RjNamesOnStack",
    ("rj_nam_v", "rj_jan_v", "RjStack"),
    _In("rj_nam_v", link=_NAMES_FIRST),
    _STACK_INPUTS[0],
    _In("RjStack"),
)
RjMarOnStack = _reader(
    "RjMarOnStack", ("RjStack", "rj_jan_v", "rj_mar_v"), _In("RjStack"), _STACK_INPUTS[0], _MAR_INPUT
)

_BUILT_ON_GROUPS: set[type[FeatureGroup]] = _STACK_GROUPS | {
    RjLeft,
    RjRight,
    RjThird,
    RjMar,
    RjPlain,
    RjOnA,
    RjOnB,
    RjUpOnA,
    RjUpOnPlain,
    RjPlainThree,
    RjUpOnStack,
    RjUpOnStackNames,
    RjStackOnJanOnly,
    RjStackOnJanOnlyIndexed,
    RjStackTwin,
    RjNamesOnStack,
    RjMarOnStack,
}

_UP_ON_STACK_ROWS = sorted(["10|-|10", "20|-|20", "-|30|-", "-|40|-"])
_STACK_ON_JAN_ROWS = sorted(["10|10|-", "20|20|-", "-|-|30", "-|-|40"])
_NAMES_ON_STACK_ROWS = sorted(["n1|10|10|-", "n2|20|20|-", "n3|-|-"])
_MAR_ON_STACK_ROWS = sorted(["10|-|10|-", "20|-|20|-", "-|30|-|-", "-|40|-|-", "-|-|50", "-|-|60"])


class _Case(NamedTuple):
    links: set[Link] | None
    rows: dict[str, list[str]]


_BUILT_ON_CASES: dict[str, _Case] = {
    "own_link_below": _Case(None, {"RjUpOnA": ["l1|r1|l1", "l2|r2|l2"], "RjOnB": _B_ROWS}),
    "one_link_per_pair": _Case(
        {_LA, _LX}, {"RjUpOnPlain": ["l1|r1|l1", "l2|r2|l2"], "RjPlainThree": _THREE_ROWS["RjThreeOnA"]}
    ),
}
for _kind, _stack in _STACK_LINKS.items():
    _BUILT_ON_CASES.update(
        {
            f"{_kind}_up_next_to_names": _Case(
                {_stack, _NAMES_LINKS["left"]},
                {"RjUpOnStack": _UP_ON_STACK_ROWS, "RjStackNames": _STACK_ROWS["RjStackNames"]},
            ),
            f"{_kind}_january_below_a_stack": _Case(
                {_stack}, {"RjJanOnly": _STACK_ROWS["RjJanOnly"], "RjStackOnJanOnly": _STACK_ON_JAN_ROWS}
            ),
            f"{_kind}_indexed_january_below_a_stack": _Case(
                {_stack},
                {"RjJanOnlyIndexed": _STACK_ROWS["RjJanOnly"], "RjStackOnJanOnlyIndexed": _STACK_ON_JAN_ROWS},
            ),
            f"{_kind}_two_on_one_stack": _Case(
                {_stack, _NAMES_LINKS["inner"]},
                {"RjUpOnStack": _UP_ON_STACK_ROWS, "RjUpOnStackNames": ["10|-|10|n1", "20|-|20|n2"]},
            ),
            f"{_kind}_names_first_on_twin_stacks": _Case(
                {_stack, _NAMES_FIRST},
                {
                    "RjStack": _STACK_ROWS["RjStack"],
                    "RjStackTwin": _STACK_ROWS["RjStack"],
                    "RjNamesOnStack": _NAMES_ON_STACK_ROWS,
                },
            ),
            f"{_kind}_second_stack_alone": _Case(
                {_stack, Link(_stack.jointype, JoinSpec(*_MONTHS["jan"]), JoinSpec(*_MONTHS["mar"]))},
                {"RjMarOnStack": _MAR_ON_STACK_ROWS},
            ),
        }
    )


@pytest.mark.parametrize("case", list(_BUILT_ON_CASES))
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "backward"])
def test_readers_built_on_joined_readers(case: str, reverse: bool) -> None:
    links, rows = _BUILT_ON_CASES[case]
    requests = _ordered(list(rows), reverse)

    got = _run(requests, _BUILT_ON_GROUPS, None if links is None else set(links), PANDAS)

    assert got == rows


# ---------------------------------------------------------------------------
# index= chooses between the two links of the run
# ---------------------------------------------------------------------------
_RIGHT_TWO = ("rj_lv", "rj_rv", "rj_rw")

RjLeftIndexA = _reader("RjLeftIndexA", _LV_RV, _In("rj_lv", key="rj_a"), _In("rj_rv"))
RjLeftIndexB = _reader("RjLeftIndexB", _LV_RV, _In("rj_lv", key="rj_b"), _In("rj_rv"))
RjRightIndexA = _reader("RjRightIndexA", _RIGHT_TWO, _In("rj_lv"), _In("rj_rv", key="rj_ra"), _In("rj_rw"))
RjRightIndexB = _reader("RjRightIndexB", _RIGHT_TWO, _In("rj_lv"), _In("rj_rv", key="rj_rb"), _In("rj_rw"))


def _on_top_of(class_name: str, below: str) -> type[_RjReader]:
    return _reader(class_name, (below, *_LV_RV), _In(below), _In("rj_lv"), _In("rj_rv"))


RjOnTopOfIndexA = _on_top_of("RjOnTopOfIndexA", "RjIndexA")
RjOnTopOfIndexB = _on_top_of("RjOnTopOfIndexB", "RjIndexB")

_INDEX_GROUPS: set[type[FeatureGroup]] = {
    RjLeft,
    RjRight,
    RjIndexA,
    RjIndexB,
    RjLeftIndexA,
    RjLeftIndexB,
    RjRightIndexA,
    RjRightIndexB,
    RjOnTopOfIndexA,
    RjOnTopOfIndexB,
}

_INDEX_CASES: dict[str, dict[str, list[str]]] = {
    "left_input": {"RjLeftIndexA": _A_ROWS, "RjLeftIndexB": _B_ROWS},
    "one_of_two_right_inputs": {
        "RjRightIndexA": ["l1|r1|s1", "l2|r2|s2"],
        "RjRightIndexB": ["l1|r2|s2", "l2|r1|s1"],
    },
    "on_top_of_a": {"RjOnTopOfIndexA": _ON_TOP_ROWS, "RjIndexA": _A_ROWS},
    "on_top_of_b": {"RjOnTopOfIndexB": ["l1|r2|l1|r2", "l2|r1|l2|r1"], "RjIndexB": _B_ROWS},
}


@pytest.mark.parametrize("case", list(_INDEX_CASES))
@pytest.mark.parametrize("reverse", [False, True], ids=["a_first", "b_first"])
def test_index_chooses_between_two_links_of_the_run(case: str, reverse: bool) -> None:
    rows = _INDEX_CASES[case]
    requests = _ordered(list(rows), reverse)

    got = _run(requests, _INDEX_GROUPS, {_LA, _LB}, PANDAS)

    assert got == rows


# ---------------------------------------------------------------------------
# Readers stacking the same groups, each through its own link and index= keys
# ---------------------------------------------------------------------------
def _own_keys_stack_reader(kind: str, side: int) -> type[_RjReader]:
    factory = {"append": Link.append, "union": Link.union}[kind]
    left, right = (_ON_A, _ON_B)[side]
    link = factory(left, right)
    name = f"RjStacked{kind.title()}{'AB'[side]}"
    return _reader(
        name, _LV_RV, _In("rj_lv", link=link, key=left.index.index[0]), _In("rj_rv", key=right.index.index[0])
    )


def _on_top_of_stack(kind: str, below: str) -> type[_RjReader]:
    return _reader(f"RjOnStacked{kind.title()}", (below, "rj_lv"), _In(below), _In("rj_lv"))


_OWN_KEYS_STACKS = {kind: (_own_keys_stack_reader(kind, 0), _own_keys_stack_reader(kind, 1)) for kind in _STACK_LINKS}
_ON_OWN_KEYS_STACKS = {
    kind: _on_top_of_stack(kind, pair[0].get_class_name()) for kind, pair in _OWN_KEYS_STACKS.items()
}

_LV_RV_STACKED = sorted(["l1|-", "l2|-", "l3|-", "-|r1", "-|r2", "-|r3"])
_ON_LV_RV_STACKED = sorted(["l1|-|l1", "l2|-|l2", "l3|-|l3", "-|r1|-", "-|r2|-", "-|r3|-"])


@pytest.mark.parametrize("kind", ["append", "union"])
@pytest.mark.parametrize("on_top", [False, True], ids=["two_readers", "reader_on_top"])
@pytest.mark.parametrize("reverse", [False, True], ids=["a_first", "b_first"])
def test_two_readers_stack_the_same_groups_on_their_own_keys(kind: str, on_top: bool, reverse: bool) -> None:
    stacks = _OWN_KEYS_STACKS[kind]
    expected = {reader.get_class_name(): _LV_RV_STACKED for reader in stacks}
    readers: set[type[FeatureGroup]] = set(stacks)
    if on_top:
        top = _ON_OWN_KEYS_STACKS[kind]
        readers.add(top)
        expected[top.get_class_name()] = _ON_LV_RV_STACKED

    got = _run(_ordered(list(expected), reverse), {RjLeft, RjRight} | readers, None, PANDAS)

    assert got == expected
