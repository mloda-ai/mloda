"""A join can use a link key that a feature group computes from its own inputs."""

from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import pytest

from mloda.provider import ComputeFramework, DataCreatorFeatureGroup, FeatureGroup, FeatureSet, PropertySpec
from mloda.user import (
    ColumnCollisionError,
    DataAccessCollection,
    Feature,
    GlobalFilter,
    Index,
    JoinSpec,
    Link,
    Options,
    PluginCollector,
    mloda,
)
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
import mloda_plugins.feature_group.experimental.aggregated_feature_group.pandas  # noqa: F401
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup
from mloda_plugins.feature_group.input_data.file_formats.csv_fg import CsvFG
from tests.mixins.reader_feature_groups.format_file_writers import write_csv
from tests.test_plugins.compute_framework.test_link_star_integration import (
    HUB_RIGHT_INDEX,
    HubRightA,
    HubRightB,
    HubRightCArrow,
    KeyedReader,
    KeyedSides,
)

CALLS: list[tuple[str, tuple[str, ...]]] = []

_CITY: dict[str, list[Any]] = {"lkm_raw_code": [" de", "fr ", "it"], "lkm_pop": [1, 2, 3]}
_COUNTRY: dict[str, list[Any]] = {"lkm_code": ["DE", "FR", "IT"], "lkm_area": [10, 20, 30]}
_DENSITY = [110, 220, 330]
_Transform = Callable[[pd.Series], pd.Series]


def _clean(column: pd.Series) -> pd.Series:
    return column.str.strip().str.upper()


def _hundred(column: pd.Series) -> pd.Series:
    return column * 100


def _keep(column: pd.Series) -> pd.Series:
    return column


def _pandas(cls: Any) -> set[type[ComputeFramework]]:
    return {PandasDataFrame}


def _fg(name: str, base: type[FeatureGroup], **namespace: Any) -> type[FeatureGroup]:
    defaults = {"__module__": __name__, "compute_framework_rule": classmethod(_pandas)}
    return type(name, (base,), {**defaults, **namespace})


def _source(
    name: str, table: dict[str, list[Any]], whole: bool = False, base: type[FeatureGroup] = DataCreatorFeatureGroup
) -> type[FeatureGroup]:
    """A root that returns its whole table, or only the asked columns."""

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        names = tuple(sorted(str(f.name) for f in features.features))
        CALLS.append((name, names))
        return pd.DataFrame({key: values for key, values in table.items() if whole or key in names})

    return _fg(
        name,
        base,
        feature_names_supported=classmethod(lambda cls: set(table)),
        calculate_feature=classmethod(calculate_feature),
    )


def _derived(
    name: str,
    columns: Mapping[str, tuple[str, _Transform]],
    scope: str | None = None,
    matches: tuple[str, ...] | None = None,
    any_name_input: str | None = None,
) -> type[FeatureGroup]:
    """A group computing each column from one input; `matches` widens its match hook."""

    def input_features(self: Any, options: Options, feature_name: Any) -> set[Feature]:
        source = any_name_input or columns[str(feature_name)][0]
        return {Feature(source, feature_group=scope)}

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        for name in [str(feature.name) for feature in features.features]:
            # A handed on key, or one whose input nobody provides, stays as the frame has it.
            if name in columns and columns[name][0] != "lkm_absent":
                source, transform = columns[name]
                data[name] = transform(data[source])
        return data

    namespace: dict[str, Any] = {
        "feature_names_supported": classmethod(lambda cls: set(columns)),
        "input_features": input_features,
        "calculate_feature": classmethod(calculate_feature),
    }
    if matches is not None:

        def match_feature_group_criteria(
            cls: Any, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return str(feature_name) in matches

        namespace["match_feature_group_criteria"] = classmethod(match_feature_group_criteria)
    return _fg(name, FeatureGroup, **namespace)


def _reader(name: str, output: str, inputs: Callable[[], tuple[Feature, ...]]) -> type[FeatureGroup]:
    def input_features(self: Any, options: Options, feature_name: Any) -> set[Feature]:
        return set(inputs())

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        data[output] = sum(data[str(feature.name)] for feature in inputs())
        return data

    return _fg(
        name,
        FeatureGroup,
        feature_names_supported=classmethod(lambda cls: {output}),
        input_features=input_features,
        calculate_feature=classmethod(calculate_feature),
    )


def _sum_of(name: str, output: str, *names: str) -> type[FeatureGroup]:
    return _reader(name, output, lambda: tuple(Feature(column) for column in names))


LkmCityExact = _source("LkmCityExact", _CITY)
LkmCityWhole = _source("LkmCityWhole", _CITY, whole=True)
LkmCountryExact = _source("LkmCountryExact", _COUNTRY)
LkmCountryWhole = _source("LkmCountryWhole", _COUNTRY, whole=True)
LkmClean = _derived("LkmClean", {"lkm_clean_code": ("lkm_raw_code", _clean), "lkm_clean_pop": ("lkm_pop", _hundred)})
LkmDensity = _sum_of("LkmDensity", "lkm_density", "lkm_clean_pop", "lkm_area")
LkmDensity2 = _sum_of("LkmDensity2", "lkm_density2", "lkm_clean_pop", "lkm_area")

LkmLandExact = _source("LkmLandExact", {"lkm_raw_land": ["DE ", "fr", " it"], "lkm_size": [10, 20, 30]})
LkmLandClean = _derived(
    "LkmLandClean", {"lkm_clean_land": ("lkm_raw_land", _clean), "lkm_clean_size": ("lkm_size", _keep)}
)
LkmBothSides = _sum_of("LkmBothSides", "lkm_both", "lkm_clean_pop", "lkm_clean_size")

_DIRTY: dict[str, list[Any]] = {"lkm_dirty": [" de", "FR", "it "], "lkm_dirty_pop": [1, 2, 3]}
_DIRTY_COLUMNS: dict[str, tuple[str, _Transform]] = {
    "lkm_dirty": ("lkm_dirty", _clean),
    "lkm_cpop": ("lkm_dirty_pop", _hundred),
}
LkmDirtyExact = _source("LkmDirtyExact", _DIRTY)
LkmDirtyWhole = _source("LkmDirtyWhole", _DIRTY, whole=True)
LkmSameNameExact = _derived("LkmSameNameExact", _DIRTY_COLUMNS, scope="LkmDirtyExact")
LkmSameNameWhole = _derived("LkmSameNameWhole", _DIRTY_COLUMNS, scope="LkmDirtyWhole")
LkmRight = _source("LkmRight", {"lkm_rcode": ["DE", "FR", "IT"], "lkm_rarea": [10, 20, 30]})
LkmSameDensity = _sum_of("LkmSameDensity", "lkm_same_density", "lkm_cpop", "lkm_rarea")

LkmChainSource = _source("LkmChainSource", {"lkm_rid0": [1, 2, 3], "lkm_chain_pop": [1, 2, 3]})
LkmRid = _source("LkmRid", {"lkm_rid": [1, 2, 3], "lkm_rarea": [10, 20, 30]})


def _level(name: str, level: int) -> Feature:
    return Feature(name, Options(context={"n": level}), split_context_keys=["n"])


def _chain(name: str, index: list[Index] | None) -> type[FeatureGroup]:
    """lkm_ckey at level n reads lkm_ckey at level n - 1."""

    def input_features(self: Any, options: Options, feature_name: Any) -> set[Feature]:
        if str(feature_name) == "lkm_xpop":
            return {Feature("lkm_chain_pop")}
        level = options.get("n") or 0
        return {_level("lkm_ckey", level - 1) if level else Feature("lkm_rid0")}

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        for feature in features.features:
            if str(feature.name) == "lkm_xpop":
                data["lkm_xpop"] = data["lkm_chain_pop"] * 100
            elif "lkm_ckey" not in data.columns:
                data["lkm_ckey"] = data["lkm_rid0"]
        return data

    return _fg(
        name,
        FeatureGroup,
        feature_names_supported=classmethod(lambda cls: {"lkm_ckey", "lkm_xpop"}),
        index_columns=classmethod(lambda cls: index),
        input_features=input_features,
        calculate_feature=classmethod(calculate_feature),
    )


LkmChain = _chain("LkmChain", None)
LkmChainIndexed = _chain("LkmChainIndexed", [Index(("lkm_ckey",))])


class LkmChainReader(FeatureGroup):
    level: ClassVar[int] = 0

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"lkm_chain_density"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    def input_features(self, options: Options, feature_name: Any) -> set[Feature]:
        return {_level("lkm_xpop", self.level), Feature("lkm_rarea")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["lkm_chain_density"] = data["lkm_xpop"] + data["lkm_rarea"]
        return data


_IDS: dict[str, list[Any]] = {"lkm_id": [1, 2, 3], "lkm_pop": [1, 2, 3]}
_SIX: dict[str, list[Any]] = {"lkm_six": [3, 3, 3], "lkm_rarea": [10, 20, 30]}
_HAND_COLUMNS: dict[str, tuple[str, _Transform]] = {"lkm_hpop": ("lkm_pop", _hundred)}
LkmIdWhole = _source("LkmIdWhole", _IDS, whole=True)
LkmIdExact = _source("LkmIdExact", _IDS)
LkmSix = _source("LkmSix", _SIX)
LkmHandsOn = _derived("LkmHandsOn", _HAND_COLUMNS, any_name_input="lkm_pop")
LkmRaisingClaim = _derived("LkmRaisingClaim", _HAND_COLUMNS, matches=("lkm_hpop", "lkm_id"))
LkmHandDensity = _sum_of("LkmHandDensity", "lkm_hand_density", "lkm_hpop", "lkm_rarea")
LkmConfigHost = _reader(
    "LkmConfigHost",
    "lkm_config_total",
    lambda: (
        Feature("lkm_tot", Options(context={"aggregation_type": "sum", "in_features": "lkm_pop"})),
        Feature("lkm_rarea"),
    ),
)
LkmNameHost = _sum_of("LkmNameHost", "lkm_name_total", "lkm_pop__sum_aggr", "lkm_rarea")
# Every id gets the same maximum, so each row meets every right row.
_TOTALS = [16, 16, 16, 26, 26, 26, 36, 36, 36]

LkmMissingInput = _derived("LkmMissingInput", {"lkm_mkey": ("lkm_absent", _keep), "lkm_mpop": ("lkm_pop", _hundred)})
LkmAbsentKeyInput = _derived("LkmAbsentKeyInput", {**_HAND_COLUMNS, "lkm_id": ("lkm_absent", _keep)})
LkmOwnNameKey = _derived("LkmOwnNameKey", {**_HAND_COLUMNS, "lkm_id": ("lkm_id", _keep)})

LkmLeftSource = _source("LkmLeftSource", {"lkm_i1": [1, 2, 3], "lkm_raw": ["de", "fr", "it"]}, whole=True)
LkmOtherSource = _source(
    "LkmOtherSource",
    {"lkm_i2": [1, 2, 3], "lkm_spop": [1, 2, 3], "lkm_tcode": ["DE", "xx", "yy"]},
    whole=True,
)
LkmTwoSources = _derived(
    "LkmTwoSources",
    {"lkm_tcode": ("lkm_raw", _clean), "lkm_tpop": ("lkm_spop", _hundred), "lkm_tkey": ("lkm_spop", _keep)},
)
LkmTwoDensity = _sum_of("LkmTwoDensity", "lkm_two_density", "lkm_tpop", "lkm_rarea")


@pytest.fixture(autouse=True)
def _clear_calls() -> None:
    CALLS.clear()


def _link(left: type[FeatureGroup], left_key: str, right: type[FeatureGroup], right_key: str) -> Link:
    return Link.inner(JoinSpec(left, left_key), JoinSpec(right, right_key))


def _request(
    features: list[Any], links: set[Link], groups: set[type[FeatureGroup]], dac: DataAccessCollection | None = None
) -> dict[str, Any]:
    return {
        "features": features,
        "links": links,
        "compute_frameworks": ["PandasDataFrame"],
        "data_access_collection": dac,
        "plugin_collector": PluginCollector.enabled_feature_groups(groups),
    }


def _rows(results: list[Any], name: str) -> list[Any]:
    (frame,) = [result for result in results if name in result.columns]
    return sorted(frame[name].tolist())


@pytest.mark.parametrize("readers", [1, 2], ids=["one_reader", "two_readers"])
@pytest.mark.parametrize("source", ["csv", "exact", "whole"])
def test_a_made_key_joins(source: str, readers: int, tmp_path: Path) -> None:
    dac = None
    country = LkmCountryWhole if source == "whole" else LkmCountryExact
    city: type[FeatureGroup] = LkmCityWhole if source == "whole" else LkmCityExact
    if source == "csv":
        path = tmp_path / "city.csv"
        write_csv(path, _CITY)
        city, dac = CsvFG, DataAccessCollection(files={str(path)})
    names = ["lkm_density", "lkm_density2"][:readers]
    links = {_link(LkmClean, "lkm_clean_code", country, "lkm_code")}
    groups = {city, country, LkmClean, LkmDensity, LkmDensity2}

    results = mloda.run_all(**_request(names, links, groups, dac))

    for name in names:
        assert _rows(results, name) == _DENSITY


def test_a_made_key_on_the_right_side_joins() -> None:
    links = {_link(LkmCountryExact, "lkm_code", LkmClean, "lkm_clean_code")}
    groups = {LkmCityExact, LkmCountryExact, LkmClean, LkmDensity}

    results = mloda.run_all(**_request(["lkm_density"], links, groups))

    assert _rows(results, "lkm_density") == _DENSITY


def test_keys_made_on_both_sides_join() -> None:
    links = {_link(LkmClean, "lkm_clean_code", LkmLandClean, "lkm_clean_land")}
    groups = {LkmCityExact, LkmLandExact, LkmClean, LkmLandClean, LkmBothSides}

    results = mloda.run_all(**_request(["lkm_both"], links, groups))

    assert _rows(results, "lkm_both") == _DENSITY


@pytest.mark.parametrize(
    "source, group",
    [(LkmDirtyExact, LkmSameNameExact), (LkmDirtyWhole, LkmSameNameWhole)],
    ids=["exact", "whole"],
)
def test_a_key_cleaned_under_the_raw_name_joins_on_the_cleaned_values(
    source: type[FeatureGroup], group: type[FeatureGroup]
) -> None:
    links = {_link(group, "lkm_dirty", LkmRight, "lkm_rcode")}

    results = mloda.run_all(**_request(["lkm_same_density"], links, {source, group, LkmRight, LkmSameDensity}))

    # A join on the raw column matches only FR.
    assert _rows(results, "lkm_same_density") == _DENSITY


@pytest.mark.parametrize("order", ["first", "last", "never"])
def test_requesting_the_made_key_changes_neither_rows_nor_source_calls(
    order: str, caplog: pytest.LogCaptureFixture
) -> None:
    names = {
        "first": ["lkm_clean_code", "lkm_density"],
        "last": ["lkm_density", "lkm_clean_code"],
        "never": ["lkm_density"],
    }[order]
    links = {_link(LkmClean, "lkm_clean_code", LkmCountryExact, "lkm_code")}
    groups = {LkmCityExact, LkmCountryExact, LkmClean, LkmDensity}

    results = mloda.run_all(**_request(names, links, groups))

    assert _rows(results, "lkm_density") == _DENSITY
    assert sorted(CALLS) == [
        ("LkmCityExact", ("lkm_pop", "lkm_raw_code")),
        ("LkmCountryExact", ("lkm_area", "lkm_code")),
    ]
    assert "requested twice" not in caplog.text


@pytest.mark.parametrize("group", [LkmChain, LkmChainIndexed], ids=["no_index_columns", "index_columns"])
@pytest.mark.parametrize("level", [0, 2])
def test_a_key_chained_on_its_own_name_joins(
    level: int, group: type[FeatureGroup], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(LkmChainReader, "level", level)
    links = {_link(group, "lkm_ckey", LkmRid, "lkm_rid")}
    groups: set[type[FeatureGroup]] = {LkmChainSource, group, LkmRid, LkmChainReader}

    results = mloda.run_all(**_request(["lkm_chain_density"], links, groups))

    assert _rows(results, "lkm_chain_density") == _DENSITY


@pytest.mark.parametrize(
    "group",
    [LkmHandsOn, LkmRaisingClaim, LkmAbsentKeyInput, LkmOwnNameKey],
    ids=["only_hands_on", "claims_and_raises", "key_input_nobody_provides", "key_input_is_its_own_name"],
)
def test_a_group_that_does_not_make_the_key_takes_it_from_its_source(group: type[FeatureGroup]) -> None:
    links = {_link(group, "lkm_id", LkmRid, "lkm_rid")}

    results = mloda.run_all(**_request(["lkm_hand_density"], links, {LkmIdWhole, group, LkmRid, LkmHandDensity}))

    assert _rows(results, "lkm_hand_density") == _DENSITY


@pytest.mark.parametrize(
    "source, host, name",
    [(LkmIdWhole, LkmConfigHost, "lkm_config_total"), (LkmIdExact, LkmNameHost, "lkm_name_total")],
    ids=["config_host_whole_table_source", "name_bound_host_exact_source"],
)
def test_a_name_bound_key_joins(source: type[FeatureGroup], host: type[FeatureGroup], name: str) -> None:
    links = {_link(AggregatedFeatureGroup, "lkm_id__max_aggr", LkmSix, "lkm_six")}
    groups: set[type[FeatureGroup]] = {source, AggregatedFeatureGroup, LkmSix, host}

    results = mloda.run_all(**_request([name], links, groups))

    assert _rows(results, name) == _TOTALS


def test_an_unused_link_with_an_unresolvable_key_input_changes_nothing() -> None:
    links = {_link(LkmMissingInput, "lkm_mkey", LkmRight, "lkm_rcode")}

    results = mloda.run_all(**_request(["lkm_mpop"], links, {LkmIdExact, LkmMissingInput, LkmRight}))

    assert _rows(results, "lkm_mpop") == [100, 200, 300]


@pytest.mark.parametrize(
    "key, right_key",
    [(("lkm_tcode",), ("lkm_rcode",)), (("lkm_tkey", "lkm_tcode"), ("lkm_rarea", "lkm_rcode"))],
    ids=["only_key_column", "second_key_column"],
)
def test_a_key_and_a_value_from_different_sources_fail_planning(
    key: tuple[str, ...], right_key: tuple[str, ...]
) -> None:
    links = {
        _link(LkmLeftSource, "lkm_i1", LkmOtherSource, "lkm_i2"),
        Link.inner(JoinSpec(LkmTwoSources, key), JoinSpec(LkmRight, right_key)),
    }
    groups = {LkmLeftSource, LkmOtherSource, LkmTwoSources, LkmRight, LkmTwoDensity}

    with pytest.raises(ValueError) as error:
        mloda.prepare(**_request(["lkm_two_density"], links, groups))

    message = str(error.value)
    for name in ("LkmTwoSources", "lkm_tcode", "lkm_tpop", "no call can hold both"):
        assert name in message


@pytest.mark.parametrize(
    "filtered",
    ["lkm_tcode", Feature("lkm_tcode", feature_group=LkmTwoSources)],
    ids=["by_name", "pinned_to_its_group"],
)
def test_a_filter_on_a_key_from_another_source_than_its_reader_fails_planning(filtered: str | Feature) -> None:
    links = {
        _link(LkmLeftSource, "lkm_i1", LkmOtherSource, "lkm_i2"),
        _link(LkmTwoSources, "lkm_tcode", LkmRight, "lkm_rcode"),
    }
    groups = {LkmLeftSource, LkmOtherSource, LkmTwoSources, LkmRight, LkmTwoDensity}
    global_filter = GlobalFilter()
    global_filter.add_filter(filtered, "equal", {"value": "DE"})

    with pytest.raises(ValueError, match="lkm_tcode"):
        mloda.prepare(**_request(["lkm_two_density"], links, groups), global_filter=global_filter)


LkmTagged = _derived(
    "LkmTagged",
    {
        "lkm_tag_code": ("lkm_raw_code", _clean),
        "lkm_tag_hundred": ("lkm_pop", _hundred),
        "lkm_tag_one": ("lkm_pop", _keep),
    },
)


def _tagged(name: str, tag: str) -> Feature:
    return Feature(name, Options(context={"tag": tag}))


LkmTagDensity = _reader(
    "LkmTagDensity",
    "lkm_tag_density",
    lambda: (_tagged("lkm_tag_hundred", "a"), _tagged("lkm_tag_one", "b"), Feature("lkm_area")),
)


def test_features_with_different_context_values_join_over_one_made_key() -> None:
    links = {_link(LkmTagged, "lkm_tag_code", LkmCountryExact, "lkm_code")}
    groups = {LkmCityExact, LkmCountryExact, LkmTagged, LkmTagDensity}

    results = mloda.run_all(**_request(["lkm_tag_density"], links, groups))

    assert _rows(results, "lkm_tag_density") == [111, 222, 333]


@pytest.mark.parametrize(
    "city, country",
    [(LkmCityExact, LkmCountryExact), (LkmCityWhole, LkmCountryWhole)],
    ids=["exact", "whole"],
)
def test_a_filter_on_a_made_key_of_differing_context_values_filters_the_rows(
    city: type[FeatureGroup], country: type[FeatureGroup]
) -> None:
    links = {_link(LkmTagged, "lkm_tag_code", country, "lkm_code")}
    global_filter = GlobalFilter()
    global_filter.add_filter("lkm_tag_code", "equal", {"value": "FR"})
    request = _request(["lkm_tag_density"], links, {city, country, LkmTagged, LkmTagDensity})

    results = mloda.run_all(**request, global_filter=global_filter)

    assert _rows(results, "lkm_tag_density") == [222]


def _suffixed() -> type[FeatureGroup]:
    """The key's value depends on a plain context option."""
    base = _derived(
        "LkmSuffixedColumns",
        {
            "lkm_sfx_code": ("lkm_raw_code", _clean),
            "lkm_sfx_hundred": ("lkm_pop", _hundred),
            "lkm_sfx_one": ("lkm_pop", _keep),
        },
    )

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        for feature in features.features:
            name = str(feature.name)
            if name == "lkm_sfx_code":
                data[name] = _clean(data["lkm_raw_code"]) + (feature.options.get("lkm_sfx") or "")
            else:
                data[name] = data["lkm_pop"] * (100 if name == "lkm_sfx_hundred" else 1)
        return data

    return _fg("LkmSuffixed", base, calculate_feature=classmethod(calculate_feature))


def _suffix(name: str, value: str) -> Feature:
    return Feature(name, Options(context={"lkm_sfx": value}))


LkmSuffixed = _suffixed()
LkmSuffixedDensity = _reader(
    "LkmSuffixedDensity",
    "lkm_sfx_density",
    lambda: (_suffix("lkm_sfx_hundred", "x"), _suffix("lkm_sfx_one", "x"), Feature("lkm_area")),
)


@pytest.mark.parametrize(
    "city, country",
    [(LkmCityExact, LkmCountryExact), (LkmCityWhole, LkmCountryWhole)],
    ids=["exact", "whole"],
)
def test_a_requested_made_key_with_another_context_value_than_the_join_collides(
    city: type[FeatureGroup], country: type[FeatureGroup]
) -> None:
    links = {_link(LkmSuffixed, "lkm_sfx_code", country, "lkm_code")}
    names = ["lkm_sfx_density", _suffix("lkm_sfx_code", "y")]

    with pytest.raises(ColumnCollisionError):
        mloda.prepare(**_request(names, links, {city, country, LkmSuffixed, LkmSuffixedDensity}))


# Two keys made from different sources; the joined value reads only the second key, on a group that replaces rows.
LkmSiblingValue = _derived(
    "LkmSiblingValue",
    {
        "lkm_sib_code": ("lkm_raw_code", _clean),
        "lkm_sib_land": ("lkm_raw_land", _clean),
        "lkm_sib_hundred": ("lkm_sib_land", lambda column: column.map({"DE": 100, "FR": 200, "IT": 300})),
    },
)
LkmSibling = _fg("LkmSibling", LkmSiblingValue, replaces_rows=classmethod(lambda cls: True))


def test_a_joined_feature_reading_only_a_sibling_plans_next_to_a_made_key() -> None:
    links = {
        _link(LkmSibling, "lkm_sib_code", LkmCountryExact, "lkm_code"),
        _link(LkmSibling, "lkm_sib_land", LkmRight, "lkm_rcode"),
    }
    groups = {LkmCityExact, LkmLandExact, LkmCountryExact, LkmRight, LkmSibling}

    results = mloda.run_all(**_request(["lkm_sib_hundred"], links, groups))

    assert _rows(results, "lkm_sib_hundred") == [100, 200, 300]


def _stacked() -> type[FeatureGroup]:
    """lkm_second spells a default on lkm_first; declaring from it would give an input nobody provides."""
    base = _derived(
        "LkmStackedColumns",
        {
            "lkm_first": ("lkm_raw_code", _clean),
            "lkm_second": ("lkm_first", _keep),
            "lkm_stacked_pop": ("lkm_pop", _hundred),
        },
    )

    def input_features(self: Any, options: Options, feature_name: Any) -> set[Feature]:
        if str(feature_name) == "lkm_second":
            return {Feature("lkm_first", Options(context={"lkm_spelled": "no"}))}
        extra = {Feature("lkm_ghost")} if options.get("lkm_spelled") else set()
        return set(base.input_features(self, options, feature_name) or set()) | extra

    return _fg(
        "LkmStacked",
        base,
        PROPERTY_MAPPING={"lkm_spelled": PropertySpec("Spelled.", context=True, default="no")},
        index_columns=classmethod(lambda cls: [Index(("lkm_first",)), Index(("lkm_second",))]),
        input_features=input_features,
    )


LkmStacked = _stacked()


LkmStackedDensity = _sum_of("LkmStackedDensity", "lkm_stacked_density", "lkm_stacked_pop", "lkm_area", "lkm_rarea")


def test_a_made_key_that_is_an_input_of_another_made_key_is_planned_once(caplog: pytest.LogCaptureFixture) -> None:
    links = {
        _link(LkmStacked, "lkm_first", LkmCountryExact, "lkm_code"),
        _link(LkmStacked, "lkm_second", LkmRight, "lkm_rcode"),
    }
    groups = {LkmCityExact, LkmCountryExact, LkmRight, LkmStacked, LkmStackedDensity}

    results = mloda.run_all(**_request(["lkm_stacked_density"], links, groups))

    assert _rows(results, "lkm_stacked_density") == [120, 240, 360]
    assert sorted(CALLS) == [
        ("LkmCityExact", ("lkm_pop", "lkm_raw_code")),
        ("LkmCountryExact", ("lkm_area", "lkm_code")),
        ("LkmRight", ("lkm_rarea", "lkm_rcode")),
    ]
    assert "requested twice" not in caplog.text


def _unjoined() -> type[FeatureGroup]:
    base = _derived("LkmUnjoinedColumns", {"lkm_ukey": ("lkm_uother", _keep), "lkm_upop": ("lkm_pop", _hundred)})

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        data["lkm_upop"] = data["lkm_pop"] * 100
        return data

    return _fg(
        "LkmUnjoined",
        base,
        index_columns=classmethod(lambda cls: [Index(("lkm_ukey",))]),
        calculate_feature=classmethod(calculate_feature),
    )


LkmUnjoined = _unjoined()
LkmKeyInputSource = _source("LkmKeyInputSource", {"lkm_uother": ["DE", "FR", "IT"]})


@pytest.mark.parametrize("make_link", [Link.append, Link.union], ids=["append", "union"])
def test_a_link_without_key_matching_does_not_plan_the_key_inputs(make_link: Callable[..., Link]) -> None:
    links = {make_link(JoinSpec(LkmUnjoined, "lkm_ukey"), JoinSpec(LkmRight, "lkm_rcode"))}
    groups = {LkmCityExact, LkmKeyInputSource, LkmUnjoined, LkmRight}

    results = mloda.run_all(**_request(["lkm_upop"], links, groups))

    assert _rows(results, "lkm_upop") == [100, 200, 300]
    assert [call for call in CALLS if call[0] == "LkmKeyInputSource"] == []


MODES: list[tuple[str, Any]] = []


def _moded() -> type[FeatureGroup]:
    base = _derived(
        "LkmModedColumns", {"lkm_moded_code": ("lkm_raw_code", _clean), "lkm_moded_pop": ("lkm_pop", _hundred)}
    )

    def input_features(self: Any, options: Options, feature_name: Any) -> set[Feature]:
        MODES.append((str(feature_name), options.get("lkm_mode")))
        return set(base.input_features(self, options, feature_name) or set())

    return _fg(
        "LkmModed",
        base,
        PROPERTY_MAPPING={"lkm_mode": PropertySpec("Mode.", context=False, default="plain")},
        input_features=input_features,
    )


LkmModed = _moded()
LkmModedDensity = _sum_of("LkmModedDensity", "lkm_moded_density", "lkm_moded_pop", "lkm_area")


def test_the_inputs_of_a_made_key_get_the_declared_options_without_defaults() -> None:
    MODES.clear()
    links = {_link(LkmModed, "lkm_moded_code", LkmCountryExact, "lkm_code")}
    groups = {LkmCityExact, LkmCountryExact, LkmModed, LkmModedDensity}

    results = mloda.run_all(**_request(["lkm_moded_density"], links, groups))

    assert _rows(results, "lkm_moded_density") == _DENSITY
    assert sorted(set(MODES)) == [("lkm_moded_code", None), ("lkm_moded_pop", None)]


# The link names one of two calls that share a source, so its key copy and the requested one differ in context.
@pytest.mark.parametrize("requested", [["y"], ["x", "y"]], ids=["one_copy_requested", "both_copies_requested"])
def test_a_requested_copy_of_a_made_key_with_differing_context_collides(
    requested: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def role(name: str, value: str) -> Feature:
        return Feature(name, Options(context={"role": value}))

    def input_features(self: KeyedReader, options: Options, feature_name: Any) -> set[Feature]:
        return {role("keyed_a", "x"), role("keyed_ab", "y"), Feature("hr_c")}

    monkeypatch.setattr(KeyedReader, "inputs", ("keyed_a", "keyed_ab", "hr_c"))
    monkeypatch.setattr(KeyedReader, "input_features", input_features)
    links = {
        Link.inner(JoinSpec(HubRightA, HUB_RIGHT_INDEX), JoinSpec(HubRightB, HUB_RIGHT_INDEX)),
        Link.inner(
            JoinSpec(KeyedSides, HUB_RIGHT_INDEX),
            JoinSpec(HubRightCArrow, HUB_RIGHT_INDEX),
            left_discriminator={"role": "x"},
        ),
    }
    names: list[Feature | str] = [KeyedReader.get_class_name(), role("keyed_a", "x"), role("keyed_ab", "y")]
    names += [role("idx", value) for value in requested]

    with pytest.raises(ColumnCollisionError):
        mloda.prepare(
            names,
            links=links,
            compute_frameworks=["PyArrowTable"],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {HubRightA, HubRightB, HubRightCArrow, KeyedSides, KeyedReader}
            ),
        )


# Either column of the two-column key alone matches other rows than both together.
_PAIR: dict[str, list[Any]] = {"lkm_ca": [1, 1, 2], "lkm_cb": [7, 8, 7], "lkm_cc": [0, 0, 0], "lkm_lv": [1, 2, 3]}
_PAIR_RIGHT: dict[str, list[Any]] = {"lkm_da": [1, 1, 2], "lkm_db": [7, 8, 7], "lkm_rv": [10, 20, 30]}
_PAIR_KEY = ("lkm_ca", "lkm_cb")
_PAIR_RIGHT_KEY = ("lkm_da", "lkm_db")
_PAIRED = [11, 22, 33]
LkmPairLeft = _source("LkmPairLeft", _PAIR)
LkmPairRight = _source("LkmPairRight", _PAIR_RIGHT)
LkmPairSum = _sum_of("LkmPairSum", "lkm_pair_sum", "lkm_lv", "lkm_rv")


def _parted() -> type[FeatureGroup]:
    """The key is the two output parts of lkm_pk; only the asked parts are returned."""

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        columns: dict[str, list[Any]] = {}
        for feature in features.features:
            if str(feature.name) == "lkm_lv":
                columns["lkm_lv"] = _PAIR["lkm_lv"]
            else:
                for part in feature.requested_parts:
                    columns[f"lkm_pk~{part}"] = _PAIR["lkm_ca" if part == "a" else "lkm_cb"]
        return pd.DataFrame(columns)

    return _fg(
        "LkmParted",
        DataCreatorFeatureGroup,
        feature_names_supported=classmethod(lambda cls: {"lkm_pk", "lkm_lv"}),
        output_parts=classmethod(lambda cls, name, options: ("a", "b") if name == "lkm_pk" else None),
        calculate_feature=classmethod(calculate_feature),
    )


LkmParted = _parted()


def _indexed(name: str, base: type[FeatureGroup], *columns: str) -> type[FeatureGroup]:
    return _fg(name, base, index_columns=classmethod(lambda cls: [Index(columns)]))


def _pair_link(left: type[FeatureGroup], make_link: Callable[..., Link] = Link.inner) -> Link:
    return make_link(JoinSpec(left, _PAIR_KEY), JoinSpec(LkmPairRight, _PAIR_RIGHT_KEY))


LkmPairKeyIndexed = _indexed("LkmPairKeyIndexed", LkmPairLeft, *_PAIR_KEY)
LkmPairLongIndexed = _indexed("LkmPairLongIndexed", LkmPairLeft, *_PAIR_KEY, "lkm_cc")


@pytest.mark.parametrize(
    "left, key",
    [
        (LkmPairLeft, _PAIR_KEY),
        (LkmPairKeyIndexed, _PAIR_KEY),
        (LkmPairLongIndexed, _PAIR_KEY),
        (LkmParted, ("lkm_pk~a", "lkm_pk~b")),
    ],
    ids=["no_index_columns", "index_is_the_key", "index_longer_than_the_key", "two_output_parts_of_one_base"],
)
def test_a_two_column_key_joins_on_both_columns(left: type[FeatureGroup], key: tuple[str, ...]) -> None:
    link = Link.inner(JoinSpec(left, key), JoinSpec(LkmPairRight, _PAIR_RIGHT_KEY))

    results = mloda.run_all(**_request(["lkm_pair_sum"], {link}, {left, LkmPairRight, LkmPairSum}))

    assert _rows(results, "lkm_pair_sum") == _PAIRED


_RAW_PAIR: dict[str, list[Any]] = {"lkm_p1": [" de", "de", "fr "], "lkm_p2": ["x ", " y", "X"], "lkm_ppop": [1, 2, 3]}
_RAW_PAIR_COLUMNS: dict[str, tuple[str, _Transform]] = {
    "lkm_p1": ("lkm_p1", _clean),
    "lkm_p2": ("lkm_p2", _clean),
    "lkm_plv": ("lkm_ppop", _keep),
}
_CLEAN_PAIR: dict[str, list[Any]] = {"lkm_q1": ["DE", "DE", "FR"], "lkm_q2": ["X", "Y", "X"], "lkm_qv": [10, 20, 30]}
LkmRawPairExact = _source("LkmRawPairExact", _RAW_PAIR)
LkmRawPairWhole = _source("LkmRawPairWhole", _RAW_PAIR, whole=True)
LkmCleanPairExact = _source("LkmCleanPairExact", _CLEAN_PAIR)
LkmCleanPairWhole = _source("LkmCleanPairWhole", _CLEAN_PAIR, whole=True)
LkmMadePairExact = _derived("LkmMadePairExact", _RAW_PAIR_COLUMNS, scope="LkmRawPairExact")
LkmMadePairWhole = _derived("LkmMadePairWhole", _RAW_PAIR_COLUMNS, scope="LkmRawPairWhole")
LkmMadePairSum = _sum_of("LkmMadePairSum", "lkm_made_pair_sum", "lkm_plv", "lkm_qv")


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    "source, group, other",
    [
        (LkmRawPairExact, LkmMadePairExact, LkmCleanPairExact),
        (LkmRawPairWhole, LkmMadePairWhole, LkmCleanPairWhole),
    ],
    ids=["exact", "whole"],
)
def test_two_made_key_columns_join_on_the_computed_values(
    source: type[FeatureGroup], group: type[FeatureGroup], other: type[FeatureGroup], side: str
) -> None:
    made, clean = JoinSpec(group, ("lkm_p1", "lkm_p2")), JoinSpec(other, ("lkm_q1", "lkm_q2"))
    link = Link.inner(made, clean) if side == "left" else Link.inner(clean, made)
    groups = {source, group, other, LkmMadePairSum}

    results = mloda.run_all(**_request(["lkm_made_pair_sum"], {link}, groups))

    assert _rows(results, "lkm_made_pair_sum") == _PAIRED


LkmFirstKeySum = _sum_of("LkmFirstKeySum", "lkm_first_key_sum", "lkm_ca", "lkm_rv")
LkmSecondKeySum = _sum_of("LkmSecondKeySum", "lkm_second_key_sum", "lkm_cb", "lkm_rv")


@pytest.mark.parametrize(
    "reader, name, expected",
    [
        (LkmFirstKeySum, "lkm_first_key_sum", [11, 21, 32]),
        (LkmSecondKeySum, "lkm_second_key_sum", [17, 28, 37]),
    ],
    ids=["first_column", "second_column"],
)
def test_a_side_read_only_for_one_key_column_is_asked_for_the_other(
    reader: type[FeatureGroup], name: str, expected: list[int]
) -> None:
    links = {_pair_link(LkmPairLeft)}

    results = mloda.run_all(**_request([name], links, {LkmPairLeft, LkmPairRight, reader}))

    assert _rows(results, name) == expected


@pytest.mark.parametrize(
    "left, columns",
    [(LkmPairKeyIndexed, ("lkm_ca", "lkm_lv")), (LkmPairLongIndexed, ("lkm_lv",))],
    ids=["index_is_the_key", "index_longer_than_the_key"],
)
@pytest.mark.parametrize("make_link", [Link.append, Link.union], ids=["append", "union"])
def test_a_link_without_key_matching_asks_no_second_key_column(
    make_link: Callable[..., Link], left: type[FeatureGroup], columns: tuple[str, ...]
) -> None:
    right = _indexed("LkmPairRightIndexed", LkmPairRight, *_PAIR_RIGHT_KEY)
    link = make_link(JoinSpec(left, _PAIR_KEY), JoinSpec(right, _PAIR_RIGHT_KEY))

    mloda.run_all(**_request(["lkm_lv", "lkm_rv"], {link}, {left, right}))

    assert sorted(CALLS) == [("LkmPairLeft", columns), ("LkmPairRight", ("lkm_da", "lkm_rv"))]


_ASOF_TIMES = [datetime(2024, 1, day) for day in (2, 4, 6)]
_ASOF_LEFT: dict[str, list[Any]] = {
    "lkm_aid": [1, 1, 2],
    "lkm_at": _ASOF_TIMES,
    "lkm_alv": [1, 2, 3],
    "lkm_aother": [1, 2, 3],
}
_ASOF_RIGHT: dict[str, list[Any]] = {
    "lkm_bid": [1, 1, 2],
    "lkm_bt": [datetime(2024, 1, day) for day in (1, 3, 5)],
    "lkm_brv": [10, 20, 30],
}
LkmAsofLeft = _source("LkmAsofLeft", _ASOF_LEFT)
LkmAsofRight = _source("LkmAsofRight", _ASOF_RIGHT)
LkmAsofRaw = _source(
    "LkmAsofRaw",
    {"lkm_aid_raw": [1, 1, 2], "lkm_at_raw": [str(time) for time in _ASOF_TIMES], "lkm_alv_raw": [1, 2, 3]},
)
LkmAsofMade = _derived(
    "LkmAsofMade",
    {
        "lkm_aid": ("lkm_aid_raw", _keep),
        "lkm_at": ("lkm_at_raw", pd.to_datetime),
        "lkm_alv": ("lkm_alv_raw", _keep),
    },
)
LkmAsofSum = _sum_of("LkmAsofSum", "lkm_asof_sum", "lkm_alv", "lkm_brv")
LkmAsofKeySum = _sum_of("LkmAsofKeySum", "lkm_asof_key_sum", "lkm_aid", "lkm_brv")
LkmAsofIndexed = _indexed("LkmAsofIndexed", LkmAsofLeft, "lkm_aid")


def _asof(left: type[FeatureGroup]) -> Link:
    return Link.asof(
        JoinSpec(left, "lkm_aid"),
        JoinSpec(LkmAsofRight, "lkm_bid"),
        left_time_column="lkm_at",
        right_time_column="lkm_bt",
    )


@pytest.mark.parametrize(
    "left, sources, reader, name, expected",
    [
        (LkmAsofLeft, set[type[FeatureGroup]](), LkmAsofSum, "lkm_asof_sum", _PAIRED),
        (LkmAsofMade, {LkmAsofRaw}, LkmAsofSum, "lkm_asof_sum", _PAIRED),
        (LkmAsofIndexed, set[type[FeatureGroup]](), LkmAsofSum, "lkm_asof_sum", _PAIRED),
        (LkmAsofLeft, set[type[FeatureGroup]](), LkmAsofKeySum, "lkm_asof_key_sum", [11, 21, 32]),
    ],
    ids=["source_time_column", "computed_time_column", "index_is_the_by_key", "only_the_by_key_read"],
)
def test_an_asof_join_asks_for_its_time_columns(
    left: type[FeatureGroup],
    sources: set[type[FeatureGroup]],
    reader: type[FeatureGroup],
    name: str,
    expected: list[int],
) -> None:
    groups = {left, LkmAsofRight, reader, *sources}

    results = mloda.run_all(**_request([name], {_asof(left)}, groups))

    assert _rows(results, name) == expected


LkmAsofOther = _source("LkmAsofOther", {"lkm_oid": [1, 2, 3], "lkm_oval": [5, 6, 7]})


def _time_reader() -> type[FeatureGroup]:
    base = _reader("LkmTimeColumns", "lkm_time_value", lambda: (Feature("lkm_at"), Feature("lkm_oval")))

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        data["lkm_time_value"] = data["lkm_oval"]
        return data

    return _fg("LkmTimeReader", base, calculate_feature=classmethod(calculate_feature))


def test_a_requested_asof_time_column_joins_over_another_link() -> None:
    reader = _time_reader()
    links = {_asof(LkmAsofLeft), _link(LkmAsofLeft, "lkm_aother", LkmAsofOther, "lkm_oid")}
    groups = {LkmAsofLeft, LkmAsofRight, LkmAsofOther, reader}

    results = mloda.run_all(**_request(["lkm_time_value"], links, groups))

    assert _rows(results, "lkm_time_value") == [5, 6, 7]


_HUB: dict[str, list[Any]] = {"lkm_ha": [1, 2], "lkm_hb": [2, 1], "lkm_hy": [7, 8], "lkm_hv": [100, 200]}
_BATCH_A: dict[str, list[Any]] = {"lkm_ka": [1, 2], "lkm_sy": [7, 8]}
_BATCH_B: dict[str, list[Any]] = {"lkm_kb": [2, 1], "lkm_sy": [7, 8]}
LkmHub = _source("LkmHub", _HUB)
LkmSide = _source("LkmSide", {**_BATCH_A, **_BATCH_B})
LkmSideBase = _source("LkmSideBase", {"lkm_sy": [7, 8]})
LkmSideA = _source("LkmSideA", _BATCH_A, base=LkmSideBase)
LkmSideB = _source("LkmSideB", _BATCH_B, base=LkmSideBase)
LkmBatches = _reader(
    "LkmBatches",
    "lkm_batches",
    lambda: (Feature("lkm_hv"), Feature("lkm_ka", {"lkm_batch": 1}), Feature("lkm_kb", {"lkm_batch": 2})),
)


@pytest.mark.parametrize(
    "right_a, right_b, sources",
    [(LkmSide, LkmSide, {LkmSide}), (LkmSideBase, LkmSideB, {LkmSideA, LkmSideB})],
    ids=["one_group", "base_and_subclass"],
)
def test_batches_named_after_their_first_key_column_share_a_later_one(
    right_a: type[FeatureGroup], right_b: type[FeatureGroup], sources: set[type[FeatureGroup]]
) -> None:
    links = {
        Link.inner(JoinSpec(LkmHub, ("lkm_ha", "lkm_hy")), JoinSpec(right_a, ("lkm_ka", "lkm_sy"))),
        Link.inner(JoinSpec(LkmHub, ("lkm_hb", "lkm_hy")), JoinSpec(right_b, ("lkm_kb", "lkm_sy"))),
    }

    results = mloda.run_all(**_request(["lkm_batches"], links, {LkmHub, LkmBatches, *sources}))

    assert _rows(results, "lkm_batches") == [103, 203]
