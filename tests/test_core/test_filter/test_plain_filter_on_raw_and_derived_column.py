"""A plain filter that hits a column and the one made from it is refused at plan time."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.provider import ComputeFramework, DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import Domain, Feature, FeatureName, FilterType, GlobalFilter, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable

# The pfr_ prefix keeps these names unique repo-wide.
REGION = "pfr_region"


class PfrRawRegion(DataCreatorFeatureGroup):
    """Source of the raw region column and of the sales beside it."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {REGION, "pfr_sales"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({REGION: [" north ", "South", " north ", "South"], "pfr_sales": [1, 2, 3, 4]})


class PfrCleanRegion(FeatureGroup):
    """Cleans the raw region into a column of the same name."""

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) in {"pfr_clean", REGION}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(REGION, feature_group=PfrRawRegion)}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data[REGION] = data[REGION].str.strip().str.title()
        data["pfr_clean"] = data[REGION]
        return data


class PfrMid(FeatureGroup):
    """A step in between that does not serve the region column."""

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) == "pfr_mid"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(REGION, feature_group=PfrRawRegion)}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["pfr_mid"] = data[REGION]
        return data


class PfrRemoteClean(FeatureGroup):
    """Cleans the region two steps away from the source."""

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) in {"pfr_remote", REGION}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pfr_mid")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data[REGION] = data["pfr_mid"].str.strip().str.title()
        data["pfr_remote"] = data[REGION]
        return data


class PfrStores(DataCreatorFeatureGroup):
    """A table of its own that also has the region column."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {REGION, "pfr_store"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({REGION: ["South", "west", "South"], "pfr_store": [10, 20, 30]})


class PfrDomainRaw(DataCreatorFeatureGroup):
    """Raw region within a domain."""

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("pfr_domain")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pfr_dom_region"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"pfr_dom_region": [" north ", "South"]})


class PfrDomainClean(FeatureGroup):
    """Cleaned region within a domain."""

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("pfr_domain")

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) in {"pfr_dom_clean", "pfr_dom_region"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pfr_dom_region", feature_group=PfrDomainRaw)}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["pfr_dom_region"] = data["pfr_dom_region"].str.strip().str.title()
        data["pfr_dom_clean"] = data["pfr_dom_region"]
        return data


class PfrSharedSource(DataCreatorFeatureGroup):
    """Feeds two unrelated chains; serves the filter column only to features that carry the flag."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pfr_sh_input", "pfr_sh_carrier", "pfr_sh_region"}

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        if str(feature_name) == "pfr_sh_region":
            return options.get("pfr_sh_flag") is True
        return str(feature_name) in {"pfr_sh_input", "pfr_sh_carrier"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame(
            {"pfr_sh_input": [1, 2], "pfr_sh_carrier": [3, 4], "pfr_sh_region": ["South", "west"]},
        )


class PfrSharedDerived(FeatureGroup):
    """Reads the source feature without the flag and has its own filter column."""

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) in {"pfr_sh_derived", "pfr_sh_region"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pfr_sh_input")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["pfr_sh_derived"] = data["pfr_sh_input"]
        data["pfr_sh_region"] = "South"
        return data


class PfrDualRaw(DataCreatorFeatureGroup):
    """Source that runs on two frameworks."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pfr_dual_region", "pfr_dual_sales"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame, PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"pfr_dual_region": ["N", "S", "S"], "pfr_dual_sales": [1, 2, 3]}


class PfrDualClean(FeatureGroup):
    """Derived from the two-framework source, under the same column name."""

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) in {"pfr_dual_clean", "pfr_dual_region"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pfr_dual_region", feature_group=PfrDualRaw)}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame, PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data


class PfrBaseRaw(DataCreatorFeatureGroup):
    """Source that a derived group subclasses."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pfr_base_region"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"pfr_base_region": [" north ", "South"]})


class PfrSubClean(PfrBaseRaw):
    """Derived group that subclasses its source; serves the region only to flagged features."""

    @classmethod
    def input_data(cls) -> None:
        return None

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        if str(feature_name) == "pfr_base_region":
            return options.get("pfr_sub_flag") is True
        return str(feature_name) == "pfr_sub_clean"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pfr_base_region", feature_group=PfrBaseRaw)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["pfr_sub_clean"] = data["pfr_base_region"].str.strip().str.title()
        return data


_ENABLED = PluginCollector.enabled_feature_groups(
    {
        PfrRawRegion,
        PfrCleanRegion,
        PfrMid,
        PfrRemoteClean,
        PfrStores,
        PfrDomainRaw,
        PfrDomainClean,
        PfrSharedSource,
        PfrSharedDerived,
    }
)


def _line(group: type[FeatureGroup]) -> str:
    return f'Feature("{REGION}", feature_group={group.__name__})'


def _plain(value: str) -> GlobalFilter:
    global_filter = GlobalFilter()
    global_filter.add_filter(REGION, FilterType.EQUAL, {"value": value})
    return global_filter


def _scoped(*scopes: tuple[type[FeatureGroup], str]) -> GlobalFilter:
    global_filter = GlobalFilter()
    for group, value in scopes:
        global_filter.add_filter(Feature(REGION, feature_group=group), FilterType.EQUAL, {"value": value})
    return global_filter


def _refusal(features: list[Feature | str], global_filter: GlobalFilter) -> ColumnCollisionError:
    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(
            features,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_ENABLED,
            global_filter=global_filter,
        )
    return raised.value


def _columns(features: list[Feature | str], global_filter: GlobalFilter) -> dict[str, list[Any]]:
    results = mloda.run_all(
        features,
        compute_frameworks=[PandasDataFrame],
        plugin_collector=_ENABLED,
        global_filter=global_filter,
    )
    return {str(column): frame[column].tolist() for frame in results for column in frame.columns}


def _attached_groups(features: list[Feature | str], global_filter: GlobalFilter) -> set[str]:
    session = mloda.prepare(
        features,
        compute_frameworks=[PandasDataFrame],
        plugin_collector=_ENABLED,
        global_filter=global_filter,
    )
    assert session.global_filter is not None
    return {group.__name__ for group, _name in session.global_filter.collection}


@pytest.mark.parametrize(
    ("requested", "derived", "planned"),
    [
        (["pfr_clean"], PfrCleanRegion, ("pfr_clean", REGION)),
        (["pfr_clean", "pfr_sales"], PfrCleanRegion, ("pfr_clean", REGION, "pfr_sales")),
        (["pfr_sales", "pfr_clean"], PfrCleanRegion, ("pfr_clean", REGION, "pfr_sales")),
        (["pfr_remote"], PfrRemoteClean, (REGION, "pfr_remote")),
    ],
    ids=["clean", "clean_then_sales", "sales_then_clean", "group_in_between"],
)
def test_plain_filter_on_a_column_and_the_one_made_from_it_is_refused(
    requested: list[Feature | str], derived: type[FeatureGroup], planned: tuple[str, ...]
) -> None:
    error = _refusal(requested, _plain("North"))

    message = str(error)
    assert _line(PfrRawRegion) in message
    assert _line(derived) in message
    assert message.index(_line(PfrRawRegion)) < message.index(_line(derived))
    hint = message.split(_line(derived))[1]
    assert PfrRawRegion.__name__ in hint
    assert derived.__name__ not in hint
    assert error.feature == REGION
    assert error.feature_group == ", ".join(sorted([PfrRawRegion.__name__, derived.__name__]))
    assert error.planned_names == planned
    assert error.reason == "filter"


def test_two_derived_groups_are_both_named_as_made_from_the_raw_group() -> None:
    message = str(_refusal(["pfr_clean", "pfr_remote"], _plain("North")))

    assert _line(PfrCleanRegion) in message
    assert _line(PfrRemoteClean) in message
    before = message.split("Name the group")[0]
    subjects, made_from = before.split("from data of")
    assert PfrCleanRegion.__name__ in subjects
    assert PfrRemoteClean.__name__ in subjects
    assert PfrRawRegion.__name__ in made_from
    assert PfrCleanRegion.__name__ not in made_from
    assert PfrRemoteClean.__name__ not in made_from


def test_an_independent_table_is_a_second_source_in_the_refusal() -> None:
    message = str(_refusal(["pfr_clean", "pfr_store"], _plain("South")))

    lines = [_line(PfrRawRegion), _line(PfrStores), _line(PfrCleanRegion)]
    assert all(line in message for line in lines), message
    assert sorted(lines, key=message.index) == lines
    assert PfrStores.__name__ not in message.split("Name the group")[0]
    hint = message.split(_line(PfrCleanRegion))[1]
    assert "each" in hint
    assert PfrRawRegion.__name__ in hint
    assert PfrStores.__name__ in hint
    assert PfrCleanRegion.__name__ not in hint


def test_one_filter_for_each_source_gives_the_rows_of_the_plain_filter() -> None:
    columns = _columns(["pfr_clean", "pfr_store"], _scoped((PfrRawRegion, "South"), (PfrStores, "South")))

    assert columns == {"pfr_clean": ["South", "South"], "pfr_store": [10, 30]}


@pytest.mark.parametrize(
    ("scopes", "sales"),
    [
        ([(PfrRawRegion, " north ")], [1, 3]),
        ([(PfrCleanRegion, "North")], [1, 2, 3, 4]),
        ([(PfrRawRegion, " north "), (PfrCleanRegion, "North")], [1, 3]),
    ],
    ids=["names_raw", "names_cleaned", "one_per_group"],
)
def test_a_filter_that_names_its_group_runs(scopes: list[tuple[type[FeatureGroup], str]], sales: list[int]) -> None:
    columns = _columns(["pfr_clean", "pfr_sales"], _scoped(*scopes))

    assert columns == {"pfr_clean": ["North", "North"], "pfr_sales": sales}


def test_a_filter_with_a_domain_is_not_refused() -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature("pfr_dom_region", domain="pfr_domain"), FilterType.EQUAL, {"value": "South"})

    attached = _attached_groups(["pfr_dom_clean"], global_filter)

    assert attached == {PfrDomainRaw.__name__, PfrDomainClean.__name__}


def test_independent_tables_with_the_column_are_not_refused() -> None:
    attached = _attached_groups(["pfr_sales", "pfr_store"], _plain("South"))

    assert attached == {PfrRawRegion.__name__, PfrStores.__name__}


def test_one_source_class_serving_two_unrelated_chains_is_not_refused() -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter("pfr_sh_region", FilterType.EQUAL, {"value": "South"})
    carrier = Feature("pfr_sh_carrier", Options(group={"pfr_sh_flag": True}))

    session = mloda.prepare(
        ["pfr_sh_derived", carrier],
        compute_frameworks=[PandasDataFrame],
        plugin_collector=_ENABLED,
        global_filter=global_filter,
    )

    assert session.global_filter is not None
    hits = {
        (group.__name__, str(name)) for (group, name, _uuid), matched in session.global_filter.probes.items() if matched
    }
    assert hits == {(PfrSharedSource.__name__, "pfr_sh_carrier"), (PfrSharedDerived.__name__, "pfr_sh_derived")}


@pytest.mark.parametrize("scope", [None, PfrDualRaw], ids=["plain", "names_the_source"])
def test_a_filter_is_kept_when_a_pinned_twin_is_requested(scope: type[FeatureGroup] | None) -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature("pfr_dual_region", feature_group=scope), FilterType.EQUAL, {"value": "S"})

    results = mloda.run_all(
        ["pfr_dual_sales", "pfr_dual_region", Feature("pfr_dual_region", compute_framework="PandasDataFrame")],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        plugin_collector=PluginCollector.enabled_feature_groups({PfrDualRaw}),
        global_filter=global_filter,
    )

    frames = [frame if isinstance(frame, pd.DataFrame) else frame.to_pandas() for frame in results]
    sales = [frame["pfr_dual_sales"].tolist() for frame in frames if "pfr_dual_sales" in frame.columns]
    assert sales == [[2, 3]]


@pytest.mark.parametrize("pinned_first", [False, True], ids=["derived_first", "pinned_first"])
def test_the_refusal_survives_a_fold_of_the_raw_input(pinned_first: bool) -> None:
    pinned = Feature("pfr_dual_region", feature_group=PfrDualRaw, compute_framework="PandasDataFrame")
    requested: list[Feature | str] = [pinned, "pfr_dual_clean"] if pinned_first else ["pfr_dual_clean", pinned]
    global_filter = GlobalFilter()
    global_filter.add_filter("pfr_dual_region", FilterType.EQUAL, {"value": "S"})

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(
            requested,
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({PfrDualRaw, PfrDualClean}),
            global_filter=global_filter,
        )

    assert raised.value.reason == "filter"


def test_the_refusal_says_that_naming_the_source_covers_its_subclass() -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter("pfr_base_region", FilterType.EQUAL, {"value": "South"})

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(
            [Feature("pfr_sub_clean", Options(context={"pfr_sub_flag": True}))],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups({PfrBaseRaw, PfrSubClean}),
            global_filter=global_filter,
        )

    message = str(raised.value)
    sentences = [sentence for sentence in message.split(". ") if sentence.startswith("Naming ")]
    assert len(sentences) == 1, message
    assert PfrBaseRaw.__name__ in sentences[0]
    assert PfrSubClean.__name__ in sentences[0]
