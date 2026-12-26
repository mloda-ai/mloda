"""A join column that one side holds twice is ambiguous: every join refuses it and names the column and its side."""

from typing import Any

import pyarrow as pa
import pytest

from mloda._testing.compute_framework.merge_suite import make_merge_link
from mloda._testing.framework_adapter import DuckDBAdapter, FrameworkAdapter, PandasAdapter, PyArrowAdapter
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import Feature, FeatureName, Index, JoinSpec, Link, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable

# polars and python_dict frames cannot hold a name twice; a duckdb one can only after a raw projection, see below.
_ADAPTERS: list[type[FrameworkAdapter]] = [PyArrowAdapter, PandasAdapter]


def _merge(adapter_cls: type[FrameworkAdapter], left: pa.Table, right: pa.Table, link: Link) -> Any:
    with adapter_cls() as adapter:
        engine = adapter.compute_framework().merge_engine()(adapter.connection)
        return engine.merge(adapter.from_arrow(left), adapter.from_arrow(right), link)


def _message(column: str, side: str, left_index: Index, right_index: Index) -> str:
    return (
        f"Cannot join on column '{column}': it occurs more than once on the {side} side. "
        f"Left index: {left_index.index}, right index: {right_index.index}."
    )


@pytest.mark.parametrize("adapter_cls", _ADAPTERS)
@pytest.mark.parametrize("jointype", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER])
@pytest.mark.parametrize("side", ["left", "right"])
def test_equi_join_on_repeated_key_raises(side: str, jointype: JoinType, adapter_cls: type[FrameworkAdapter]) -> None:
    repeated = pa.table([[1, 2], ["x", "y"], ["p", "q"]], names=["id", "note", "note"])
    once = pa.table({"id": [1, 2], "remark": ["x", "y"], "c": [1, 2]})
    repeated_index, once_index = Index(("id", "note")), Index(("id", "remark"))
    if side == "left":
        left, right, left_index, right_index = repeated, once, repeated_index, once_index
    else:
        left, right, left_index, right_index = once, repeated, once_index, repeated_index

    with pytest.raises(ValueError) as error:
        _merge(adapter_cls, left, right, make_merge_link(jointype, left_index, right_index))

    assert _message("note", side, left_index, right_index) in str(error.value)


@pytest.mark.parametrize("side", ["left", "right"])
def test_join_on_key_repeated_by_a_duckdb_projection_raises(side: str) -> None:
    index = Index(("note",))
    with DuckDBAdapter() as adapter:
        once = adapter.from_arrow(pa.table({"note": ["x", "y"], "c": [1, 2]}))
        repeated = adapter.from_arrow(pa.table({"note": ["x", "y"], "id": [1, 2]})).project("*, 'p' AS note")
        left, right = (repeated, once) if side == "left" else (once, repeated)
        engine = adapter.compute_framework().merge_engine()(adapter.connection)

        with pytest.raises(ValueError) as error:
            engine.merge(left, right, make_merge_link(JoinType.INNER, index, index))

    assert _message("note", side, index, index) in str(error.value)


@pytest.mark.parametrize("adapter_cls", _ADAPTERS)
@pytest.mark.parametrize("column", ["k", "t"], ids=["by_key", "time_column"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_asof_join_on_repeated_column_raises(side: str, column: str, adapter_cls: type[FrameworkAdapter]) -> None:
    repeated = pa.table([[1, 1], [3, 10], [7, 8]], names=["k", "t", column])
    once = pa.table({"k": [1], "t": [5], "v": [9]})
    left, right = (repeated, once) if side == "left" else (once, repeated)
    index = Index(("k",))
    config = AsOfJoinConfig(left_time_column="t", right_time_column="t")

    with pytest.raises(ValueError) as error:
        _merge(adapter_cls, left, right, make_merge_link(JoinType.ASOF, index, index, config))

    assert _message(column, side, index, index) in str(error.value)


def _source(name: str, column: str, table: pa.Table) -> type[FeatureGroup]:
    def feature_names_supported(cls: Any) -> set[str]:
        return {column}

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        return table

    def compute_framework_rule(cls: Any) -> set[Any]:
        return {PyArrowTable}

    namespace = {
        "__module__": __name__,
        "feature_names_supported": classmethod(feature_names_supported),
        "calculate_feature": classmethod(calculate_feature),
        "compute_framework_rule": classmethod(compute_framework_rule),
    }
    return type(name, (DataCreatorFeatureGroup,), namespace)


_SourceA = _source("RepeatedKeySourceA", "rk_a", pa.table({"id": [1, 2], "rk_a": [1, 2], "note": ["x", "y"]}))
_SourceB = _source("RepeatedKeySourceB", "rk_b", pa.table({"id": [1, 2], "rk_b": [3, 4], "note": ["p", "q"]}))
_SourceC = _source("RepeatedKeySourceC", "rk_c", pa.table({"note": ["x", "y"], "rk_c": [5, 6]}))


class RepeatedKeyConsumer(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("rk_a"), Feature("rk_b"), Feature("rk_c")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(cls.get_class_name(), data["rk_a"])

    @classmethod
    def compute_framework_rule(cls) -> set[Any]:
        return {PyArrowTable}


def test_join_on_a_column_an_earlier_join_repeated_names_the_cause() -> None:
    """Two joined sources both return an extra `note`; the next link joins on it."""
    id_index, note_index = Index(("id",)), Index(("note",))
    links = {
        Link.inner(JoinSpec(_SourceA, id_index), JoinSpec(_SourceB, id_index)),
        Link.inner(JoinSpec(_SourceA, note_index), JoinSpec(_SourceC, note_index)),
    }

    with pytest.raises(ValueError, match="Cannot join on column 'note': it occurs more than once on the left side"):
        mloda.run_all(
            [RepeatedKeyConsumer.get_class_name()],
            links=links,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {_SourceA, _SourceB, _SourceC, RepeatedKeyConsumer}
            ),
        )
