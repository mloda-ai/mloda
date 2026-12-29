"""Regression tests for link ordering cycles and transitive releases in order_queue_by_trekker_order (#3758)."""

from __future__ import annotations

from typing import Any

import pytest

from mloda.core.prepare.resolve_compute_frameworks import ResolveComputeFrameworks
from mloda.core.prepare.resolve_links import LinkTrekker
from mloda.provider import DataCreatorFeatureGroup, FeatureGroup
from mloda.user import Feature, JoinSpec, Link, PluginCollector, mloda
from mloda.user.pandas import PandasDataFrame as Pandas
from mloda.user.polars import PolarsLazyDataFrame as Polars
from mloda.user.pyarrow import PyArrowTable as PyArrow


def _make_source(name: str, framework: Any) -> type[FeatureGroup]:
    return type(
        name,
        (DataCreatorFeatureGroup,),
        {
            "compute_framework_rule": classmethod(lambda cls: {framework}),
            "calculate_feature": classmethod(lambda cls, data, features: {name: [1, 2], "id": [1, 2]}),
        },
    )


def _make_reader(names: list[str]) -> type[FeatureGroup]:
    class Reader(FeatureGroup):
        def input_features(self, options: Any, feature_name: Any) -> set[Feature]:
            return {Feature(name) for name in names}

        @classmethod
        def compute_framework_rule(cls) -> set[Any]:
            return {Pandas}

        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            return data["id"]

    return Reader


def test_three_link_framework_cycle_reports_the_cycle_instead_of_dropping_links() -> None:
    """Right/inner links across frameworks forming a 3-cycle must fail naming all three links, not discriminators."""
    specs = [("P", Pandas), ("Q", PyArrow), ("R", Polars), ("S", PyArrow)]
    groups = [_make_source(name, framework) for name, framework in specs]
    g0, g1, g2, g3 = (JoinSpec(group, "id") for group in groups)
    link_qp = Link.right(g1, g0)
    link_pr = Link.inner(g0, g2)
    link_rs = Link.inner(g2, g3)
    links = {link_qp, link_pr, link_rs}
    reader = _make_reader([name for name, _ in specs])

    with pytest.raises(ValueError) as exc_info:
        mloda.run_all(
            ["Reader"],
            compute_frameworks=[Pandas, Polars, PyArrow],
            plugin_collector=PluginCollector.enabled_feature_groups({*groups, reader}),
            links=links,
        )

    message = str(exc_info.value)
    assert "circular" in message.lower()
    assert "discriminator" not in message.lower()
    assert "no join step was planned" not in message.lower()
    for link in (link_qp, link_pr, link_rs):
        assert str(link) in message

    del groups, reader, links, link_qp, link_pr, link_rs


def _simple_link(tag: str) -> Link:
    g_a = _make_source(f"A_{tag}", Pandas)
    g_b = _make_source(f"B_{tag}", PyArrow)
    return Link.inner(JoinSpec(g_a, "id"), JoinSpec(g_b, "id"))


def test_order_queue_releases_multi_step_chains_without_dropping_links() -> None:
    """A -> B -> C arriving as C, B, A must release both B and C after A."""
    link_a, link_b, link_c = _simple_link("a"), _simple_link("b"), _simple_link("c")
    trekker = LinkTrekker()
    trekker.order[link_a.uuid] = {link_b.uuid}
    trekker.order[link_b.uuid] = {link_c.uuid}
    queue = [(link_c, Pandas, PyArrow), (link_b, Pandas, PyArrow), (link_a, Pandas, PyArrow)]

    ordered = ResolveComputeFrameworks().order_queue_by_trekker_order(queue, trekker)

    assert [entry[0] for entry in ordered] == [link_a, link_b, link_c]


def test_order_queue_keeps_duplicate_link_entries_when_released() -> None:
    """Two queue entries sharing one link uuid must both be released once prerequisites are placed."""
    link_a, link_b = _simple_link("dup_a"), _simple_link("dup_b")
    trekker = LinkTrekker()
    trekker.order[link_a.uuid] = {link_b.uuid}
    entry_b1 = (link_b, Pandas, PyArrow)
    entry_b2 = (link_b, PyArrow, Pandas)
    queue = [entry_b1, entry_b2, (link_a, Pandas, PyArrow)]

    ordered = ResolveComputeFrameworks().order_queue_by_trekker_order(queue, trekker)

    assert ordered == [(link_a, Pandas, PyArrow), entry_b1, entry_b2]


def test_order_queue_treats_self_edge_as_a_no_op() -> None:
    """A self-ordering entry must not strand its own link."""
    link_a = _simple_link("self")
    trekker = LinkTrekker()
    trekker.order[link_a.uuid] = {link_a.uuid}
    queue = [(link_a, Pandas, PyArrow)]

    ordered = ResolveComputeFrameworks().order_queue_by_trekker_order(queue, trekker)

    assert ordered == queue


def test_order_queue_raises_on_unmet_non_cyclic_dependency() -> None:
    """A link waiting on a prerequisite absent from the queue must raise naming both links."""
    link_a, link_b = _simple_link("missing_a"), _simple_link("missing_b")
    trekker = LinkTrekker()
    trekker.order[link_a.uuid] = {link_b.uuid}
    queue = [(link_b, Pandas, PyArrow)]

    with pytest.raises(ValueError) as exc_info:
        ResolveComputeFrameworks().order_queue_by_trekker_order(queue, trekker)

    message = str(exc_info.value)
    assert str(link_b) in message
    assert str(link_a.uuid) in message
