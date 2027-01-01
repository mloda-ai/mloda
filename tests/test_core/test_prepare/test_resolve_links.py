"""Link ordering: the trekker sort key, and no id lost when two collide on one position."""

from collections import OrderedDict
from uuid import uuid4

import pytest

from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
from mloda.core.prepare.resolve_compute_frameworks import ResolveComputeFrameworks
from mloda.core.prepare.resolve_links import LinkTrekker, trekker_content_key
from mloda._testing.compute_framework.merge_suite import make_merge_link
from mloda.user import Index
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame


def test_order_ordered_ids_by_relation_keeps_both_ids_that_collide_on_one_position() -> None:
    trekker = LinkTrekker()
    uuid_a = uuid4()
    uuid_b = uuid4()
    uuid_c = uuid4()

    trekker.order = OrderedDict(
        [
            (uuid_a, set()),
            (uuid_b, set()),
            (uuid_c, {uuid_a, uuid_b}),
        ]
    )

    trekker.order_ordered_ids_by_relation()

    assert list(trekker.order.keys()) == [uuid_c, uuid_a, uuid_b]


def test_order_ordered_ids_by_relation_respects_precedence_among_colliding_ids() -> None:
    """Colliding entries (A, B) that both precede D must keep their own relative precedence order."""
    trekker = LinkTrekker()
    uuid_a = uuid4()
    uuid_b = uuid4()
    uuid_c = uuid4()
    uuid_d = uuid4()
    uuid_z = uuid4()

    trekker.order = OrderedDict(
        [
            (uuid_c, {uuid_a}),
            (uuid_a, {uuid_z}),
            (uuid_b, {uuid_a}),
            (uuid_d, {uuid_a, uuid_b}),
        ]
    )

    trekker.order_ordered_ids_by_relation()

    order_index = {uuid_id: pos for pos, uuid_id in enumerate(trekker.order.keys())}

    assert order_index[uuid_c] < order_index[uuid_a]
    assert order_index[uuid_b] < order_index[uuid_a]
    assert order_index[uuid_d] < order_index[uuid_a]
    assert order_index[uuid_d] < order_index[uuid_b]


def test_order_ordered_ids_by_relation_does_not_reorder_an_already_valid_order() -> None:
    """An id with no relation to anything must not be pulled ahead of a later, unrelated-but-required successor."""
    trekker = LinkTrekker()
    uuid_p = uuid4()
    uuid_q = uuid4()
    uuid_r = uuid4()

    trekker.order = OrderedDict(
        [
            (uuid_p, {uuid_q}),
            (uuid_q, set()),
            (uuid_r, set()),
        ]
    )

    trekker.order_ordered_ids_by_relation()

    assert list(trekker.order.keys()) == [uuid_p, uuid_q, uuid_r]


def test_order_ordered_ids_by_relation_treats_a_self_edge_as_a_no_op() -> None:
    """A self-referencing entry imposes no real ordering constraint and must not be pushed after unrelated ids."""
    trekker = LinkTrekker()
    uuid_k = uuid4()
    uuid_m = uuid4()

    trekker.order = OrderedDict(
        [
            (uuid_k, {uuid_k}),
            (uuid_m, set()),
        ]
    )

    trekker.order_ordered_ids_by_relation()

    assert list(trekker.order.keys()) == [uuid_k, uuid_m]


@pytest.mark.parametrize("keyed", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER, JoinType.ASOF])
@pytest.mark.parametrize("stack", [JoinType.APPEND, JoinType.UNION])
def test_trekker_content_key_sorts_stacks_before_keyed_joins(stack: JoinType, keyed: JoinType) -> None:
    config = AsOfJoinConfig("t", "t") if keyed is JoinType.ASOF else None
    stack_link = make_merge_link(stack, Index(("k",)), Index(("k",)))
    keyed_link = make_merge_link(keyed, Index(("k",)), Index(("k",)), config)

    stack_key = trekker_content_key((stack_link, PandasDataFrame, PandasDataFrame))
    keyed_key = trekker_content_key((keyed_link, PandasDataFrame, PandasDataFrame))

    assert stack_key < keyed_key


@pytest.mark.parametrize("swap", [False, True], ids=["first_second", "second_first"])
def test_a_link_waiting_for_two_links_is_placed_once_after_both(swap: bool) -> None:
    waiting, first, second = (
        (make_merge_link(JoinType.INNER, Index((key,)), Index((key,))), PandasDataFrame, PandasDataFrame)
        for key in ("waiting", "first", "second")
    )
    trekker = LinkTrekker()
    trekker.order = OrderedDict([(first[0].uuid, {waiting[0].uuid}), (second[0].uuid, {waiting[0].uuid})])
    earlier = [second, first] if swap else [first, second]

    queue = ResolveComputeFrameworks().order_queue_by_trekker_order([waiting, *earlier], trekker)

    assert queue == [*earlier, waiting]


def test_placing_a_link_releases_the_held_links_in_cascade() -> None:
    first, second, third = (
        (make_merge_link(JoinType.INNER, Index((key,)), Index((key,))), PandasDataFrame, PandasDataFrame)
        for key in ("first", "second", "third")
    )
    trekker = LinkTrekker()
    trekker.order = OrderedDict([(first[0].uuid, {second[0].uuid}), (second[0].uuid, {third[0].uuid})])

    queue = ResolveComputeFrameworks().order_queue_by_trekker_order([third, second, first], trekker)

    assert queue == [first, second, third]
