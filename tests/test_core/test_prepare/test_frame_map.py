"""Unit tests of mloda.core.prepare.frame_map."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from typing import Any
from uuid import UUID, uuid4

import pytest

from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.core.prepare.frame_map import FrameMap, build_frame_map, own_frame_blind, seeds_frame
from mloda.provider import ComputeFramework, FeatureGroup
from mloda.user import (
    ColumnCollisionError,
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
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.test_core.test_prepare.link_side_paths_probe import (
    HD_DIAMOND_LINK_GROUPS,
    HD_LINK,
    HD_LINK_MIRROR_GROUPS,
    XP_LINK,
    HdC,
    HdCPandas,
    HdD,
    HdP,
    HdRootA,
    XpP,
    XpRootA,
    XpRootB,
    XpX,
)
from tests.helpers.column_twin_groups import (
    FilterA,
    FilterB,
    FilterCofA,
    FilterDofAB,
    FilterEofSrcA,
    FilterSource,
    TwinAppend,
    TwinArrowSource,
    TwinConsumer,
    TwinDiamond,
    TwinHop,
    TwinHopConsumer,
    TwinJoinedInput,
    TwinJoinReplace,
    TwinJoinReplaceReader,
    TwinLeft,
    TwinPartsGroup,
    TwinReadA,
    TwinReadB,
    TwinReplace,
    TwinRight,
    TwinSource,
    twin,
)

_ALL = {
    TwinSource,
    TwinAppend,
    TwinConsumer,
    TwinDiamond,
    TwinReadA,
    TwinReadB,
    TwinArrowSource,
    TwinHop,
    TwinHopConsumer,
    TwinPartsGroup,
    TwinReplace,
    TwinLeft,
    TwinRight,
    TwinJoinedInput,
    TwinJoinReplace,
    TwinJoinReplaceReader,
}

Planned = Callable[..., tuple[list[Any], FrameMap]]


@pytest.fixture
def planned(monkeypatch: pytest.MonkeyPatch) -> Planned:
    """Plan a request through mloda.prepare and return the pre-add_tfs steps with their FrameMap."""
    seen: list[tuple[list[Any], Any]] = []
    original = ExecutionPlan.add_joinstep

    def spy(self: ExecutionPlan, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        seen.append((list(result), args[2]))
        return result

    monkeypatch.setattr(ExecutionPlan, "add_joinstep", spy)

    def plan(
        features: list[Feature],
        frameworks: list[type[ComputeFramework]] | None = None,
        links: set[Link] | None = None,
        groups: set[type[FeatureGroup]] = _ALL,
        global_filter: GlobalFilter | None = None,
        refused: bool = False,
    ) -> tuple[list[Any], FrameMap]:
        # Only a plan the request is expected to refuse may raise a plain ValueError.
        with suppress(ColumnCollisionError, *((ValueError,) if refused else ())):
            mloda.prepare(
                features,
                compute_frameworks=frameworks or [PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(groups),
                links=links,
                global_filter=global_filter,
            )
        steps, graph = seen[-1]
        return steps, build_frame_map(steps, graph)

    return plan


def _join_links() -> set[Link]:
    index = Index(("idx",))
    return {Link.inner(JoinSpec(TwinLeft, index), JoinSpec(TwinRight, index))}


def _steps(steps: list[Any], group: type[FeatureGroup]) -> list[FeatureGroupStep]:
    return [s for s in steps if isinstance(s, FeatureGroupStep) and s.feature_group is group]


def _one(steps: list[Any], group: type[FeatureGroup]) -> FeatureGroupStep:
    found = _steps(steps, group)
    assert len(found) == 1
    return found[0]


def _collided(frame_map: FrameMap) -> list[tuple[str, set[Any]]]:
    return [(c.name, {s.uuid for s in c.steps}) for c in frame_map.collisions()]


class TestFrames:
    def test_root_step_is_its_own_frame(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_x", "a")])

        root = _one(steps, TwinSource)

        assert frame_map.frames_of(root) == frozenset({("step", root.uuid)})

    def test_appending_step_writes_into_the_frame_of_its_input(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_x", "a")])

        root = _one(steps, TwinSource)
        appending = _one(steps, TwinAppend)

        assert frame_map.frames_of(appending) == frame_map.frames_of(root)

    def test_own_frame_step_is_a_frame_of_its_own(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_r", "a")])

        root = _one(steps, TwinSource)
        own = _one(steps, TwinReplace)

        assert own.own_frame
        assert frame_map.frames_of(own) == frozenset({("step", own.uuid)})
        assert frame_map.frames_of(own) != frame_map.frames_of(root)

    def test_step_on_another_framework_is_a_hop_of_the_source_frame(self, planned: Planned) -> None:
        pinned = Feature("twin_h", Options(group={"mode": "a"}), compute_framework="PandasDataFrame")

        steps, frame_map = planned([pinned], [PyArrowTable, PandasDataFrame])

        root = _one(steps, TwinArrowSource)
        hopped = _one(steps, TwinHop)
        assert frame_map.frames_of(hopped) == frozenset({("hop", ("step", root.uuid), PandasDataFrame)})

    def test_a_step_reading_both_sides_of_a_join_is_on_the_join_frame(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_jx", "a")], links=_join_links())

        (joined,) = _steps(steps, TwinJoinedInput)

        (frame,) = frame_map.frames_of(joined)
        assert frame[0] == "join"

    def test_a_join_reader_fed_by_its_own_hop_is_on_the_hop_frame(self, planned: Planned) -> None:
        steps, frame_map = planned(
            [Feature("hd_c")], [PandasDataFrame, PyArrowTable], links={HD_LINK}, groups=HD_DIAMOND_LINK_GROUPS
        )

        root = _one(steps, HdRootA)
        feeder = frame_map.frames_of(_one(steps, HdP))
        assert feeder == frozenset({("hop", ("step", root.uuid), PandasDataFrame)})
        (feeder_frame,) = feeder
        assert frame_map.frames_of(_one(steps, HdC)) == frozenset({("hop", feeder_frame, PyArrowTable)})

    def test_a_redirected_consumer_reading_a_join_is_on_the_hop_frame_of_its_parent(self, planned: Planned) -> None:
        steps, frame_map = planned(
            [Feature("hd_c")], [PandasDataFrame, PyArrowTable], links={HD_LINK}, groups=HD_LINK_MIRROR_GROUPS
        )

        (parent_frame,) = frame_map.frames_of(_one(steps, HdP))
        assert parent_frame[0] == "hop"
        assert frame_map.frames_of(_one(steps, HdCPandas)) == frozenset({parent_frame})

    def test_a_consumer_of_a_hop_fed_join_reader_is_on_the_hop_frame(self, planned: Planned) -> None:
        steps, frame_map = planned(
            [Feature("hd_d")],
            [PandasDataFrame, PyArrowTable],
            links={HD_LINK},
            groups=HD_DIAMOND_LINK_GROUPS | {HdD},
        )

        (reader_frame,) = frame_map.frames_of(_one(steps, HdC))
        assert reader_frame[0] == "hop"
        assert frame_map.frames_of(_one(steps, HdD)) == frozenset({reader_frame})

    def test_a_join_consumer_that_also_reads_a_hopped_parent_is_on_the_join_frame(self, planned: Planned) -> None:
        steps, frame_map = planned(
            [Feature("xp_x")],
            [PandasDataFrame, PyArrowTable],
            links={XP_LINK},
            groups={XpRootA, XpRootB, XpP, XpX},
        )

        (frame,) = frame_map.frames_of(_one(steps, XpX))
        assert frame[0] == "join"

    def test_a_reader_of_a_join_behind_an_own_frame_parent_is_on_the_parent_frame(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_jrx", "a")], links=_join_links())

        parent = _one(steps, TwinJoinReplace)
        reader = _one(steps, TwinJoinReplaceReader)

        assert parent.own_frame
        assert frame_map.frames_of(reader) == frozenset({("step", parent.uuid)})

    def test_a_consumer_of_a_forked_twin_is_on_the_twin_frame_and_the_twin_keeps_its_planned_frame(
        self, planned: Planned
    ) -> None:
        steps, frame_map = planned([twin("twin_c", "a"), twin("twin_x", "b")])
        root = _one(steps, TwinSource)
        (twin_a,) = [
            s for s in _steps(steps, TwinAppend) if {f.options.get("mode") for f in s.features.features} == {"a"}
        ]
        assert twin_a.own_frame

        (consumer,) = _steps(steps, TwinConsumer)

        assert frame_map.frames_of(twin_a) == frozenset({("step", root.uuid)})
        assert frame_map.frames_of(consumer) == frozenset({("step", twin_a.uuid)})

    def test_a_consumer_on_another_framework_is_a_hop_of_the_twin_frame(self, planned: Planned) -> None:
        pinned = [Feature("twin_h", Options(group={"mode": m}), compute_framework="PyArrowTable") for m in "ab"]

        steps, frame_map = planned([*pinned, twin("twin_hc", "a")], [PyArrowTable, PandasDataFrame])

        (twin_a,) = [s for s in _steps(steps, TwinHop) if {f.options.get("mode") for f in s.features.features} == {"a"}]
        (consumer,) = _steps(steps, TwinHopConsumer)
        assert frame_map.frames_of(consumer) == frozenset({("hop", ("step", twin_a.uuid), PandasDataFrame)})

    def test_a_diamond_plans_one_reader_step_per_twin(self, planned: Planned) -> None:
        steps, _ = planned([Feature("twin_dia")])

        assert len(_steps(steps, TwinReadA)) == 1
        assert len(_steps(steps, TwinReadB)) == 1
        assert len(_steps(steps, TwinDiamond)) == 1


_FILTER_GROUPS = {
    FilterSource,
    FilterA,
    FilterB,
    FilterCofA,
    FilterDofAB,
    FilterEofSrcA,
}


def _equal(column: str, value: int) -> GlobalFilter:
    global_filter = GlobalFilter()
    global_filter.add_filter(column, "equal", {"value": value})
    return global_filter


class TestSeedAncestorFrames:
    def test_a_consumer_of_a_filtered_step_is_on_the_filtered_frame(self, planned: Planned) -> None:
        steps, frame_map = planned([Feature("fc_a")], groups=_FILTER_GROUPS, global_filter=_equal("fa", 2))

        root, filtered, consumer = _one(steps, FilterSource), _one(steps, FilterA), _one(steps, FilterCofA)

        assert filtered.own_frame
        assert frame_map.frames_of(filtered) == frame_map.frames_of(root)
        assert frame_map.frames_of(consumer) == frozenset({("step", filtered.uuid)})

    def test_a_reader_of_a_filtered_step_and_a_sibling_stays_on_two_frames(self, planned: Planned) -> None:
        steps, frame_map = planned(
            [Feature("fd_ab")], groups=_FILTER_GROUPS, global_filter=_equal("fa", 2), refused=True
        )

        filtered, root, reader = _one(steps, FilterA), _one(steps, FilterSource), _one(steps, FilterDofAB)

        assert frame_map.frames_of(reader) == frozenset({("step", filtered.uuid), *frame_map.frames_of(root)})


class TestCollisions:
    def test_two_direct_twins_collide_on_the_shared_frame(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_x", "a"), twin("twin_x", "b")])

        twins = _steps(steps, TwinAppend)
        assert len(twins) == 2
        assert frame_map.frames_of(twins[0]) == frame_map.frames_of(twins[1])
        assert _collided(frame_map) == [("twin_x", {s.uuid for s in twins})]

    def test_whole_and_part_collide_on_the_part_column(self, planned: Planned) -> None:
        whole = Feature("twin_w", Options(group={"policy": "raise"}))
        part = Feature("twin_w~part", Options(group={"policy": "flag"}))

        steps, frame_map = planned([whole, part])

        twins = _steps(steps, TwinPartsGroup)
        assert [name for name, _ in _collided(frame_map)] == ["twin_w~part"]
        assert _collided(frame_map)[0][1] == {s.uuid for s in twins}

    def test_twins_collide_across_a_hop(self, planned: Planned) -> None:
        on_arrow = Feature("twin_h", Options(group={"mode": "a"}), compute_framework="PyArrowTable")
        on_pandas = Feature("twin_h", Options(group={"mode": "b"}), compute_framework="PandasDataFrame")

        steps, frame_map = planned([on_arrow, on_pandas], [PyArrowTable, PandasDataFrame])

        twins = _steps(steps, TwinHop)
        assert len(twins) == 2
        assert _collided(frame_map) == [("twin_h", {s.uuid for s in twins})]

    def test_twins_reading_both_sides_of_a_join_collide_on_the_join_frame(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_jx", "a"), twin("twin_jx", "b")], links=_join_links())

        twins = _steps(steps, TwinJoinedInput)
        assert len(twins) == 2
        assert frame_map.frames_of(twins[0]) == frame_map.frames_of(twins[1])
        assert {f[0] for f in frame_map.frames_of(twins[0])} == {"join"}
        assert _collided(frame_map) == [("twin_jx", {s.uuid for s in twins})]

    def test_a_consumer_does_not_hide_the_collision(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_c", "a"), twin("twin_x", "b")])

        assert [name for name, _ in _collided(frame_map)] == ["twin_x"]


class TestNoCollision:
    def test_identical_rerequest_is_one_step(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_x", "a"), twin("twin_c", "a")])

        assert len(_steps(steps, TwinAppend)) == 1
        assert frame_map.collisions() == []

    def test_different_names_on_one_frame_do_not_collide(self, planned: Planned) -> None:
        _, frame_map = planned([twin("twin_x", "a"), twin("twin_y", "b")])

        assert frame_map.collisions() == []

    def test_replaces_rows_twins_sit_on_own_frames(self, planned: Planned) -> None:
        steps, frame_map = planned([twin("twin_r", "a"), twin("twin_r", "b")])

        twins = _steps(steps, TwinReplace)
        assert len(twins) == 2
        assert all(frame_map.frames_of(s) == frozenset({("step", s.uuid)}) for s in twins)
        assert frame_map.collisions() == []


class TestOwnFrameBlind:
    def test_a_node_reached_only_behind_an_own_frame_parent_is_blind(self) -> None:
        step, parent, direct, behind = (uuid4() for _ in range(4))
        parents_of: dict[UUID, set[UUID]] = {step: {parent, direct}, parent: {direct, behind}}

        blind = own_frame_blind({step}, parents_of, lambda n: n == parent)

        assert blind == {behind}

    def test_nothing_is_blind_without_an_own_frame_parent(self) -> None:
        step, parent, grandparent = (uuid4() for _ in range(3))
        parents_of: dict[UUID, set[UUID]] = {step: {parent}, parent: {grandparent}}

        assert own_frame_blind({step}, parents_of, lambda n: False) == set()


class TestSeedsFrame:
    _P, _S, _M, _Q = (uuid4() for _ in range(4))

    @pytest.mark.parametrize(
        ("parent", "lineages", "own", "replacing", "expected"),
        [
            pytest.param("p", {}, set(), set(), False, id="parent_is_the_step"),
            pytest.param("p", {"s": set()}, set(), set(), False, id="parent_not_in_lineage"),
            pytest.param("p", {"s": {"p", "m"}}, {"m"}, set(), True, id="appending_own_frame_in_between"),
            pytest.param("p", {"s": {"p", "m"}}, {"m"}, {"m"}, False, id="replaces_rows_own_frame_in_between"),
            pytest.param("p", {"s": {"p", "m"}, "p": {"q"}}, {"m", "q"}, set(), False, id="keys_not_nested"),
        ],
    )
    def test_the_step_is_a_seeded_copy_only_through_appending_own_frames(
        self, parent: str, lineages: dict[str, set[str]], own: set[str], replacing: set[str], expected: bool
    ) -> None:
        ids = {"p": self._P, "s": self._S, "m": self._M, "q": self._Q}
        step = ids["p"] if parent == "p" and not lineages else ids["s"]
        lineage = {ids[k]: {ids[n] for n in v} for k, v in lineages.items()}

        result = seeds_frame(
            ids[parent],
            step,
            lambda u: lineage.get(u, set()),
            lambda u: u in {ids[n] for n in own},
            lambda u: u not in {ids[n] for n in replacing},
        )

        assert result is expected
