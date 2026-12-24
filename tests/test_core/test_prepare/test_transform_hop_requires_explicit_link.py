"""A FeatureGroupStep whose parents live on different, unlinked source-framework instances
must raise a "missing Links" ValueError at plan-build time, not silently bind only one hop's data.
"""

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.core.runtime.run import ExecutionOrchestrator
from mloda.provider import ComputeFramework, FeatureGroup, FeatureSet, DataCreatorFeatureGroup
from mloda.user import Feature, FeatureName, JoinSpec, Link, Options, ParallelizationMode, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.helpers.probe_runner import run_probes
from tests.test_core.test_prepare import link_side_paths_probe as hd_probe
from tests.test_core.test_runtime.forced_step_order import by_feature_name, force_step_order


class UnlinkedRootA(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"unlinked_root_a"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        import pandas as pd

        return pd.DataFrame({"unlinked_root_a": [1, 2, 3]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class UnlinkedRootB(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"unlinked_root_b"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        import pandas as pd

        return pd.DataFrame({"unlinked_root_b": [10, 20, 30]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class UnlinkedConsumer(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("unlinked_root_a"), Feature("unlinked_root_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        if "unlinked_root_a" in data.column_names:
            return data.append_column("unlinked_consumer_result", data["unlinked_root_a"])
        if "unlinked_root_b" in data.column_names:
            return data.append_column("unlinked_consumer_result", data["unlinked_root_b"])
        raise ValueError(f"neither present: {data.column_names}")

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"unlinked_consumer_result"}


def test_two_unlinked_source_framework_instances_raise_missing_links_error_at_prepare_time() -> None:
    with pytest.raises(ValueError) as exc_info:
        mloda.prepare(
            features=[Feature("unlinked_consumer_result")],
            links=set(),
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({UnlinkedRootA, UnlinkedRootB, UnlinkedConsumer}),
        )

    error_message = str(exc_info.value)

    assert "Link" in error_message, "Error should mention Links as the missing piece of guidance"
    assert "UnlinkedRootA" in error_message, "Error should name the first conflicting upstream feature group"
    assert "UnlinkedRootB" in error_message, "Error should name the second conflicting upstream feature group"


# A consumer needing a plain hop from a case-override subclass (same family as
# a join's own source side) plus that join's own destination side is fully covered by the single
# declared Link, so it must plan and run under every PYTHONHASHSEED, not just some of them.
_SUBCLASS_LINKED_HOP_AND_JOIN_PROBE = Path(__file__).with_name("subclass_linked_hop_and_join_probe.py")
_SUBCLASS_LINKED_HOP_AND_JOIN_SEEDS = [0, 1, 3, 4, 6]
_SUBCLASS_LINKED_HOP_AND_JOIN_EXPECTED = {"outcome": "accepted", "subclass_linked_x": "[111, 222, 333]"}


@pytest.mark.timeout(60)
def test_subclass_linked_plain_hop_and_join_plan_the_same_way_under_every_hash_seed() -> None:
    outputs = run_probes(
        _SUBCLASS_LINKED_HOP_AND_JOIN_PROBE,
        len(_SUBCLASS_LINKED_HOP_AND_JOIN_SEEDS),
        seeds=_SUBCLASS_LINKED_HOP_AND_JOIN_SEEDS,
    )

    assert len(outputs) == len(_SUBCLASS_LINKED_HOP_AND_JOIN_SEEDS)
    for seed, output in zip(_SUBCLASS_LINKED_HOP_AND_JOIN_SEEDS, outputs):
        assert output == _SUBCLASS_LINKED_HOP_AND_JOIN_EXPECTED, (
            f"PYTHONHASHSEED={seed} produced {output}, expected {_SUBCLASS_LINKED_HOP_AND_JOIN_EXPECTED}"
        )


# A consumer reads two plain hops out of one PythonDictFramework source
# (p3_a via P3GateA, p3_b via P3GateB) whose from_feature_group classes, P3A and P3B(P3A), are
# related only by subclassing for code reuse, not by sharing any parent feature/uuid. Unlike the
# case-override case above, neither hop's parent is an ancestor of the other's, and no Link ties
# the two gates together, so `_entries_linked`'s bare `issubclass` check wrongly merges the two
# hops into one binding and drops one column's data instead of keeping both.
_SUBCLASS_SIBLING_PLAIN_HOPS_PROBE = Path(__file__).with_name("subclass_sibling_plain_hops_probe.py")
_SUBCLASS_SIBLING_PLAIN_HOPS_SEEDS = [0, 1, 3, 4, 6]
_SUBCLASS_SIBLING_PLAIN_HOPS_EXPECTED = {"outcome": "accepted", "p3_x": "[6, 8, 10]"}


@pytest.mark.timeout(60)
def test_subclass_sibling_plain_hops_both_survive_under_every_hash_seed() -> None:
    outputs = run_probes(
        _SUBCLASS_SIBLING_PLAIN_HOPS_PROBE,
        len(_SUBCLASS_SIBLING_PLAIN_HOPS_SEEDS),
        seeds=_SUBCLASS_SIBLING_PLAIN_HOPS_SEEDS,
    )

    assert len(outputs) == len(_SUBCLASS_SIBLING_PLAIN_HOPS_SEEDS)
    for seed, output in zip(_SUBCLASS_SIBLING_PLAIN_HOPS_SEEDS, outputs):
        assert output == _SUBCLASS_SIBLING_PLAIN_HOPS_EXPECTED, (
            f"PYTHONHASHSEED={seed} produced {output}, expected {_SUBCLASS_SIBLING_PLAIN_HOPS_EXPECTED}"
        )


# ScRootA and ScRootB(ScRootA) are related only by subclassing for code reuse: each is its own
# independent data creator root with zero shared physical lineage. Since the two parents share no
# ancestor, the plan must reject this shape deterministically at plan-build time with a "missing
# Links" ValueError under every hash seed, for both the cross-framework and same-framework variants,
# never a crash (from the candidate loop in `prepare_tfs_right_cfw` / `_drop_tfs_source_if_possible`
# resolving to the wrong sibling's physical instance) and never a silently-wrong result.
_SUBCLASS_UNRELATED_ROOTS_CROSS_FRAMEWORK_PROBE = Path(__file__).with_name(
    "subclass_unrelated_roots_cross_framework_probe.py"
)
_SUBCLASS_UNRELATED_ROOTS_SAME_FRAMEWORK_PROBE = Path(__file__).with_name(
    "subclass_unrelated_roots_same_framework_probe.py"
)
_SUBCLASS_UNRELATED_ROOTS_SEEDS = [0, 1, 3, 4, 6]


@pytest.mark.timeout(60)
def test_subclass_unrelated_roots_reject_missing_links_under_every_hash_seed() -> None:
    cross_outputs = run_probes(
        _SUBCLASS_UNRELATED_ROOTS_CROSS_FRAMEWORK_PROBE,
        len(_SUBCLASS_UNRELATED_ROOTS_SEEDS),
        seeds=_SUBCLASS_UNRELATED_ROOTS_SEEDS,
    )
    same_outputs = run_probes(
        _SUBCLASS_UNRELATED_ROOTS_SAME_FRAMEWORK_PROBE,
        len(_SUBCLASS_UNRELATED_ROOTS_SEEDS),
        seeds=_SUBCLASS_UNRELATED_ROOTS_SEEDS,
    )

    assert len(cross_outputs) == len(_SUBCLASS_UNRELATED_ROOTS_SEEDS)
    assert len(same_outputs) == len(_SUBCLASS_UNRELATED_ROOTS_SEEDS)

    for seed, output in zip(_SUBCLASS_UNRELATED_ROOTS_SEEDS, cross_outputs):
        assert output["outcome"] == "rejected", (
            f"cross-framework PYTHONHASHSEED={seed} should be rejected with a missing-Links error: {output}"
        )
        assert "depends on parents from" in output["error"], (
            f"cross-framework PYTHONHASHSEED={seed} should hit the plan-time rejection, not a runtime "
            f"KeyError: {output}"
        )
        assert "unlinked sources (missing Links)" in output["error"], (
            f"cross-framework PYTHONHASHSEED={seed} should hit the plan-time rejection, not a runtime "
            f"KeyError: {output}"
        )
        assert "ScRootA" in output["error"], f"cross-framework PYTHONHASHSEED={seed}: {output}"
        assert "ScRootB" in output["error"], f"cross-framework PYTHONHASHSEED={seed}: {output}"

    for seed, output in zip(_SUBCLASS_UNRELATED_ROOTS_SEEDS, same_outputs):
        assert output["outcome"] == "rejected", (
            f"same-framework PYTHONHASHSEED={seed} should be rejected with a missing-Links error: {output}"
        )
        assert "depends on parents from" in output["error"], (
            f"same-framework PYTHONHASHSEED={seed} should hit the plan-time rejection, not a runtime KeyError: {output}"
        )
        assert "unlinked sources (missing Links)" in output["error"], (
            f"same-framework PYTHONHASHSEED={seed} should hit the plan-time rejection, not a runtime KeyError: {output}"
        )
        assert "ScRootA" in output["error"], f"same-framework PYTHONHASHSEED={seed}: {output}"
        assert "ScRootB" in output["error"], f"same-framework PYTHONHASHSEED={seed}: {output}"


# Unlinked parents must be rejected whatever frameworks run, not only when a transform hop is involved.


class _Root(DataCreatorFeatureGroup):
    """Data-creator root: DATA maps column name to values, built in FRAMEWORK's native type."""

    DATA: ClassVar[dict[str, list[int]]] = {}
    FRAMEWORK: ClassVar[type[ComputeFramework]] = PyArrowTable

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(cls.DATA)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        if cls.FRAMEWORK is PandasDataFrame:
            import pandas as pd

            return pd.DataFrame(cls.DATA)
        import pyarrow as pa

        return pa.table(cls.DATA)

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {cls.FRAMEWORK}


class _Consumer(FeatureGroup):
    """Consumer: OUTPUT is the sum of the INPUTS columns plus ADD, computed in FRAMEWORK's native type."""

    INPUTS: ClassVar[tuple[str, ...]] = ()
    OUTPUT: ClassVar[str] = ""
    ADD: ClassVar[int] = 0
    FRAMEWORK: ClassVar[type[ComputeFramework]] = PyArrowTable
    PINNED: ClassVar[dict[str, type[FeatureGroup]]] = {}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name, feature_group=self.PINNED.get(name)) for name in self.INPUTS}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        if cls.FRAMEWORK is PandasDataFrame:
            total = sum(data[name] for name in cls.INPUTS) + cls.ADD
            data[cls.OUTPUT] = total
            return data
        import pyarrow.compute as pc

        total = data[cls.INPUTS[0]]
        for name in cls.INPUTS[1:]:
            total = pc.add(total, data[name])
        return data.append_column(cls.OUTPUT, pc.add(total, cls.ADD))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {cls.FRAMEWORK}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.OUTPUT} if cls.OUTPUT else set()


class UnlinkedPaRootA(_Root):
    DATA = {"unlinked_pa_root_a": [1, 2, 3]}


class UnlinkedPaRootB(_Root):
    DATA = {"unlinked_pa_root_b": [10, 20, 30]}


class UnlinkedPaRootC(_Root):
    DATA = {"unlinked_pa_root_c": [100, 200, 300]}


class UnlinkedPaConsumer(_Consumer):
    INPUTS = ("unlinked_pa_root_a", "unlinked_pa_root_b")
    OUTPUT = "unlinked_pa_consumer_result"


class UnlinkedPaTripleConsumer(_Consumer):
    INPUTS = ("unlinked_pa_root_a", "unlinked_pa_root_b", "unlinked_pa_root_c")
    OUTPUT = "unlinked_pa_triple_result"


class UnlinkedMixPandasRoot(_Root):
    DATA = {"unlinked_mix_pd_root": [10, 20, 30]}
    FRAMEWORK = PandasDataFrame


class UnlinkedMixConsumer(_Consumer):
    INPUTS = ("unlinked_pa_root_a", "unlinked_mix_pd_root")
    OUTPUT = "unlinked_mix_result"


class SubPaRootA(_Root):
    DATA = {"sub_pa_root_a": [1, 2, 3]}


class SubPaRootB(SubPaRootA):
    DATA = {"sub_pa_root_b": [10, 20, 30]}


class SubMixPdRootB(SubPaRootA):
    DATA = {"sub_mix_pd_root_b": [10, 20, 30]}
    FRAMEWORK = PandasDataFrame


class SubPaConsumer(_Consumer):
    INPUTS = ("sub_pa_root_a", "sub_pa_root_b")
    OUTPUT = "sub_pa_result"


class SubMixConsumer(_Consumer):
    INPUTS = ("sub_pa_root_a", "sub_mix_pd_root_b")
    OUTPUT = "sub_mix_result"


_UNLINKED_CASES: list[tuple[str, set[type[FeatureGroup]], list[type[ComputeFramework]], list[str]]] = [
    (
        "unlinked_pa_consumer_result",
        {UnlinkedPaRootA, UnlinkedPaRootB, UnlinkedPaConsumer},
        [PyArrowTable],
        ["UnlinkedPaRootA", "UnlinkedPaRootB"],
    ),
    (
        "unlinked_pa_triple_result",
        {UnlinkedPaRootA, UnlinkedPaRootB, UnlinkedPaRootC, UnlinkedPaTripleConsumer},
        [PyArrowTable],
        ["UnlinkedPaRootA", "UnlinkedPaRootB", "UnlinkedPaRootC"],
    ),
    (
        "unlinked_mix_result",
        {UnlinkedPaRootA, UnlinkedMixPandasRoot, UnlinkedMixConsumer},
        [PandasDataFrame, PyArrowTable],
        ["UnlinkedPaRootA", "UnlinkedMixPandasRoot"],
    ),
    (
        "sub_pa_result",
        {SubPaRootA, SubPaRootB, SubPaConsumer},
        [PyArrowTable],
        ["SubPaRootA", "SubPaRootB"],
    ),
    (
        "sub_mix_result",
        {SubPaRootA, SubMixPdRootB, SubMixConsumer},
        [PandasDataFrame, PyArrowTable],
        ["SubPaRootA", "SubMixPdRootB"],
    ),
]


@pytest.mark.parametrize(
    "feature_name,groups,frameworks,named",
    _UNLINKED_CASES,
    ids=[
        "one_framework_two_roots",
        "one_framework_three_roots",
        "mixed_hop_and_no_hop",
        "subclass_roots_one_framework",
        "subclass_roots_mixed",
    ],
)
def test_unlinked_parents_raise_missing_links_error_regardless_of_framework(
    feature_name: str,
    groups: set[type[FeatureGroup]],
    frameworks: list[type[ComputeFramework]],
    named: list[str],
) -> None:
    with pytest.raises(ValueError) as exc_info:
        mloda.prepare(
            features=[Feature(feature_name)],
            links=set(),
            compute_frameworks=frameworks,
            plugin_collector=PluginCollector.enabled_feature_groups(groups),
        )

    error_message = str(exc_info.value)
    assert "depends on parents from" in error_message
    assert "unlinked sources (missing Links)" in error_message
    assert f"{len(named)} unlinked sources" in error_message
    assert "two different" not in error_message
    assert "Link" in error_message
    for name in named:
        assert name in error_message


# A join that only another requested reader needs must not link this reader's parents.


class BridgeRootA(_Root):
    DATA = {"br_ka": [1, 2, 3], "br_a": [1, 2, 3], "br_x": [7, 8, 9]}


class BridgeRootD(_Root):
    DATA = {"br_kd": [1, 2, 3], "br_d": [1, 2, 3], "br_x": [7, 8, 9]}


class BridgeRootB(_Root):
    DATA = {"br_kb": [1, 2, 3], "br_b": [1, 2, 3], "br_x": [7, 8, 9]}


class BridgeReadsAB(_Consumer):
    INPUTS = ("br_a", "br_b")
    OUTPUT = "br_reads_ab"


class BridgeReadsAll(_Consumer):
    INPUTS = ("br_a", "br_d", "br_b")
    OUTPUT = "br_reads_all"


class SharedReadsAB(_Consumer):
    INPUTS = ("br_x", "br_a", "br_b")
    OUTPUT = "br_shared_reads_ab"
    PINNED = {"br_x": BridgeRootA}


class SharedReadsAll(_Consumer):
    INPUTS = ("br_x", "br_a", "br_d", "br_b")
    OUTPUT = "br_shared_reads_all"
    PINNED = {"br_x": BridgeRootA}


class OtherFwReadsAB(BridgeReadsAB):
    FRAMEWORK = PandasDataFrame


def _bridge_links(
    root_a: type[FeatureGroup], root_d: type[FeatureGroup], root_b: type[FeatureGroup], tag: str
) -> set[Link]:
    return {
        Link.inner(JoinSpec(root_a, f"{tag}_ka"), JoinSpec(root_d, f"{tag}_kd")),
        Link.left(JoinSpec(root_d, f"{tag}_kd"), JoinSpec(root_b, f"{tag}_kb")),
    }


def _planning_error(
    feature_names: list[str],
    groups: set[type[FeatureGroup]],
    links: set[Link],
    frameworks: list[type[ComputeFramework]],
) -> str:
    with pytest.raises(ValueError) as exc_info:
        mloda.prepare(
            features=[Feature(name) for name in feature_names],
            links=links,
            compute_frameworks=frameworks,
            plugin_collector=PluginCollector.enabled_feature_groups(groups),
        )
    return str(exc_info.value)


@pytest.mark.parametrize(
    "reads_ab,reads_all,frameworks",
    [
        (BridgeReadsAB, BridgeReadsAll, [PyArrowTable]),
        (SharedReadsAB, SharedReadsAll, [PyArrowTable]),
        (OtherFwReadsAB, BridgeReadsAll, [PandasDataFrame, PyArrowTable]),
    ],
    ids=["one_framework", "shared_column_name", "reader_on_another_framework"],
)
def test_a_join_only_another_reader_needs_does_not_link_this_readers_parents(
    reads_ab: type[_Consumer],
    reads_all: type[_Consumer],
    frameworks: list[type[ComputeFramework]],
) -> None:
    groups: set[type[FeatureGroup]] = {BridgeRootA, BridgeRootD, BridgeRootB, reads_ab, reads_all}
    links = _bridge_links(BridgeRootA, BridgeRootD, BridgeRootB, "br")

    alone = _planning_error([reads_ab.OUTPUT], groups, links, frameworks)
    together = _planning_error([reads_ab.OUTPUT, reads_all.OUTPUT], groups, links, frameworks)

    assert together == alone
    assert "2 unlinked sources (missing Links)" in alone
    assert "BridgeRootA" in alone
    assert "BridgeRootB" in alone


class PandasRootA(BridgeRootA):
    FRAMEWORK = PandasDataFrame


class PandasRootD(BridgeRootD):
    FRAMEWORK = PandasDataFrame


class DerivedFromA(_Consumer):
    INPUTS = ("br_a",)
    OUTPUT = "br_derived"
    FRAMEWORK = PandasDataFrame


class ReadsDerivedAndB(_Consumer):
    INPUTS = ("br_derived", "br_b")
    OUTPUT = "br_reads_derived"
    FRAMEWORK = PandasDataFrame


class PandasReadsAll(BridgeReadsAll):
    FRAMEWORK = PandasDataFrame


def test_a_join_only_another_reader_needs_does_not_link_a_derived_parent_to_a_hop() -> None:
    groups: set[type[FeatureGroup]] = {
        PandasRootA,
        PandasRootD,
        BridgeRootB,
        DerivedFromA,
        ReadsDerivedAndB,
        PandasReadsAll,
    }
    links = _bridge_links(PandasRootA, PandasRootD, BridgeRootB, "br")
    frameworks: list[type[ComputeFramework]] = [PandasDataFrame, PyArrowTable]

    alone = _planning_error([ReadsDerivedAndB.OUTPUT], groups, links, frameworks)
    together = _planning_error([ReadsDerivedAndB.OUTPUT, PandasReadsAll.OUTPUT], groups, links, frameworks)

    assert together == alone
    assert "2 unlinked sources (missing Links)" in alone
    assert "DerivedFromA" in alone
    assert "BridgeRootB" in alone


class TransitiveRootA(_Root):
    DATA = {"tr_ka": [1, 2, 3], "tr_a": [1, 2, 3]}


class TransitiveRootD(_Root):
    DATA = {"tr_kd": [3, 1, 2], "tr_d": [300, 100, 200]}


class TransitiveRootB(_Root):
    DATA = {"tr_kb": [2, 3, 1], "tr_b": [20, 30, 10]}


class TransitiveK(_Consumer):
    INPUTS = ("tr_d",)
    OUTPUT = "tr_k"
    ADD = 1000


class TransitiveReader(_Consumer):
    INPUTS = ("tr_a", "tr_b", "tr_k")
    OUTPUT = "tr_result"


def test_a_reader_reaching_the_middle_source_only_through_a_consumer_of_it_is_joined() -> None:
    results = mloda.run_all(
        [Feature("tr_result")],
        links=_bridge_links(TransitiveRootA, TransitiveRootD, TransitiveRootB, "tr"),
        compute_frameworks=[PyArrowTable],
        plugin_collector=PluginCollector.enabled_feature_groups(
            {TransitiveRootA, TransitiveRootD, TransitiveRootB, TransitiveK, TransitiveReader}
        ),
    )

    assert sorted(_column_values(results, "tr_result")) == [1111, 1222, 1333]


class OwnFrameKo(_Consumer):
    """replaces_rows() consumer of d, returning its own column only."""

    INPUTS = ("br_d",)
    OUTPUT = "of_ko"

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        import pyarrow as pa

        return pa.table({cls.OUTPUT: data["br_d"]})


class OwnFrameReader(_Consumer):
    INPUTS = ("br_a", "br_b", "of_ko")
    OUTPUT = "of_result"


def test_a_reader_of_an_own_frame_output_is_refused_for_the_frames_not_for_missing_links() -> None:
    error_message = _planning_error(
        ["of_result"],
        {BridgeRootA, BridgeRootD, BridgeRootB, OwnFrameKo, OwnFrameReader},
        _bridge_links(BridgeRootA, BridgeRootD, BridgeRootB, "br"),
        [PyArrowTable],
    )

    assert "on different frames" in error_message
    assert "missing Links" not in error_message


# Regression guards: shapes that share one root or one class must keep planning and running.
def _column_values(results: list[Any], column: str) -> list[int]:
    for res in results:
        names = list(res.column_names) if hasattr(res, "column_names") else list(res.columns)
        if column in names:
            col = res[column]
            return [int(v) for v in (col.to_pylist() if hasattr(col, "to_pylist") else col.tolist())]
    raise AssertionError(f"column {column} not found in results")


def _run(feature_name: str, groups: set[type[FeatureGroup]], frameworks: list[type[ComputeFramework]]) -> list[Any]:
    return mloda.run_all(
        [Feature(feature_name)],
        compute_frameworks=frameworks,
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
    )


class DiamondRoot(_Root):
    DATA = {"diamond_a": [1, 2, 3]}


class DiamondD1(_Consumer):
    INPUTS = ("diamond_a",)
    OUTPUT = "diamond_d1"
    ADD = 100


class DiamondD2(_Consumer):
    INPUTS = ("diamond_a",)
    OUTPUT = "diamond_d2"
    ADD = 200


class DiamondConsumer(_Consumer):
    INPUTS = ("diamond_d1", "diamond_d2")
    OUTPUT = "diamond_result"


def test_same_root_diamond_in_one_framework_plans_and_runs() -> None:
    results = _run("diamond_result", {DiamondRoot, DiamondD1, DiamondD2, DiamondConsumer}, [PyArrowTable])
    assert _column_values(results, "diamond_result") == [302, 304, 306]


class RootDerivedRoot(_Root):
    DATA = {"rd_x": [1, 2, 3], "rd_y": [10, 20, 30]}


class RootDerivedDX(_Consumer):
    INPUTS = ("rd_x",)
    OUTPUT = "rd_dx"
    ADD = 1000


class RootDerivedConsumer(_Consumer):
    INPUTS = ("rd_dx", "rd_y")
    OUTPUT = "rd_result"


def test_root_plus_derived_in_one_framework_plans_and_runs() -> None:
    results = _run("rd_result", {RootDerivedRoot, RootDerivedDX, RootDerivedConsumer}, [PyArrowTable])
    assert _column_values(results, "rd_result") == [1011, 1022, 1033]


class HopRoot(_Root):
    DATA = {"hop_x": [1, 2, 3], "hop_y": [10, 20, 30]}
    FRAMEWORK = PandasDataFrame


class HopDX(_Consumer):
    INPUTS = ("hop_x",)
    OUTPUT = "hop_dx"
    ADD = 1000


class HopConsumer(_Consumer):
    INPUTS = ("hop_dx", "hop_y")
    OUTPUT = "hop_result"
    FRAMEWORK = PandasDataFrame


def test_same_root_with_one_hop_plans_and_runs() -> None:
    results = _run("hop_result", {HopRoot, HopDX, HopConsumer}, [PandasDataFrame, PyArrowTable])
    assert _column_values(results, "hop_result") == [1011, 1022, 1033]


class FanInRoot(_Root):
    DATA = {"fan_p": [1, 2, 3], "fan_q": [10, 20, 30]}


class FanInConsumer(_Consumer):
    INPUTS = ("fan_p", "fan_q")
    OUTPUT = "fan_result"


def test_same_class_fan_in_in_one_framework_plans_and_runs() -> None:
    results = _run("fan_result", {FanInRoot, FanInConsumer}, [PyArrowTable])
    assert _column_values(results, "fan_result") == [11, 22, 33]


# A parent that reaches a join side only through a compute-framework hop is not join-bridged, so the
# consumer must hit the plan-time missing-Links error under every hash seed, never a runtime crash.
_LINK_SIDE_PATHS_PROBE = Path(__file__).with_name("link_side_paths_probe.py")
_LINK_SIDE_PATHS_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


@pytest.fixture(scope="module")
def link_side_paths_outputs() -> list[dict[str, str]]:
    return run_probes(_LINK_SIDE_PATHS_PROBE, len(_LINK_SIDE_PATHS_SEEDS), seeds=_LINK_SIDE_PATHS_SEEDS)


@pytest.mark.timeout(60)
def test_hop_parent_of_a_join_side_rejects_missing_links_under_every_hash_seed(
    link_side_paths_outputs: list[dict[str, str]],
) -> None:
    outputs = link_side_paths_outputs

    assert len(outputs) == len(_LINK_SIDE_PATHS_SEEDS)
    for seed, output in zip(_LINK_SIDE_PATHS_SEEDS, outputs):
        assert output["hop_parent_outcome"] == "rejected", f"PYTHONHASHSEED={seed}: {output}"
        assert "depends on parents from 2 unlinked sources" in output["hop_parent_error"], (
            f"PYTHONHASHSEED={seed} should hit the plan-time rejection: {output}"
        )


@pytest.mark.timeout(60)
@pytest.mark.parametrize("shape", ["twin_sibling", "twin_chain"])
def test_consumers_of_a_join_side_plan_and_run_correctly_under_every_hash_seed(
    shape: str, link_side_paths_outputs: list[dict[str, str]]
) -> None:
    outputs = link_side_paths_outputs

    assert len(outputs) == len(_LINK_SIDE_PATHS_SEEDS)
    for seed, output in zip(_LINK_SIDE_PATHS_SEEDS, outputs):
        assert output[f"{shape}_outcome"] == "accepted", f"PYTHONHASHSEED={seed}: {output}"
        assert output.get(f"{shape}_values") == "[[21, 42, 63]]", f"PYTHONHASHSEED={seed}: {output}"


_HOP_DIAMOND_EXPECTED_VALUES = {
    "hop_diamond": "[[20, 40, 60]]",
    "hop_diamond_threading": "[[20, 40, 60]]",
    "hop_diamond_mirror": "[[20, 40, 60]]",
    "hop_diamond_mirror_threading": "[[20, 40, 60]]",
    "hop_diamond_mirror_unrelated_link": "[[20, 40, 60]]",
    "hop_diamond_link": "[[21, 42, 63]]",
    "hop_diamond_link_threading": "[[21, 42, 63]]",
    "hop_diamond_consumer": "[[20, 40, 60]]",
    "hop_diamond_consumer_threading": "[[20, 40, 60]]",
    "hop_diamond_consumer_link": "[[21, 42, 63]]",
    "hop_diamond_consumer_link_threading": "[[21, 42, 63]]",
    "hop_diamond_pq2": "[[21, 42, 63]]",
    "hop_diamond_pq2_threading": "[[21, 42, 63]]",
    "hop_diamond_pq2_no_link": "[[20, 40, 60]]",
    "hop_diamond_pq2_no_link_threading": "[[20, 40, 60]]",
    "hop_diamond_link_mirror": "[[21, 42, 63]]",
    "hop_diamond_link_mirror_threading": "[[21, 42, 63]]",
    "hop_diamond_link_cycle": "[[31, 62, 93]]",
    "hop_diamond_link_cycle_threading": "[[31, 62, 93]]",
    "read_through_hop": "[[2, 4, 6]]",
    "read_through_root": "[[2, 4, 6]]",
}


@pytest.mark.timeout(60)
@pytest.mark.parametrize("shape", list(_HOP_DIAMOND_EXPECTED_VALUES))
def test_same_root_diamond_with_a_hop_runs_correctly_under_every_hash_seed(
    shape: str, link_side_paths_outputs: list[dict[str, str]]
) -> None:
    assert len(link_side_paths_outputs) == len(_LINK_SIDE_PATHS_SEEDS)
    for seed, output in zip(_LINK_SIDE_PATHS_SEEDS, link_side_paths_outputs):
        assert output[f"{shape}_outcome"] == "accepted", f"PYTHONHASHSEED={seed}: {output}"
        assert output.get(f"{shape}_values") == _HOP_DIAMOND_EXPECTED_VALUES[shape], f"PYTHONHASHSEED={seed}: {output}"


@pytest.mark.timeout(60)
@pytest.mark.parametrize("shape", ["hop_diamond_two_pandas", "hop_diamond_link_two_pandas"])
def test_same_root_diamond_with_an_ambiguous_redirect_is_rejected_with_its_real_cause_under_every_hash_seed(
    shape: str, link_side_paths_outputs: list[dict[str, str]]
) -> None:
    first = link_side_paths_outputs[0].get(f"{shape}_error")
    for seed, output in zip(_LINK_SIDE_PATHS_SEEDS, link_side_paths_outputs):
        assert output[f"{shape}_outcome"] == "rejected", f"PYTHONHASHSEED={seed}: {output}"
        assert output[f"{shape}_error"] == first, f"PYTHONHASHSEED={seed}"
    assert "nothing merges" in str(first)
    assert "missing Links" not in str(first)
    assert "cannot compute feature" not in str(first)


@pytest.mark.timeout(60)
def test_same_root_diamond_with_a_cycle_has_one_outcome_under_every_hash_seed(
    link_side_paths_outputs: list[dict[str, str]],
) -> None:
    keys = ("outcome", "error", "values")
    first = {key: link_side_paths_outputs[0].get(f"hop_diamond_cycle_{key}") for key in keys}
    for seed, output in zip(_LINK_SIDE_PATHS_SEEDS, link_side_paths_outputs):
        found = {key: output.get(f"hop_diamond_cycle_{key}") for key in keys}
        assert found == first, f"PYTHONHASHSEED={seed}: {found} differs from {first}"
    assert first["outcome"] == "rejected", first
    assert "which already consumed it through a compute-framework hop" in str(first["error"])
    assert "missing Links" not in str(first["error"])
    assert "unlinked sources" not in str(first["error"])


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "groups, links, feature, expected",
    [
        (hd_probe.HD_DIAMOND_GROUPS, set(), "hd_c", [20, 40, 60]),
        (hd_probe.HD_MIRROR_GROUPS, set(), "hd_c", [20, 40, 60]),
        (hd_probe.HD_DIAMOND_LINK_GROUPS | {hd_probe.HdD}, {hd_probe.HD_LINK}, "hd_d", [21, 42, 63]),
        (hd_probe.HD_DIAMOND_GROUPS | {hd_probe.HdD}, set(), "hd_d", [20, 40, 60]),
        (hd_probe.HD_PQ2_GROUPS, {hd_probe.HD_LINK}, "hd_qp2", [21, 42, 63]),
        (hd_probe.HD_LINK_MIRROR_GROUPS, {hd_probe.HD_LINK}, "hd_c", [21, 42, 63]),
        (hd_probe.HD_PQ2_NO_LINK_GROUPS, set(), "hd_qp2", [20, 40, 60]),
        (hd_probe.HD_LINK_CYCLE_GROUPS, {hd_probe.HD_LINK}, "hd_c", [31, 62, 93]),
        (hd_probe.HD_DIAMOND_LINK_GROUPS, {hd_probe.HD_LINK}, "hd_c", [21, 42, 63]),
    ],
    ids=[
        "plain",
        "mirror",
        "consumer_link",
        "consumer",
        "pq2_link",
        "link_mirror",
        "pq2_no_link",
        "link_cycle",
        "link",
    ],
)
def test_same_root_diamond_with_a_hop_runs_with_multiprocessing(
    groups: set[type[FeatureGroup]], links: set[Link], feature: str, expected: list[int], flight_server: Any
) -> None:
    results = mloda.run_all(
        [Feature(feature)],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        links=links,
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
        parallelization_modes={ParallelizationMode.MULTIPROCESSING},
        flight_server=flight_server,
    )

    assert [v for v in (hd_probe._column_list(r, feature) for r in results) if v is not None] == [expected]


def _run_hop_diamond_with_join_frame_reader(
    mode: ParallelizationMode, flight_server: Any = None
) -> tuple[list[list[int] | None], list[list[int] | None]]:
    results = mloda.run_all(
        [Feature("hd_c"), Feature("hd_k")],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        links={hd_probe.HD_LINK},
        plugin_collector=PluginCollector.enabled_feature_groups(hd_probe.HD_DIAMOND_LINK_GROUPS | {hd_probe.HdK}),
        parallelization_modes={mode},
        flight_server=flight_server,
    )
    return (
        [v for v in (hd_probe._column_list(r, "hd_c") for r in results) if v is not None],
        [v for v in (hd_probe._column_list(r, "hd_k") for r in results) if v is not None],
    )


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "mode",
    [ParallelizationMode.SYNC, ParallelizationMode.THREADING, ParallelizationMode.MULTIPROCESSING],
    ids=lambda m: m.name,
)
def test_a_join_frame_reader_held_back_until_the_hop_reader_reports_still_gets_its_join_frame(
    mode: ParallelizationMode, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    flight_server = request.getfixturevalue("flight_server") if mode is ParallelizationMode.MULTIPROCESSING else None
    with force_step_order(monkeypatch, by_feature_name("hd_k"), by_feature_name("hd_c"), until_stuck=True) as state:
        hd_c, hd_k = _run_hop_diamond_with_join_frame_reader(mode, flight_server)

    assert state.y_dispatched
    assert not state.released_without_y
    assert hd_c == [[21, 42, 63]]
    assert hd_k == [[11, 22, 33]]


@pytest.mark.timeout(60)
@pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING], ids=lambda m: m.name)
def test_a_join_frame_reader_dispatched_after_the_hop_reader_reported_resolves_its_join_frame(
    mode: ParallelizationMode, monkeypatch: pytest.MonkeyPatch
) -> None:
    hop_reader_uuids: list[Any] = []

    def is_hd_c(s: Any) -> bool:
        return isinstance(s, FeatureGroupStep) and "hd_c" in s.features.get_all_names()

    def defer(self: ExecutionOrchestrator, step: Any, made_progress: bool) -> bool:
        if not hop_reader_uuids:
            (hd_c_step,) = [s for s in self.execution_planner if is_hd_c(s)]
            hop_reader_uuids.append(hd_c_step.uuid)
        if isinstance(step, FeatureGroupStep) and "hd_k" in step.features.get_all_names():
            return hop_reader_uuids[0] not in self.worker_manager.result_uuids_collection
        return False

    monkeypatch.setattr(ExecutionOrchestrator, "_defer_ready_step", defer)

    hd_c, hd_k = _run_hop_diamond_with_join_frame_reader(mode)

    assert hd_c == [[21, 42, 63]]
    assert hd_k == [[11, 22, 33]]


@pytest.mark.parametrize(
    "groups, links, sibling_group",
    [
        (hd_probe.HD_MIRROR_GROUPS, set(), hd_probe.HdQ),
        (hd_probe.HD_LINK_MIRROR_GROUPS, {hd_probe.HD_LINK}, hd_probe.HdQJoin),
    ],
    ids=["no_link", "link"],
)
def test_mirror_diamond_consumer_reads_the_hop_that_waits_for_the_pyarrow_sibling(
    groups: set[type[FeatureGroup]], links: set[Link], sibling_group: type[FeatureGroup]
) -> None:
    session = mloda.prepare(
        [Feature("hd_c")],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        links=links,
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
        parallelization_modes={ParallelizationMode.SYNC},
    )

    assert session.engine is not None
    steps = list(session.engine.execution_planner)
    hops = [s for s in steps if isinstance(s, TransformFrameworkStep)]
    assert len(hops) == 1
    consumer = next(s for s in steps if isinstance(s, FeatureGroupStep) and s.feature_group is hd_probe.HdCPandas)
    sibling = next(s for s in steps if isinstance(s, FeatureGroupStep) and s.feature_group is sibling_group)
    assert consumer.tfs_ids == {hops[0].uuid}
    assert hops[0].order_after_uuids >= sibling.get_uuids()


def test_pyarrow_join_reader_fed_by_a_pandas_group_waits_for_the_join_on_its_hop() -> None:
    session = mloda.prepare(
        [Feature("hd_qp2")],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        links={hd_probe.HD_LINK},
        plugin_collector=PluginCollector.enabled_feature_groups(hd_probe.HD_PQ2_GROUPS),
        parallelization_modes={ParallelizationMode.SYNC},
    )

    assert session.engine is not None
    steps = list(session.engine.execution_planner)
    pandas_reader = next(s for s in steps if isinstance(s, FeatureGroupStep) and s.feature_group is hd_probe.HdP)
    join_reader = next(s for s in steps if isinstance(s, FeatureGroupStep) and s.feature_group is hd_probe.HdQJoin)
    hops = [s for s in steps if isinstance(s, TransformFrameworkStep) and s.uuid in pandas_reader.tfs_ids]
    assert len(hops) == 1
    assert hops[0].order_after_uuids >= join_reader.get_uuids()


_TWO_JOINS_PROBE = Path(__file__).with_name("two_joins_one_consumer_probe.py")
_TWO_JOINS_SEEDS = list(range(8))


@pytest.fixture(scope="module")
def two_joins_plans() -> list[dict[str, str]]:
    # The join order comes from uuid4 iteration, so it varies per process whatever the hash seed.
    return run_probes(_TWO_JOINS_PROBE, len(_TWO_JOINS_SEEDS), seeds=_TWO_JOINS_SEEDS) + run_probes(
        _TWO_JOINS_PROBE, len(_TWO_JOINS_SEEDS), seeds=[seed + 100 for seed in _TWO_JOINS_SEEDS]
    )


@pytest.mark.timeout(60)
def test_two_joins_feeding_one_consumer_are_planned_in_the_same_order_in_every_process(
    two_joins_plans: list[dict[str, str]],
) -> None:
    outputs = two_joins_plans

    orders = {output["order"] for output in outputs}
    assert len(orders) == 1, f"join order differs across processes: {orders}"


@pytest.mark.timeout(60)
def test_two_joins_feeding_one_consumer_have_the_same_ordering_edge_in_every_process(
    two_joins_plans: list[dict[str, str]],
) -> None:
    outputs = two_joins_plans

    edges = {output["edges"] for output in outputs}
    assert len(edges) == 1, f"join ordering edges differ across processes: {edges}"
    assert len(json.loads(edges.pop())) == 1, "one join must require the other"
