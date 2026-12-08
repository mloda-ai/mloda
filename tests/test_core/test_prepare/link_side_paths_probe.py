"""Prints one json line: per planner shape, the outcome a fresh interpreter plans and runs.
No test_ prefix, so pytest never collects it; add a shape by extending SHAPES.
"""

import json
from collections.abc import Callable
from typing import Any, ClassVar

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from mloda.provider import ComputeFramework, FeatureGroup, FeatureSet, DataCreatorFeatureGroup
from mloda.user import Feature, FeatureName, Index, JoinSpec, Link, Options, ParallelizationMode, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_pyarrow_transformer import *  # noqa: F403
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable


def _sum_columns(data: Any, name: str, columns: list[str]) -> Any:
    if hasattr(data, "iloc"):
        data[name] = sum(data[column] for column in columns)
        return data
    total = data[columns[0]]
    for column in columns[1:]:
        total = pc.add(total, data[column])
    return data.append_column(name, total)


class LsRootX(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ls_x"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"ls_xid": [1, 2, 3], "ls_x": [10, 20, 30]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("ls_xid",))]


class LsRootW(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ls_w"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"ls_xid": [1, 2, 3], "ls_w": [1, 2, 3]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("ls_xid",))]


class _SumGroup(FeatureGroup):
    """Reads INPUTS and sums them into OUTPUT; FRAMEWORK None keeps the default framework rule."""

    INPUTS: ClassVar[tuple[str, ...]] = ()
    OUTPUT: ClassVar[str] = ""
    FRAMEWORK: ClassVar[type[ComputeFramework] | None] = None

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name) for name in self.INPUTS}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _sum_columns(data, cls.OUTPUT, list(cls.INPUTS))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {cls.FRAMEWORK} if cls.FRAMEWORK else None

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.OUTPUT} if cls.OUTPUT else set()


def _sum_group(
    name: str, inputs: tuple[str, ...], output: str, framework: type[ComputeFramework] | None
) -> type[_SumGroup]:
    return type(
        name, (_SumGroup,), {"INPUTS": inputs, "OUTPUT": output, "FRAMEWORK": framework, "__module__": __name__}
    )


LsD = _sum_group("LsD", ("ls_x",), "ls_d", PyArrowTable)
LsE = _sum_group("LsE", ("ls_x", "ls_w"), "ls_e", None)
LsYf = _sum_group("LsYf", ("ls_c1",), "ls_yf", PyArrowTable)


class LsC(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "ls_c1":
            return {Feature("ls_d")}
        return {Feature("ls_d"), Feature("ls_e"), Feature("ls_yf")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        if "ls_c1" in features.get_all_names():
            data = _sum_columns(data, "ls_c1", ["ls_d"])
        if "ls_c2" in features.get_all_names():
            data = _sum_columns(data, "ls_c2", ["ls_d", "ls_e", "ls_yf"])
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ls_c1", "ls_c2"}


LsY = _sum_group("LsY", ("ls_x",), "ls_y", PyArrowTable)
LsZ = _sum_group("LsZ", ("ls_x", "ls_w"), "ls_z", PyArrowTable)
LsYzC = _sum_group("LsYzC", ("ls_y", "ls_z"), "ls_yzc", PandasDataFrame)
LsP = _sum_group("LsP", ("ls_x",), "ls_p", PyArrowTable)
LsQ = _sum_group("LsQ", ("ls_p", "ls_w"), "ls_q", PyArrowTable)
LsPqC = _sum_group("LsPqC", ("ls_p", "ls_q"), "ls_pqc", PandasDataFrame)


class HdRootA(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"hd_a"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"hd_rid": [1, 2, 3], "hd_a": [10, 20, 30]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class HdRootB(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"hd_b"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"hd_rid": [1, 2, 3], "hd_b": [1, 2, 3]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


HdP = _sum_group("HdP", ("hd_a",), "hd_p", PandasDataFrame)
HdQ = _sum_group("HdQ", ("hd_a",), "hd_q", PyArrowTable)
HdQJoin = _sum_group("HdQJoin", ("hd_a", "hd_b"), "hd_q", PyArrowTable)
HdQCycle = _sum_group("HdQCycle", ("hd_a", "hd_p"), "hd_q", PyArrowTable)
HdQCycleJoin = _sum_group("HdQCycleJoin", ("hd_a", "hd_b", "hd_p"), "hd_q", PyArrowTable)
HdP2 = _sum_group("HdP2", ("hd_a",), "hd_p2", PandasDataFrame)
HdC = _sum_group("HdC", ("hd_q", "hd_p"), "hd_c", PyArrowTable)
HdCTwoPandas = _sum_group("HdCTwoPandas", ("hd_q", "hd_p", "hd_p2"), "hd_c", PandasDataFrame)
HdCPandas = _sum_group("HdCPandas", ("hd_q", "hd_p"), "hd_c", PandasDataFrame)
HdK = _sum_group("HdK", ("hd_a", "hd_b"), "hd_k", PyArrowTable)
HdD = _sum_group("HdD", ("hd_c",), "hd_d", PyArrowTable)
HdPq2 = _sum_group("HdPq2", ("hd_p",), "hd_pq2", PandasDataFrame)
HdQP2 = _sum_group("HdQP2", ("hd_q", "hd_pq2"), "hd_qp2", PyArrowTable)


class XpRootA(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"xp_a"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"xp_rid": [1, 2, 3], "xp_a": [10, 20, 30]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class XpRootB(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"xp_b"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"xp_rid": [1, 2, 3], "xp_b": [1, 2, 3]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


XpP = _sum_group("XpP", ("xp_a",), "xp_p", PandasDataFrame)
XpX = _sum_group("XpX", ("xp_a", "xp_b", "xp_p"), "xp_x", PyArrowTable)
XP_LINK: Link = Link.inner(JoinSpec(XpRootA, "xp_rid"), JoinSpec(XpRootB, "xp_rid"))


class RtRoot(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"rt_a"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"rt_a": [1, 2, 3]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


RtP = _sum_group("RtP", ("rt_a",), "rt_p", PandasDataFrame)
RtQ = _sum_group("RtQ", ("rt_p",), "rt_q", PyArrowTable)
RtC = _sum_group("RtC", ("rt_p", "rt_q"), "rt_c", PyArrowTable)
RtQa = _sum_group("RtQa", ("rt_a",), "rt_qa", PyArrowTable)
RtCa = _sum_group("RtCa", ("rt_a", "rt_qa"), "rt_ca", PyArrowTable)
UNRELATED_LINK: Link = Link.inner(JoinSpec(LsRootX, Index(("ls_xid",))), JoinSpec(LsRootW, Index(("ls_xid",))))

HD_DIAMOND_GROUPS: set[type[FeatureGroup]] = {HdRootA, HdP, HdQ, HdC}
HD_DIAMOND_LINK_GROUPS: set[type[FeatureGroup]] = {HdRootA, HdRootB, HdP, HdQJoin, HdC}
HD_MIRROR_GROUPS: set[type[FeatureGroup]] = {HdRootA, HdP, HdQ, HdCPandas}
HD_CYCLE_GROUPS: set[type[FeatureGroup]] = {HdRootA, HdP, HdQCycle, HdC}
HD_LINK_CYCLE_GROUPS: set[type[FeatureGroup]] = {HdRootA, HdRootB, HdP, HdQCycleJoin, HdC}
HD_TWO_PANDAS_GROUPS: set[type[FeatureGroup]] = {HdRootA, HdP, HdP2, HdQ, HdCTwoPandas}
HD_LINK: Link = Link.inner(JoinSpec(HdRootA, "hd_rid"), JoinSpec(HdRootB, "hd_rid"))
HD_PQ2_GROUPS: set[type[FeatureGroup]] = {HdRootA, HdRootB, HdP, HdQJoin, HdPq2, HdQP2}
HD_PQ2_NO_LINK_GROUPS: set[type[FeatureGroup]] = {HdRootA, HdP, HdQ, HdPq2, HdQP2}
HD_LINK_MIRROR_GROUPS: set[type[FeatureGroup]] = (HD_DIAMOND_LINK_GROUPS - {HdC}) | {HdCPandas}
HD_LINK_TWO_PANDAS_GROUPS: set[type[FeatureGroup]] = {HdRootA, HdRootB, HdP, HdP2, HdQJoin, HdCTwoPandas}


def _column_list(result: Any, column: str) -> list[int] | None:
    names = list(result.column_names) if hasattr(result, "column_names") else list(result.columns)
    if column not in names:
        return None
    values = result[column]
    return sorted(int(v) for v in (values.to_pylist() if hasattr(values, "to_pylist") else values.tolist()))


def _run(
    requested: list[str],
    groups: set[type[FeatureGroup]],
    links: set[Link],
    column: str | None = None,
    mode: ParallelizationMode = ParallelizationMode.SYNC,
) -> dict[str, str]:
    """A plan-time reject shows up as the caught exception's message; column adds its sorted values."""
    try:
        results = mloda.run_all(
            [Feature(name) for name in requested],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            links=links,
            plugin_collector=PluginCollector.enabled_feature_groups(groups),
            parallelization_modes={mode},
        )
    except ValueError as error:
        return {"outcome": "rejected", "error": str(error)}
    except Exception as error:
        return {"outcome": "crashed", "error": f"{type(error).__name__}: {error}"}
    found = {"outcome": "accepted", "error": ""}
    if column is not None:
        found["values"] = json.dumps(
            [values for values in (_column_list(result, column) for result in results) if values is not None]
        )
    return found


def hop_parent_shape() -> dict[str, str]:
    """A hop parent reaches a join side only through a framework change, so its join is missing."""
    link = Link.inner(JoinSpec(LsRootX, "ls_xid"), JoinSpec(LsRootW, "ls_xid"))
    return _run(["ls_c2"], {LsRootX, LsRootW, LsD, LsE, LsYf, LsC}, {link})


def twin_sibling_shape() -> dict[str, str]:
    """Y and Z both read join side X, Z also reads W, and a pandas-only C reads Y and Z."""
    link = Link.inner(JoinSpec(LsRootX, "ls_xid"), JoinSpec(LsRootW, "ls_xid"))
    return _run(["ls_yzc"], {LsRootX, LsRootW, LsY, LsZ, LsYzC}, {link}, "ls_yzc")


def twin_chain_shape() -> dict[str, str]:
    """P reads join side X, Q reads P and W, and a pandas-only C reads P and Q."""
    link = Link.inner(JoinSpec(LsRootX, "ls_xid"), JoinSpec(LsRootW, "ls_xid"))
    return _run(["ls_pqc"], {LsRootX, LsRootW, LsP, LsQ, LsPqC}, {link}, "ls_pqc")


def hop_diamond_shape(mode: ParallelizationMode = ParallelizationMode.SYNC) -> dict[str, str]:
    """P (pandas) and Q (pyarrow) both read root A, a pyarrow C reads Q and P."""
    return _run(["hd_c"], HD_DIAMOND_GROUPS, set(), "hd_c", mode)


def hop_diamond_threading_shape() -> dict[str, str]:
    return hop_diamond_shape(ParallelizationMode.THREADING)


def hop_diamond_link_shape(mode: ParallelizationMode = ParallelizationMode.SYNC) -> dict[str, str]:
    """As hop_diamond, but Q is the join consumer of Link A-B."""
    return _run(["hd_c"], HD_DIAMOND_LINK_GROUPS, {HD_LINK}, "hd_c", mode)


def hop_diamond_link_threading_shape() -> dict[str, str]:
    return hop_diamond_link_shape(ParallelizationMode.THREADING)


def hop_diamond_consumer_link_shape(mode: ParallelizationMode = ParallelizationMode.SYNC) -> dict[str, str]:
    """As hop_diamond_link, with D (pyarrow) reading the hop-fed join reader C."""
    return _run(["hd_d"], HD_DIAMOND_LINK_GROUPS | {HdD}, {HD_LINK}, "hd_d", mode)


def hop_diamond_consumer_link_threading_shape() -> dict[str, str]:
    return hop_diamond_consumer_link_shape(ParallelizationMode.THREADING)


def hop_diamond_consumer_shape(mode: ParallelizationMode = ParallelizationMode.SYNC) -> dict[str, str]:
    """As hop_diamond, with D (pyarrow) reading C."""
    return _run(["hd_d"], HD_DIAMOND_GROUPS | {HdD}, set(), "hd_d", mode)


def hop_diamond_consumer_threading_shape() -> dict[str, str]:
    return hop_diamond_consumer_shape(ParallelizationMode.THREADING)


def hop_diamond_mirror_shape(mode: ParallelizationMode = ParallelizationMode.SYNC) -> dict[str, str]:
    """As hop_diamond, but C is pandas, so P is same-framework and Q arrives through a hop."""
    return _run(["hd_c"], HD_MIRROR_GROUPS, set(), "hd_c", mode)


def hop_diamond_mirror_threading_shape() -> dict[str, str]:
    return hop_diamond_mirror_shape(ParallelizationMode.THREADING)


def hop_diamond_pq2_shape(mode: ParallelizationMode = ParallelizationMode.SYNC) -> dict[str, str]:
    """As hop_diamond_link, with a pyarrow join reader fed by a pandas group that reads P."""
    return _run(["hd_qp2"], HD_PQ2_GROUPS, {HD_LINK}, "hd_qp2", mode)


def hop_diamond_pq2_threading_shape() -> dict[str, str]:
    return hop_diamond_pq2_shape(ParallelizationMode.THREADING)


def hop_diamond_pq2_no_link_shape(mode: ParallelizationMode = ParallelizationMode.SYNC) -> dict[str, str]:
    """As hop_diamond_pq2, without the link."""
    return _run(["hd_qp2"], HD_PQ2_NO_LINK_GROUPS, set(), "hd_qp2", mode)


def hop_diamond_pq2_no_link_threading_shape() -> dict[str, str]:
    return hop_diamond_pq2_no_link_shape(ParallelizationMode.THREADING)


def hop_diamond_link_mirror_shape(mode: ParallelizationMode = ParallelizationMode.SYNC) -> dict[str, str]:
    """As hop_diamond_link, but C is pandas, so P is same-framework and the join reader Q arrives through a hop."""
    return _run(["hd_c"], HD_LINK_MIRROR_GROUPS, {HD_LINK}, "hd_c", mode)


def hop_diamond_link_mirror_threading_shape() -> dict[str, str]:
    return hop_diamond_link_mirror_shape(ParallelizationMode.THREADING)


def hop_diamond_link_two_pandas_shape() -> dict[str, str]:
    """As the link mirror, but C reads two same-framework parents P and P2, so the hop redirect is ambiguous."""
    return _run(["hd_c"], HD_LINK_TWO_PANDAS_GROUPS, {HD_LINK}, "hd_c")


def hop_diamond_two_pandas_shape() -> dict[str, str]:
    """As the mirror, but C reads two same-framework parents P and P2, so the hop redirect is ambiguous."""
    return _run(["hd_c"], HD_TWO_PANDAS_GROUPS, set(), "hd_c")


def hop_diamond_cycle_shape() -> dict[str, str]:
    """Q reads A and P, and C reads Q and P."""
    return _run(["hd_c"], HD_CYCLE_GROUPS, set(), "hd_c")


def hop_diamond_link_cycle_shape(mode: ParallelizationMode = ParallelizationMode.SYNC) -> dict[str, str]:
    """As the cycle, but Q is a join consumer reading A, B and P."""
    return _run(["hd_c"], HD_LINK_CYCLE_GROUPS, {HD_LINK}, "hd_c", mode)


def hop_diamond_link_cycle_threading_shape() -> dict[str, str]:
    return hop_diamond_link_cycle_shape(ParallelizationMode.THREADING)


def read_through_hop_shape() -> dict[str, str]:
    """C (pyarrow) reads P (pandas) and Q (pyarrow), where Q reads P only."""
    return _run(["rt_c"], {RtRoot, RtP, RtQ, RtC}, set(), "rt_c")


def read_through_root_shape() -> dict[str, str]:
    """Ca (pyarrow) reads root A (pandas) and Qa (pyarrow), where Qa reads A only."""
    return _run(["rt_ca"], {RtRoot, RtQa, RtCa}, set(), "rt_ca")


def hop_diamond_mirror_unrelated_link_shape() -> dict[str, str]:
    """The mirror shape next to an unrelated Link whose feature is also requested."""
    groups: set[type[FeatureGroup]] = HD_MIRROR_GROUPS | {LsRootX, LsRootW, LsZ}
    return _run(["hd_c", "ls_z"], groups, {UNRELATED_LINK}, "hd_c")


SHAPES: dict[str, Callable[[], dict[str, str]]] = {
    "hop_parent": hop_parent_shape,
    "twin_sibling": twin_sibling_shape,
    "twin_chain": twin_chain_shape,
    "hop_diamond": hop_diamond_shape,
    "hop_diamond_threading": hop_diamond_threading_shape,
    "hop_diamond_link": hop_diamond_link_shape,
    "hop_diamond_link_threading": hop_diamond_link_threading_shape,
    "hop_diamond_consumer_link": hop_diamond_consumer_link_shape,
    "hop_diamond_consumer_link_threading": hop_diamond_consumer_link_threading_shape,
    "hop_diamond_consumer": hop_diamond_consumer_shape,
    "hop_diamond_consumer_threading": hop_diamond_consumer_threading_shape,
    "hop_diamond_mirror": hop_diamond_mirror_shape,
    "hop_diamond_mirror_threading": hop_diamond_mirror_threading_shape,
    "hop_diamond_pq2": hop_diamond_pq2_shape,
    "hop_diamond_pq2_threading": hop_diamond_pq2_threading_shape,
    "hop_diamond_pq2_no_link": hop_diamond_pq2_no_link_shape,
    "hop_diamond_pq2_no_link_threading": hop_diamond_pq2_no_link_threading_shape,
    "hop_diamond_link_mirror": hop_diamond_link_mirror_shape,
    "hop_diamond_link_mirror_threading": hop_diamond_link_mirror_threading_shape,
    "hop_diamond_link_two_pandas": hop_diamond_link_two_pandas_shape,
    "hop_diamond_two_pandas": hop_diamond_two_pandas_shape,
    "hop_diamond_cycle": hop_diamond_cycle_shape,
    "hop_diamond_link_cycle": hop_diamond_link_cycle_shape,
    "hop_diamond_link_cycle_threading": hop_diamond_link_cycle_threading_shape,
    "read_through_hop": read_through_hop_shape,
    "read_through_root": read_through_root_shape,
    "hop_diamond_mirror_unrelated_link": hop_diamond_mirror_unrelated_link_shape,
}


def collect() -> dict[str, str]:
    collected: dict[str, str] = {}
    for shape, build in SHAPES.items():
        for key, value in build().items():
            collected[f"{shape}_{key}"] = value
    return collected


if __name__ == "__main__":
    print(json.dumps(collect(), sort_keys=True))
