"""Groups for column collision tests: twin requests are one feature name under two 'mode' values."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pyarrow as pa

from mloda.core.abstract_plugins.components.domain import Domain
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.provider import (
    ANY_OUTPUT_PART,
    ComputeFramework,
    DataCreatorFeatureGroup,
    FeatureGroup,
    FeatureSet,
    property_spec,
)
from mloda.user import Feature, FeatureName, GlobalFilter, Index, Options, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.helpers.shared_compute_frameworks import NoSeedPandasDataFrame

CALLS: list[str] = []
SOURCE_VALUES = [1, 2, 3]
T0 = datetime(2023, 1, 1)


def expected(mode: str) -> list[str]:
    return [f"{mode}{v}" for v in SOURCE_VALUES]


def twin(name: str, mode: str) -> Feature:
    return Feature(name, options=Options(group={"mode": mode}))


def context_twin(name: str, mode: str, marked: bool = True) -> Feature:
    """A twin differing in the context key 'mode'; marked with split_context_keys unless marked is False."""
    return Feature(name, options=Options(context={"mode": mode}), split_context_keys={"mode"} if marked else set())


def pushed_twin(name: str, mode: str, directive: str) -> Feature:
    """A request carrying 'mode' in its context and pushing it to its inputs with 'cascade' or 'propagate'."""
    keys = frozenset({"mode"})
    if directive == "cascade":
        return Feature(name, options=Options(context={"mode": mode}, cascade_context_keys=keys))
    return Feature(name, options=Options(context={"mode": mode}, propagate_context_keys=keys))


def twin_steps(features: list[Feature], group: type[FeatureGroup], **arguments: Any) -> list[FeatureGroupStep]:
    """Prepare and explain the request with the mloda arguments, return the planned steps of group (or a subclass)."""
    session = mloda.prepare(features, **arguments)
    assert mloda.explain(features, **arguments)
    assert session.engine is not None
    return [
        s
        for s in session.engine.execution_planner
        if isinstance(s, FeatureGroupStep) and issubclass(s.feature_group, group)
    ]


def read_column(data: Any, name: str) -> list[Any]:
    if isinstance(data, pa.Table):
        return list(data[name].to_pylist())
    if isinstance(data, dict):
        return list(data[name])
    if hasattr(data, "collect"):
        return list(data.collect()[name].to_list())
    if hasattr(data, "to_arrow_table"):
        return list(data.select(name).to_arrow_table()[name].to_pylist())
    return list(data[name].to_list())


def append_column(data: Any, name: str, values: list[Any]) -> Any:
    if isinstance(data, pa.Table):
        return data.append_column(name, pa.array(values))
    if isinstance(data, dict):
        return {**data, name: values}
    if hasattr(data, "append_column"):
        return data.append_column(name, values)
    if hasattr(data, "with_columns"):
        import polars as pl

        return data.with_columns(pl.Series(name, values))
    data[name] = values
    return data


def put_column(data: Any, name: str, values: list[Any]) -> Any:
    """append_column that overwrites on PyArrow too, as a chain writing over its input does."""
    if isinstance(data, pa.Table) and name in data.column_names:
        return data.set_column(data.column_names.index(name), name, pa.array(values))
    return append_column(data, name, values)


class TwinSource(DataCreatorFeatureGroup):
    """Root source of 'twin_src' and 'twin_other'; counts its calls in CALLS."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_src", "twin_other"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append(",".join(sorted(str(f.name) for f in features.features)))
        return {str(f.name): list(SOURCE_VALUES) for f in features.features}


class TwinArrowSource(DataCreatorFeatureGroup):
    """Root source of 'twin_asrc' on PyArrow only."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_asrc"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("twin_asrc")
        return {"twin_asrc": list(SOURCE_VALUES)}


class TwinLeft(DataCreatorFeatureGroup):
    """Left side of a join: 'twin_lsrc' with the key 'idx' and the time 't'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_lsrc"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("twin_lsrc")
        return {
            "idx": [0, 0, 0],
            "t": [T0 + timedelta(days=i) for i in range(3)],
            "twin_lsrc": list(SOURCE_VALUES),
        }


class TwinRight(DataCreatorFeatureGroup):
    """Right side of a join: 'twin_rother', 'idx', and 't' one hour before each left row."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rother"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("twin_rother")
        return {
            "idx": [0, 0, 0],
            "t": [T0 + timedelta(days=i) - timedelta(hours=1) for i in range(3)],
            "twin_rother": [10, 20, 30],
        }


class _TwinBase(FeatureGroup):
    """Appends its names as f"{mode}{value}" of SOURCE; reads INPUTS without the group options."""

    SOURCE = "twin_src"
    INPUTS: tuple[str, ...] = ("twin_src",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set()

    @classmethod
    def match_feature_group_criteria(cls, feature_name: Any, options: Any, data_access_collection: Any = None) -> bool:
        return str(feature_name) in cls.feature_names_supported()

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name, forward_group=False) for name in self.INPUTS}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        source = read_column(data, cls.SOURCE)
        for feature in sorted(features.features, key=lambda f: str(f.name)):
            # Skips an injected index feature (a Link on the group stamps idx into its set); idx is on the frame.
            if str(feature.name) in cls.feature_names_supported():
                mode = feature.options.get("mode")
                data = append_column(data, str(feature.name), [f"{mode}{v}" for v in source])
        return data


class TwinAppend(_TwinBase):
    """The input is declared with forward_group=False."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_x", "twin_y"}


class TwinAnyParts(_TwinBase):
    """Appending group of 'twin_p' declaring any output part; plans only, it never writes part columns."""

    OUTPUT_PARTS = (ANY_OUTPUT_PART,)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_p"}


class TwinKeyedG(_TwinBase):
    """Appending group of 'twin_k' for requests without the 'kind' option."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_k"}

    @classmethod
    def match_feature_group_criteria(cls, feature_name: Any, options: Any, data_access_collection: Any = None) -> bool:
        return str(feature_name) == "twin_k" and options.get("kind") is None


class TwinKeyedH(TwinKeyedG):
    """Appending group of 'twin_k' for requests with kind='h': writes the column of TwinKeyedG's twins."""

    @classmethod
    def match_feature_group_criteria(cls, feature_name: Any, options: Any, data_access_collection: Any = None) -> bool:
        return str(feature_name) == "twin_k" and options.get("kind") == "h"


class TwinAppendExclude(_TwinBase):
    """The input is declared with forward_group_exclude={'mode'}."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_xe"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_src", forward_group_exclude={"mode"})}


class TwinAppendSpec(_TwinBase):
    """'mode' is declared with PropertySpec(forward_to_inputs=False)."""

    PROPERTY_MAPPING = {
        "mode": property_spec("consumer-local mode", context=False, forward_to_inputs=False, default=None)
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_xs"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_src")}


class TwinReplace(_TwinBase):
    """replaces_rows twin: returns a dict of its own columns."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_r", "twin_r2"}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        source = read_column(data, cls.SOURCE)
        return {
            str(f.name): [f"{f.options.get('mode')}{v}" for v in source]
            for f in sorted(features.features, key=lambda f: str(f.name))
        }


class TwinReplaceExclude(TwinReplace):
    """replaces_rows twin whose input is declared with forward_group_exclude={'mode'}."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_re"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_src", forward_group_exclude={"mode"})}


class TwinReplaceSpec(TwinReplace):
    """replaces_rows twin whose 'mode' is declared with PropertySpec(forward_to_inputs=False)."""

    PROPERTY_MAPPING = {
        "mode": property_spec("consumer-local mode", context=False, forward_to_inputs=False, default=None)
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rs"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_src")}


class TwinReplaceConsumer(_TwinBase):
    """Reads the replaces_rows twin 'twin_r'."""

    SOURCE = "twin_r"
    INPUTS = ("twin_r",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rc"}


class TwinHop(_TwinBase):
    """Appending group on PyArrow or pandas over the PyArrow-only source 'twin_asrc'."""

    SOURCE = "twin_asrc"
    INPUTS = ("twin_asrc",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_h"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable, PandasDataFrame}


class TwinNoSeedHop(TwinHop):
    """'twin_h' on PyArrow or the pandas framework without a seed."""

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable, NoSeedPandasDataFrame}


class TwinLeftAppend(_TwinBase):
    """Appending group over the left join source."""

    SOURCE = "twin_lsrc"
    INPUTS = ("twin_lsrc",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_lx"}


class TwinJoinedInput(_TwinBase):
    """Appending group whose two inputs come from two sources, so its input frame is a join."""

    SOURCE = "twin_lsrc"
    INPUTS = ("twin_lsrc", "twin_rother")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_jx"}


class TwinJoinConsumer(_TwinBase):
    """Reads 'twin_lx' (the consumer's options forward) and 'twin_rother'; needs a Link between the sources."""

    SOURCE = "twin_lx"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_j"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_lx"), Feature("twin_rother", forward_group=False)}


class TwinConsumer(_TwinBase):
    """Copies 'twin_x' read under the consumer's own options (default forwarding)."""

    SOURCE = "twin_x"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_c", "twin_c2", "twin_zc"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_x")}


class TwinMixConsumer(_TwinBase):
    """Reads 'twin_x' (the consumer's options forward) and the source column 'twin_other'."""

    SOURCE = "twin_x"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_mix"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_x"), Feature("twin_other", forward_group=False)}


class TwinSiblingMix(_TwinBase):
    """Reads 'twin_x' (the consumer's options forward) and its sibling column 'twin_y'."""

    SOURCE = "twin_x"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_sm"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_x"), Feature("twin_y", forward_group=False)}


class TwinConsumerBoth(_TwinBase):
    """One consumer declaring both twins of 'twin_x' as inputs."""

    SOURCE = "twin_x"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_both"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature("twin_x", Options(group={"mode": "a"})),
            Feature("twin_x", Options(group={"mode": "b"})),
        }


class TwinConsumerBothContext(_TwinBase):
    """One consumer declaring both split-context twins of 'twin_x' as inputs."""

    SOURCE = "twin_x"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_both_ctx"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {context_twin("twin_x", "a"), context_twin("twin_x", "b")}


class TwinReadA(_TwinBase):
    """Reads 'twin_x' under mode 'a'."""

    SOURCE = "twin_x"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_ra"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_x", Options(group={"mode": "a"}))}


class TwinReadB(TwinReadA):
    """Reads 'twin_x' under mode 'b'; a group of its own, so a diamond has two reader steps."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rb"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_x", Options(group={"mode": "b"}))}


class TwinDiamond(_TwinBase):
    """Reads 'twin_ra' and 'twin_rb', which read the two twins of 'twin_x'."""

    SOURCE = "twin_ra"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_dia"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_ra"), Feature("twin_rb")}


class TwinPandasSource(DataCreatorFeatureGroup):
    """Root source of 'twin_psrc' on pandas only."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_psrc"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("twin_psrc")
        return {"twin_psrc": list(SOURCE_VALUES)}


class TwinPandasHop(TwinHop):
    """Appending group on PyArrow or pandas over the pandas-only source 'twin_psrc'."""

    SOURCE = "twin_psrc"
    INPUTS = ("twin_psrc",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_ph"}


class TwinHopConsumer(_TwinBase):
    """Pandas-only consumer of 'twin_h' (the consumer's options forward)."""

    SOURCE = "twin_h"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_hc"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PandasDataFrame}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_h")}


class TwinPandasHopConsumer(TwinHopConsumer):
    """PyArrow-only consumer of 'twin_ph'."""

    SOURCE = "twin_ph"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_phc"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_ph")}


class TwinHopFedJoinReader(_TwinBase):
    """PyArrow reader of 'hd_q' (a join) and 'hd_p' (a hop), appending 'hd_ct'."""

    SOURCE = "hd_q"
    INPUTS = ("hd_q", "hd_p")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"hd_ct"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}


class TwinHopFedJoinReaderSplit(TwinHopFedJoinReader):
    """Mode 'a' reads 'hd_q' and 'hd_p'; any other mode reads only 'hd_q'."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        names = ("hd_q", "hd_p") if options.get("mode") == "a" else ("hd_q",)
        return {Feature(name, forward_group=False) for name in names}


class TwinHopFedJoinReaderConsumer(_TwinBase):
    """PyArrow copy of 'hd_ct' read under the consumer's own options (default forwarding)."""

    SOURCE = "hd_ct"
    INPUTS = ("hd_ct",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"hd_cc"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("hd_ct")}


class TwinFedJoinConsumer(_TwinBase):
    """PyArrow reader of 'xp_a', 'xp_b' (a join) and 'xp_p' (a hop), appending 'xp_t'."""

    SOURCE = "xp_b"
    INPUTS = ("xp_a", "xp_b", "xp_p")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"xp_t"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}


class TwinFedJoinConsumerSplit(TwinFedJoinConsumer):
    """Mode 'a' reads all three inputs; any other mode reads 'xp_a' and 'xp_b' only."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        names = self.INPUTS if options.get("mode") == "a" else ("xp_a", "xp_b")
        return {Feature(name, forward_group=False) for name in names}


class TwinPartsGroup(FeatureGroup):
    """Appending group with the output part 'part': a whole writes 'twin_w' and 'twin_w~part', a part only the latter."""

    OUTPUT_PARTS = ("part",)
    PROPERTY_MAPPING = {
        "policy": property_spec("raise or flag", context=False, forward_to_inputs=False, default="raise")
    }

    @classmethod
    def match_feature_group_criteria(cls, feature_name: Any, options: Any, data_access_collection: Any = None) -> bool:
        return str(feature_name) == "twin_w"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_src")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        source = read_column(data, "twin_src")
        for feature in features.features:
            policy = feature.options.get("policy")
            if not feature.parts_only:
                data = append_column(data, "twin_w", [f"whole[{policy}]{v}" for v in source])
            data = append_column(data, "twin_w~part", [f"part[{policy}]{v}" for v in source])
        return data


class TwinSparkAppend(FeatureGroup):
    """Appending group on Spark over the 'value' column of the Spark test source."""

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        from mloda_plugins.compute_framework.base_implementations.spark.spark_framework import SparkFramework

        return {SparkFramework}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_spark"}

    @classmethod
    def match_feature_group_criteria(cls, feature_name: Any, options: Any, data_access_collection: Any = None) -> bool:
        return str(feature_name) in cls.feature_names_supported()

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("value", forward_group=False)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        import pyspark.sql.functions as F

        for feature in features.features:
            mode = feature.options.get("mode")
            data = data.withColumn(str(feature.name), F.concat(F.lit(mode), F.col("value").cast("string")))
        return data


class TwinSparkConsumer(TwinSparkAppend):
    """Spark consumer of 'twin_spark' (the consumer's options forward)."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_spark_c"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_spark")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        import pyspark.sql.functions as F

        for feature in features.features:
            mode = feature.options.get("mode")
            data = data.withColumn(str(feature.name), F.concat(F.lit(mode), F.col("twin_spark")))
        return data


class SparkFilterA(TwinSparkAppend):
    """Spark group: 'spark_fa' copies the Spark test column 'value'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"spark_fa"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        import pyspark.sql.functions as F

        for feature in features.features:
            data = data.withColumn(str(feature.name), F.col("value"))
        return data


class SparkFilterB(SparkFilterA):
    """Spark group: 'spark_fb' copies the Spark test column 'value'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"spark_fb"}


class TwinJoinReplace(_TwinBase):
    """replaces_rows group over both join sides: returns a dict of its own column 'twin_jr'."""

    SOURCE = "twin_lsrc"
    INPUTS = ("twin_lsrc", "twin_rother")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_jr"}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"twin_jr": list(read_column(data, cls.SOURCE))}


class TwinJoinReplaceReader(_TwinBase):
    """Appending reader of 'twin_jr' (forward_group=False)."""

    SOURCE = "twin_jr"
    INPUTS = ("twin_jr",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_jrx"}


class TwinJoinReplaceConsumer(_TwinBase):
    """Copies 'twin_jrx' read under the consumer's own options (default forwarding)."""

    SOURCE = "twin_jrx"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_jrc"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("twin_jrx")}


class TwinReduce(_TwinBase):
    """replaces_rows group over the left source: one row with the key 'idx' and the sum 'twin_red'."""

    SOURCE = "twin_lsrc"
    INPUTS = ("twin_lsrc",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_red"}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"idx": [0], "twin_red": [sum(read_column(data, cls.SOURCE))]}


class TwinReducedBack(_TwinBase):
    """Appending reader of the raw 'twin_lsrc' and the reduced 'twin_red'; needs a Link between the two."""

    SOURCE = "twin_lsrc"
    INPUTS = ("twin_lsrc", "twin_red")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_back"}


class TwinStackRight(DataCreatorFeatureGroup):
    """Right side of an append or union link: 'twin_rstack' with the key 'ridx'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rstack"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("twin_rstack")
        return {"ridx": [0, 0, 0], "twin_rstack": [10, 20, 30]}


class TwinStacked(_TwinBase):
    """Appending group reading both sides of an append or union link."""

    SOURCE = "twin_lsrc"
    INPUTS = ("twin_lsrc", "twin_rstack")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_st"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature("twin_lsrc", forward_group=False, index=Index(("idx",))),
            Feature("twin_rstack", forward_group=False, index=Index(("ridx",))),
        }


class TwinSharedRight(DataCreatorFeatureGroup):
    """Second right join source: 'twin_rshared' with the key 'idx'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rshared"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("twin_rshared")
        return {"idx": [0, 0, 0], "twin_rshared": [7, 8, 9]}


class TwinSharedJoined(_TwinBase):
    """Appending group reading 'twin_lsrc' and 'twin_rshared', so TwinLeft is a shared join destination."""

    SOURCE = "twin_lsrc"
    INPUTS = ("twin_lsrc", "twin_rshared")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_sx"}


class SalesSource(DataCreatorFeatureGroup):
    """Root source of 'twin_sales' in the Sales domain."""

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("Sales")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_sales"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("twin_sales")
        return {"twin_sales": list(SOURCE_VALUES)}


class SalesOnlySource(SalesSource):
    """Root source of 'twin_dsrc' in the Sales domain only."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_dsrc"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("twin_dsrc")
        return {"twin_dsrc": list(SOURCE_VALUES)}


class SalesOnlyConsumer(_TwinBase):
    """Default-domain appending consumer of the Sales-only 'twin_dsrc'."""

    SOURCE = "twin_dsrc"
    INPUTS = ("twin_dsrc",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_dx"}


class DomainPSource(DataCreatorFeatureGroup):
    """Default-domain source of 'twin_pin'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_pin"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("twin_pin")
        return {"twin_pin": list(SOURCE_VALUES)}


class DomainSSource(DomainPSource):
    """Sales-domain subclass of DomainPSource serving the same input name."""

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("Sales")


class DomainPConsumer(_TwinBase):
    """Default-domain appending consumer of 'twin_pin'."""

    SOURCE = "twin_pin"
    INPUTS = ("twin_pin",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_pc"}


class FilterSource(DataCreatorFeatureGroup):
    """Root source of 'fsrc' (1 2 3); counts its calls in CALLS."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fsrc"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        CALLS.append("fsrc")
        return {"fsrc": list(SOURCE_VALUES)}


class _FilterBase(FeatureGroup):
    """Appends each supported name as combine() of the INPUTS columns; no options involved."""

    INPUTS: tuple[str, ...] = ("fsrc",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set()

    @classmethod
    def match_feature_group_criteria(cls, feature_name: Any, options: Any, data_access_collection: Any = None) -> bool:
        return str(feature_name) in cls.feature_names_supported()

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name) for name in self.INPUTS}

    @classmethod
    def combine(cls, name: str, columns: list[list[Any]]) -> list[Any]:
        return list(columns[0])

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        columns = [read_column(data, name) for name in cls.INPUTS]
        for feature in sorted(features.features, key=lambda f: str(f.name)):
            name = str(feature.name)
            if name in cls.feature_names_supported():
                data = append_column(data, name, cls.combine(name, columns))
        return data


class FilterA(_FilterBase):
    """'fa' copies 'fsrc'; 'fa2' doubles it (two features of one step)."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fa", "fa2"}

    @classmethod
    def combine(cls, name: str, columns: list[list[Any]]) -> list[Any]:
        return [v * (2 if name == "fa2" else 1) for v in columns[0]]


class FilterB(_FilterBase):
    """'fb' copies 'fsrc'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fb"}


class FilterInline(_FilterBase):
    """'fi' copies 'fsrc' and declares final_filters() False."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fi"}

    @classmethod
    def final_filters(cls) -> bool:
        return False


class FilterCofA(_FilterBase):
    """'fc_a' is ten times 'fa'."""

    INPUTS = ("fa",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fc_a"}

    @classmethod
    def combine(cls, name: str, columns: list[list[Any]]) -> list[Any]:
        return [v * 10 for v in columns[0]]


class FilterCofB(FilterCofA):
    """'fc_b' is ten times 'fb'."""

    INPUTS = ("fb",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fc_b"}


class FilterDofAB(_FilterBase):
    """'fd_ab' is 'fa' plus 'fb'."""

    INPUTS = ("fa", "fb")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fd_ab"}

    @classmethod
    def combine(cls, name: str, columns: list[list[Any]]) -> list[Any]:
        return [a + b for a, b in zip(*columns)]


class FilterEofSrcA(_FilterBase):
    """'fe' is 'fsrc' times 100 plus 'fa'."""

    INPUTS = ("fsrc", "fa")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fe"}

    @classmethod
    def combine(cls, name: str, columns: list[list[Any]]) -> list[Any]:
        return [s * 100 + a for s, a in zip(*columns)]


class FilterReplace(_FilterBase):
    """replaces_rows group: 'fr' is 'fa' times 100, returned as a dict of its own column."""

    INPUTS = ("fa",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fr"}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"fr": [v * 100 for v in read_column(data, "fa")]}


class FilterOfReplace(_FilterBase):
    """'fo' is 'fr' plus one."""

    INPUTS = ("fr",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fo"}

    @classmethod
    def combine(cls, name: str, columns: list[list[Any]]) -> list[Any]:
        return [v + 1 for v in columns[0]]


class FilterGofAO(_FilterBase):
    """'fg' is 'fa' plus 'fo' (one input behind a replaces_rows step)."""

    INPUTS = ("fa", "fo")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fg"}

    @classmethod
    def combine(cls, name: str, columns: list[list[Any]]) -> list[Any]:
        return [a + b for a, b in zip(*columns)]


class FilterHopConsumer(FilterEofSrcA):
    """Pandas-only 'fh' (like 'fe') reading 'fa' and 'fsrc' pinned to PyArrow."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fh"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PandasDataFrame}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name, compute_framework="PyArrowTable") for name in self.INPUTS}


class FilterHopConsumerAside(FilterEofSrcA):
    """PyArrow-only 'fh2' (like 'fe') reading 'fa' pinned to pandas and 'fsrc' pinned to PyArrow."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fh2"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("fsrc", compute_framework="PyArrowTable"), Feature("fa", compute_framework="PandasDataFrame")}


class FilterLeftA(_FilterBase):
    """'fl' copies 'twin_lsrc' (the left join source)."""

    INPUTS = ("twin_lsrc",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fl"}


class FilterLeftB(FilterLeftA):
    """'fl2' copies 'twin_lsrc'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fl2"}


class FilterJoinConsumer(_FilterBase):
    """'fj' is 'fl' plus 'twin_rother'; needs a Link between the sources."""

    INPUTS = ("fl", "twin_rother")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fj"}

    @classmethod
    def combine(cls, name: str, columns: list[list[Any]]) -> list[Any]:
        return [a + b for a, b in zip(*columns)]


class FilterLeftKConsumer(FilterJoinConsumer):
    """'fk' is 'fl2' plus 'twin_rother'; the unfiltered reader of the one join."""

    INPUTS = ("fl2", "twin_rother")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fk"}


class FilterCrossJoinConsumer(FilterJoinConsumer):
    """PyArrow 'pj' is 'fl' (PyArrow) plus 'twin_rother' (pandas)."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pj"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature("fl", compute_framework="PyArrowTable"),
            Feature("twin_rother", compute_framework="PandasDataFrame"),
        }


# shape -> (requested names, equal-filters by column, expected rows per requested name)
FILTER_SHAPES: dict[str, tuple[list[str], dict[str, int], list[list[int]]]] = {
    "s1a": (["fa", "fb"], {"fa": 2}, [[2], [1, 2, 3]]),
    "s1b": (["fa", "fb"], {"fb": 2}, [[1, 2, 3], [2]]),
    "s1c": (["fb", "fa"], {"fa": 2}, [[1, 2, 3], [2]]),
    "s1a_with_root": (["fa", "fb", "fsrc"], {"fa": 2}, [[2], [1, 2, 3], [1, 2, 3]]),
    "s2": (["fa", "fc_b"], {"fa": 2}, [[2], [10, 20, 30]]),
    "s3_with_sibling": (["fc_a", "fb"], {"fa": 2}, [[20], [1, 2, 3]]),
    "s5": (["fa", "fb"], {"fsrc": 2}, [[2], [2]]),
    "root_filter_consumer_of_both": (["fd_ab"], {"fsrc": 2}, [[4]]),
    "s7": (["fe", "fb"], {"fa": 2}, [[202], [1, 2, 3]]),
    "s8": (["fa", "fb"], {"fa": 2, "fb": 3}, [[2], [3]]),
    "consumer_of_consumer": (["fc_a", "fa"], {"fc_a": 20}, [[20], [1, 2, 3]]),
    "chain": (["fc_a", "fb"], {"fa": 2, "fc_a": 20}, [[20], [1, 2, 3]]),
    "consumer_filter": (["fd_ab"], {"fd_ab": 4}, [[4]]),
    "two_features_one_filtered": (["fa", "fa2", "fb"], {"fa": 2}, [[2], [4], [1, 2, 3]]),
}


def equal_filter(filters: dict[str, int]) -> GlobalFilter:
    """A GlobalFilter with one equal-filter per column."""
    result = GlobalFilter()
    for column, value in filters.items():
        result.add_filter(column, "equal", {"value": value})
    return result


def filter_features(names: list[str]) -> list[Feature]:
    return [Feature(name) for name in names]


class TwinKeyedReplace(_FilterBase):
    """replaces_rows group over 'twin_lsrc': 'twin_rk' is 100 times it; declares the link key 'idx' and returns it."""

    INPUTS = ("twin_lsrc",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rk"}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("idx",))]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"idx": [0, 0, 0], "twin_rk": [v * 100 for v in read_column(data, "twin_lsrc")]}


class TwinKeyedReplaceJoin(_FilterBase):
    """'twin_rkj' is 'twin_rk' plus 'twin_rother'; needs a Link between the sources."""

    INPUTS = ("twin_rk", "twin_rother")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rkj"}

    @classmethod
    def combine(cls, name: str, columns: list[list[Any]]) -> list[Any]:
        return [a + b for a, b in zip(*columns)]


class TwinKeylessReplace(TwinKeyedReplace):
    """Like TwinKeyedReplace but neither declares nor returns the link key."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rn"}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"twin_rn": [v * 100 for v in read_column(data, "twin_lsrc")]}


class TwinKeylessReplaceJoin(TwinKeyedReplaceJoin):
    """'twin_rnj' is 'twin_rn' plus 'twin_rother'; needs a Link between the sources."""

    INPUTS = ("twin_rn", "twin_rother")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_rnj"}


class _ScoreBase(FeatureGroup):
    """In DOMAIN, appends NAME as FACTOR times the first of INPUTS, given as (name, domain) pairs."""

    NAME = ""
    DOMAIN = "reader"
    FACTOR = 1
    INPUTS: tuple[tuple[str, str], ...] = (("twin_src", "default_domain"),)

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain(cls.DOMAIN)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.NAME} if cls.NAME else set()

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name, domain=domain) for name, domain in self.INPUTS}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        source = read_column(data, cls.INPUTS[0][0])
        return append_column(data, cls.NAME, [v * cls.FACTOR for v in source])


class _ScoreOverwrite(_ScoreBase):
    """For a group whose input frame already holds the column it writes."""

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        source = read_column(data, cls.INPUTS[0][0])
        return put_column(data, cls.NAME, [v * cls.FACTOR for v in source])


class ScoreSales(_ScoreBase):
    NAME, DOMAIN, FACTOR = "score", "Sales", 10


class ScoreRisk(_ScoreBase):
    NAME, DOMAIN, FACTOR = "score", "Risk", 7


class ScoreChain(_ScoreOverwrite):
    NAME, DOMAIN, FACTOR = "score", "Chain", 3
    INPUTS = (("score", "Sales"),)


class ScoreRaw(DataCreatorFeatureGroup):
    """Root 'score' in the raw domain, with a second column 'region' that nothing overwrites."""

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("raw")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"score", "region"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"score": list(SOURCE_VALUES), "region": [v * 100 for v in SOURCE_VALUES]}


class ScoreClean(_ScoreOverwrite):
    NAME, DOMAIN, FACTOR = "score", "Clean", 5
    INPUTS = (("score", "raw"),)


class ScoreJoinedSales(_ScoreBase):
    """'score' over the joined frame of TwinLeft and TwinRight."""

    NAME, DOMAIN = "score", "JoinedSales"
    INPUTS = (("twin_lsrc", "default_domain"), ("twin_rother", "default_domain"))


class ScoreJoinedRisk(_ScoreBase):
    NAME, DOMAIN, FACTOR = "score", "JoinedRisk", 2
    INPUTS = (("twin_lsrc", "default_domain"), ("twin_rother", "default_domain"))


class ReadSales(_ScoreBase):
    NAME = "read_sales"
    INPUTS = (("score", "Sales"),)


class ReadRaw(_ScoreBase):
    NAME = "read_raw"
    INPUTS = (("score", "raw"),)


class ReadChain(_ScoreBase):
    NAME = "read_chain"
    INPUTS = (("score", "Chain"),)


class ReadSalesAndRisk(_ScoreBase):
    NAME = "read_both"
    INPUTS = (("score", "Sales"), ("score", "Risk"))


class ReadSalesAndChain(_ScoreBase):
    NAME = "read_inner_and_outer"
    INPUTS = (("score", "Sales"), ("score", "Chain"))


class ScoreViaReader(_ScoreOverwrite):
    """'score' from 'read_sales' and the Sales 'score': a reader of the inner column feeds the outer writer."""

    NAME, DOMAIN, FACTOR = "score", "ViaReader", 2
    INPUTS = (("read_sales", "reader"), ("score", "Sales"))


class ScoreThird(_ScoreOverwrite):
    """'score' over the Chain 'score', the third writer of the chain."""

    NAME, DOMAIN, FACTOR = "score", "Third", 2
    INPUTS = (("score", "Chain"),)


class ScoreOther(_ScoreBase):
    NAME = "other"


class ReadSalesAndOther(_ScoreBase):
    NAME = "read_sales_and_other"
    INPUTS = (("score", "Sales"), ("other", "reader"))


class ScoreLeftSales(_ScoreBase):
    NAME, DOMAIN = "score", "LeftSales"
    INPUTS = (("twin_lsrc", "default_domain"),)


class ScoreLeftRisk(ScoreLeftSales):
    DOMAIN = "LeftRisk"


class ReadLeftSalesJoined(_ScoreBase):
    """Reads the LeftSales 'score' and 'twin_rother'; needs a Link between the sources."""

    NAME = "read_joined"
    INPUTS = (("score", "LeftSales"), ("twin_rother", "default_domain"))


class ScoreClean2(ScoreClean):
    DOMAIN, FACTOR = "Clean2", 7


class ScoreReport(_ScoreBase):
    """'report' is the Clean 'score' plus the root's 'region'."""

    NAME = "report"
    INPUTS = (("score", "Clean"), ("region", "raw"))

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        columns = [read_column(data, name) for name, _ in cls.INPUTS]
        return append_column(data, cls.NAME, [a + b for a, b in zip(*columns)])


class ScoreRec(_ScoreBase):
    """Chained with itself: level 'n' of 'rec' adds one to level n-1, level 0 to 'twin_src'."""

    NAME = "rec"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        level = options.get("n")
        if level == 0:
            return {Feature("twin_src", domain="default_domain", forward_group=False)}
        return {Feature("rec", Options(group={"n": level - 1}), domain="reader", forward_group=False)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        level = next(iter(features.features)).options.get("n")
        source = read_column(data, "twin_src" if level == 0 else "rec")
        return append_column(data, "rec", [v + 1 for v in source])


class ReadRec(_ScoreBase):
    """Reads level 1 of 'rec'."""

    NAME = "read_rec"
    INPUTS = (("rec", "reader"),)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("rec", Options(group={"n": 1}), domain="reader", forward_group=False)}


class ScorePairA(_TwinBase):
    """In its domain, appends 'score' as f"{domain}{mode}{value}" of SOURCE."""

    DOMAIN = "PairA"

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain(cls.DOMAIN)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"score"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(self.SOURCE, domain="default_domain", forward_group=False)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        mode = next(iter(features.features)).options.get("mode")
        return append_column(data, "score", [f"{cls.DOMAIN}{mode}{v}" for v in read_column(data, cls.SOURCE)])


class ScorePairB(ScorePairA):
    """Over another root source than ScorePairA, so the two never share a frame."""

    SOURCE, DOMAIN = "twin_asrc", "PairB"


class ScoreWithExtra(_ScoreBase):
    """Writes 'score' and, in the same step, 'extra'."""

    DOMAIN = "Extra"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"score", "extra"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        source = read_column(data, "twin_src")
        for name in sorted(str(f.name) for f in features.features):
            data = append_column(data, name, [v * (2 if name == "score" else 100) for v in source])
        return data


class ReadExtra(_ScoreBase):
    NAME = "read_extra"
    INPUTS = (("extra", "Extra"),)


class ScoreRegion(_ScoreBase):
    """Appends 'score' from 'region', over a frame that holds the root's 'score'."""

    NAME, DOMAIN = "score", "Region"
    INPUTS = (("region", "raw"),)


class ScoreRegionReplace(_ScoreOverwrite):
    NAME, DOMAIN = "score", "RegionReplace"
    INPUTS = (("region", "raw"),)


class ScoreRegionDict(_ScoreBase):
    """Returns a dict of its own 'score', without replaces_rows()."""

    NAME, DOMAIN = "score", "RegionDict"
    INPUTS = (("region", "raw"),)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.NAME: read_column(data, "region")}


class ScoreRepeat(_ScoreBase):
    """Appends 'score' over the 'score' it reads."""

    NAME, DOMAIN = "score", "Repeat"
    INPUTS = (("score", "raw"),)


class ScoreRepeatClean(ScoreRepeat):
    DOMAIN = "RepeatClean"
    INPUTS = (("score", "Clean"),)


class ScoreBleed(_ScoreBase):
    """Appends 'bleed' and, unasked, 'score'."""

    NAME, DOMAIN = "bleed", "Bleed"

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return append_column(super().calculate_feature(data, features), "score", read_column(data, "twin_src"))


class ReadBleed(_ScoreBase):
    NAME = "read_bleed"
    INPUTS = (("bleed", "Bleed"),)


class ScoreAfterBleed(_ScoreBase):
    NAME, DOMAIN = "score", "AfterBleed"
    INPUTS = (("read_bleed", "reader"),)
