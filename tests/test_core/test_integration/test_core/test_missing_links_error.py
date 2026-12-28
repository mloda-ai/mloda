"""
Test Suite for Missing Links Validation

This test verifies that the framework provides a helpful error message when a user
creates a feature with multiple dependencies but forgets to provide explicit Links.

Expected Behavior:
When a feature declares multiple input_features() but no Links are provided,
the Engine should raise a clear ValueError during initialization (not at runtime)
with guidance on how to fix the issue.

This prevents confusing KeyError messages at runtime and educates users about
the requirement for explicit Links when merging multiple dependencies.
"""

import re
from pathlib import Path
from typing import Any, Callable, ClassVar, cast

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.provider import BaseArtifact
from mloda.provider import ComputeFramework
from mloda.provider import FeatureGroup
from mloda.user import DataAccessCollection
from mloda.user import DataType
from mloda.user import Feature
from mloda.user import FeatureName
from mloda.provider import FeatureSet
from mloda.provider import DataCreatorFeatureGroup
from mloda.user import JoinSpec
from mloda.user import Link
from mloda.user import Options
from mloda.user import PluginCollector
from mloda.user import mloda
from mloda.user.pandas import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.feature_group.input_data.file_formats.csv_fg import CsvFG
from tests.mixins.reader_feature_groups.format_file_writers import write_csv


# Test Feature Groups
class RootFeatureA(DataCreatorFeatureGroup):
    """First root feature for testing"""

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"id": [1, 2, 3], cls.get_class_name(): [10, 20, 30]}


class RootFeatureB(DataCreatorFeatureGroup):
    """Second root feature for testing"""

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"id": [1, 2, 3], cls.get_class_name(): [100, 200, 300]}


class MultiDependencyFeature(FeatureGroup):
    """
    Feature with multiple dependencies - requires explicit Links to merge them.
    This will trigger the validation error when Links are not provided.
    """

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature.int32_of("RootFeatureA"),
            Feature.int32_of("RootFeatureB"),
        }

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        # This would fail at runtime if Links are missing
        col_a = data.column("RootFeatureA")
        col_b = data.column("RootFeatureB")
        return {cls.get_class_name(): pc.add(col_a, col_b)}


class SplitMetricSource(DataCreatorFeatureGroup):
    """Root group producing two columns; differing Options plan as two option buckets."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"metric_a", "metric_b"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = {"metric_a": [10, 20, 30], "metric_b": [100, 200, 300]}
        return {"id": [1, 2, 3], **{name: values[name] for name in features.get_all_names() if name in values}}


class MetricConverter(FeatureGroup):
    """Requests metric_a with an extra group option, splitting SplitMetricSource into a
    second option bucket relative to a sibling requesting metric_b without it."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("metric_a", options={"unit": "x"})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): data.column("metric_a")}


class MetricCombiner(FeatureGroup):
    """Declares inputs spanning both option buckets of SplitMetricSource (via MetricConverter
    and directly via metric_b) with no Link, which is rejected at plan time."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature.int32_of("MetricConverter"),
            Feature.int32_of("metric_b"),
        }

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        col_conv = data.column("MetricConverter")
        col_b = data.column("metric_b")
        return {cls.get_class_name(): pc.add(col_conv, col_b)}


class MetricConverterScale(FeatureGroup):
    """Requests metric_a with unit AND scale, giving SplitMetricSource a third option bucket that
    MetricCombiner never spans (it only spans the {unit: 'x'} and {} buckets)."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("metric_a", options={"unit": "x", "scale": 2})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): data.column("metric_a")}


class SplitSourceDtype(DataCreatorFeatureGroup):
    """Root feature group producing two columns, requested with differing data types (no options)."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"d_a", "d_b"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = {"d_a": [10, 20, 30], "d_b": [100, 200, 300]}
        return {"id": [1, 2, 3], **{name: values[name] for name in features.get_all_names() if name in values}}


class DtypeCombiner(FeatureGroup):
    """Requests d_a as int32 and d_b as int64 with no Link: a data-type-only split of
    SplitSourceDtype, unrelated to any option."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("d_a"), Feature.int64_of("d_b")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): pc.add(data.column("d_a"), data.column("d_b"))}


class DtypeOptionSibling(FeatureGroup):
    """Requests d_a with an unrelated option, giving SplitSourceDtype a third, option-differing
    bucket elsewhere in the plan (unrelated to DtypeCombiner's dtype-only split)."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("d_a", options={"unit": "x"})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): data.column("d_a")}


class SplitSourceDtypeArtifact(SplitSourceDtype):
    """SplitSourceDtype with an artifact, so the same-framework merge skips it and the data-type split stays."""

    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        return BaseArtifact


class R5Root(DataCreatorFeatureGroup):
    """Single root feature; X5Intermediate splits on top of it without ever breaking anything."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"r5"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"id": [1, 2, 3], "r5": [1, 2, 3]}


class VersionedReader(FeatureGroup):
    """ver_value scales metric_a by its option; either reader copies the version scaled by 10."""

    calls: ClassVar[list[list[str]]] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ver_value", "a_ver_reader", "z_ver_reader"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "ver_value":
            # Both versions read one metric_a, so only the versions themselves can keep the calls apart.
            return {Feature("metric_a", forward_group=False)}
        return {Feature("ver_value", options={"times": 10})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.calls.append(sorted(str(f.name) for f in features.features))
        columns = {}
        for f in features.features:
            name = str(f.name)
            columns[name] = data["metric_a"] * f.options.get("times", 1) if name == "ver_value" else data["ver_value"]
        return data.assign(**columns)


_CYCLE_INPUTS = {"cycle_x1": "r5", "cycle_y": "cycle_x1", "cycle_x2": "cycle_y"}


class CycleGroupG(FeatureGroup):
    """cycle_x1 and cycle_x2 sit on either side of CycleGroupH's cycle_y; each adds 1 to its input."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"cycle_x1", "cycle_x2"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(_CYCLE_INPUTS[str(feature_name)])}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        for name in (str(name) for name in features.get_all_names()):
            data = data.append_column(name, pc.add(data[_CYCLE_INPUTS[name]], 1))
        return data


class CycleGroupH(CycleGroupG):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"cycle_y"}


def _non_forwarded_k(value: int) -> Options:
    options = Options(group={"k": value})
    options.mark_non_forwarded("k")
    return options


class X5Intermediate(FeatureGroup):
    """Non-root feature group: forwards r5 unchanged under two names. Requesting it with two
    different (non-forwarded) values of 'k' splits it into two option buckets, but since 'k' is
    never forwarded to r5, both buckets compute the exact same r5 values and merging them succeeds
    without any Link."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("r5", forward_group=False)}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(str(features.get_all_names()[0]), data.column("r5"))

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"x5_a", "x5_b"}


class Z5UnrelatedTypo(FeatureGroup):
    """Merges the two X5Intermediate option buckets (which succeeds, since 'k' never forwards),
    then hits an unrelated KeyError from a typo'd column access."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature("x5_a", options=_non_forwarded_k(1), data_type=DataType.INT32),
            Feature("x5_b", options=_non_forwarded_k(2), data_type=DataType.INT32),
        }

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        base = pc.add(data.column("x5_a"), data.column("x5_b"))
        data.column("column_that_does_not_exist")
        return data.append_column(cls.get_class_name(), base)


class LinkedSplitSource(DataCreatorFeatureGroup):
    """Root feature group split into two option buckets that the user already Linked."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"l_a", "l_b"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = {"l_a": [10, 20, 30], "l_b": [100, 200, 300]}
        return {"id": [1, 2, 3], **{name: values[name] for name in features.get_all_names() if name in values}}


class LinkedConverter(FeatureGroup):
    """Requests l_a with an extra option, splitting LinkedSplitSource into a second bucket."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("l_a", options={"unit": "x"})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(cls.get_class_name(), data.column("l_a"))


class LinkedCombiner(FeatureGroup):
    """Merges the two (already-Linked) LinkedSplitSource buckets, then hits an unrelated
    KeyError from a typo'd column access."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature.int32_of("LinkedConverter"),
            Feature.int32_of("l_b", options={"unit": "y"}),
        }

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        base = pc.add(data.column("LinkedConverter"), data.column("l_b"))
        data.column("column_that_does_not_exist")
        return data.append_column(cls.get_class_name(), base)


class MixedKeySource(DataCreatorFeatureGroup):
    """Root feature group split by two option keys of different types (int and str)."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"m_x"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"id": [1, 2, 3], "m_x": [10, 20, 30]}


class ConvIntKey(FeatureGroup):
    """Requests m_x with an int option key (1), one of the two MixedKeySource buckets."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(
                "m_x",
                options=Options(group=cast("dict[str, Any]", {1: "a"})),
                data_type=DataType.INT32,
            )
        }

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): data.column("m_x")}


class ConvStrKey(FeatureGroup):
    """Requests m_x with a str option key ('unit'), the other MixedKeySource bucket."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("m_x", options={"unit": "b"})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): data.column("m_x")}


class CombMixedKeys(FeatureGroup):
    """Merges the two MixedKeySource buckets (int key vs str key) with no Link."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("ConvIntKey"), Feature.int32_of("ConvStrKey")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): pc.add(data.column("ConvIntKey"), data.column("ConvStrKey"))}


class DirectSplitConsumer(FeatureGroup):
    """Reads metric_a with an option and metric_b without one, both directly from SplitMetricSource."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("metric_a", options={"unit": "x"}), Feature.int32_of("metric_b")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): pc.add(data.column("metric_a"), data.column("metric_b"))}


class NonRootMetricRelay(FeatureGroup):
    """Non-root feature group serving two names, each reading one SplitMetricSource column."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        source = {"relay_a": "metric_a", "relay_b": "metric_b"}[str(feature_name)]
        return {Feature.int32_of(source)}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        source = {"relay_a": "metric_a", "relay_b": "metric_b"}
        name = str(features.get_all_names()[0])
        return data.append_column(name, data.column(source[name]))

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"relay_a", "relay_b"}


class NonRootSplitConsumer(FeatureGroup):
    """Reads relay_a with an option and relay_b without, splitting NonRootMetricRelay over two root steps."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("relay_a", options={"unit": "x"}), Feature.int32_of("relay_b")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): pc.add(data.column("relay_a"), data.column("relay_b"))}


class LinkedDirectConsumer(FeatureGroup):
    """Reads l_a and l_b directly from LinkedSplitSource, split by option and joined by a Link."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("l_a", options={"unit": "x"}), Feature.int32_of("l_b", options={"unit": "y"})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): pc.add(data.column("l_a"), data.column("l_b"))}


class SameNameOptionConsumer(FeatureGroup):
    """Reads metric_a twice, with and without a group option, from SplitMetricSource."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("metric_a", options={"unit": "x"}), Feature.int32_of("metric_a")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): data.column("metric_a")}


class SameNameDtypeConsumer(FeatureGroup):
    """Reads d_a twice, as int32 and as int64, from SplitSourceDtype."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int32_of("d_a"), Feature.int64_of("d_a")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): data.column("d_a")}


class ScalingSource(DataCreatorFeatureGroup):
    """Root feature group serving pm, scaled by 1000 when requested with option unit == 'x'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pm"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        scaled = any(feature.options.get("unit") == "x" for feature in features.features)
        return {"id": [1, 2, 3], "pm": [1000, 2000, 3000] if scaled else [1, 2, 3]}


class ScalingConsumer(FeatureGroup):
    """cons_x reads the scaled variant of pm, cons_plain the plain one; both live in one feature group."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "cons_x":
            return {Feature.int64_of("pm", options={"unit": "x"})}
        return {Feature.int64_of("pm")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {str(name): data.column("pm") for name in features.get_all_names()}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"cons_x", "cons_plain"}


class ScalingDownstream(FeatureGroup):
    """Reads both ScalingConsumer features, which span two differing variants of ScalingSource."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int64_of("cons_x"), Feature.int64_of("cons_plain")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): pc.add(data.column("cons_x"), data.column("cons_plain"))}


class IntraDepConsumer(FeatureGroup):
    """iq_x and iq_plain read differing pm variants; iq_dep reads iq_plain from this same feature group."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        name = str(feature_name)
        if name == "iq_x":
            return {Feature.int64_of("pm", options={"unit": "x"})}
        if name == "iq_plain":
            return {Feature.int64_of("pm")}
        return {Feature.int64_of("iq_plain")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        for name in features.get_all_names():
            if name in ("iq_x", "iq_plain"):
                data = data.append_column(str(name), data.column("pm"))
            elif name == "iq_dep":
                data = data.append_column(str(name), pc.add(data.column("iq_plain"), 1))
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"iq_x", "iq_plain", "iq_dep"}


class LinkSideConsumer(FeatureGroup):
    """Like ScalingConsumer (features read differing pm variants) but keeps the id column so it can be a Link side."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "ls_x":
            return {Feature.int64_of("pm", options={"unit": "x"})}
        return {Feature.int64_of("pm")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        for name in features.get_all_names():
            if name != "id":
                data = data.append_column(str(name), data.column("pm"))
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ls_x", "ls_plain"}


class LinkSideOther(DataCreatorFeatureGroup):
    """Second root joined to LinkSideConsumer on id."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ls_o"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"id": [3, 2, 1], "ls_o": [10, 20, 30]}


class LinkSideDownstream(FeatureGroup):
    """Reads one LinkSideConsumer feature plus the other root."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int64_of("ls_x"), Feature.int64_of("ls_o")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): pc.add(data.column("ls_x"), data.column("ls_o"))}


class SharedHeaderSide(FeatureGroup):
    """Intermediate group over one csv file, keyed by the column `header`."""

    side: ClassVar[str] = "base"
    header: ClassVar[str] = "id"
    path: ClassVar[str] = ""
    framework: ClassVar[type[ComputeFramework]] = PandasDataFrame

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {cls.framework}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {f"{cls.side}_k", f"{cls.side}_v"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(column, options={"CsvFG": self.path}) for column in (self.header, f"v{self.side}")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        columns = {f"{cls.side}_k": cls.header, f"{cls.side}_v": f"v{cls.side}"}
        if isinstance(data, pa.Table):
            for name, source in columns.items():
                data = data.append_column(name, data[source])
            return data
        return data.assign(**{name: data[source] for name, source in columns.items()})


class SharedHeaderSideA(SharedHeaderSide):
    side = "a"


class SharedHeaderSideB(SharedHeaderSide):
    side = "b"


class SharedHeaderSideC(SharedHeaderSide):
    side = "c"


class SharedHeaderConsumer(FeatureGroup):
    """Each member sums its reads, given as (column, csv path or None); records the members of every call."""

    reads: ClassVar[dict[str, list[tuple[str, str | None]]]] = {}
    calls: ClassVar[list[list[str]]] = []
    replaces: ClassVar[bool] = True

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PandasDataFrame}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(cls.reads)

    @classmethod
    def replaces_rows(cls) -> bool:
        return cls.replaces

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(column, options={"CsvFG": path} if path else {}) for column, path in self.reads[str(feature_name)]
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = sorted(str(name) for name in features.get_all_names())
        cls.calls.append(names)
        return pd.DataFrame({name: data[[column for column, _ in cls.reads[name]]].sum(axis=1) for name in names})


class SharedHeaderAllSidesConsumer(SharedHeaderConsumer):
    """A second consumer group whose one member reads all three sides."""

    reads: ClassVar[dict[str, list[tuple[str, str | None]]]] = {"q1": [("a_v", None), ("b_v", None), ("c_v", None)]}
    calls: ClassVar[list[list[str]]] = []


class SharedHeaderMiddle(SharedHeaderConsumer):
    """A middle group whose members read different sides; m3 reads all three."""

    reads: ClassVar[dict[str, list[tuple[str, str | None]]]] = {
        "m1": [("a_v", None), ("b_v", None)],
        "m2": [("a_v", None), ("c_v", None)],
        "m3": [("a_v", None), ("b_v", None), ("c_v", None)],
    }
    calls: ClassVar[list[list[str]]] = []


class SharedHeaderCopyX(SharedHeaderConsumer):
    """A row-replacing group over side a alone."""

    reads: ClassVar[dict[str, list[tuple[str, str | None]]]] = {"x_k": [("a_k", None)], "x_v": [("a_v", None)]}
    calls: ClassVar[list[list[str]]] = []


class SharedHeaderCopyZ(SharedHeaderConsumer):
    """A second row-replacing group over side a alone, with other values."""

    reads: ClassVar[dict[str, list[tuple[str, str | None]]]] = {
        "z_k": [("a_k", None)],
        "z_v": [("a_k", None), ("a_v", None)],
    }
    calls: ClassVar[list[list[str]]] = []


class SharedHeaderAppendingConsumer(SharedHeaderConsumer):
    """Appends its members to the input rows instead of replacing them."""

    replaces: ClassVar[bool] = False
    calls: ClassVar[list[list[str]]] = []

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = sorted(str(name) for name in features.get_all_names())
        cls.calls.append(names)
        return data.assign(**{name: data[[column for column, _ in cls.reads[name]]].sum(axis=1) for name in names})


class BesideSplitSourceA(DataCreatorFeatureGroup):
    """One side of BesideSplitConsumer."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"beside_a"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"beside_a": [1, 2, 3]}


class BesideSplitSourceB(DataCreatorFeatureGroup):
    """The other side of BesideSplitConsumer."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"beside_b"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"beside_b": [10, 20, 30]}


class BesideSplitConsumer(FeatureGroup):
    """beside_x and beside_y read one source each; beside_none declares no inputs."""

    calls: ClassVar[list[list[str]]] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"beside_x", "beside_y", "beside_none"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        source = {"beside_x": "beside_a", "beside_y": "beside_b"}.get(str(feature_name))
        return None if source is None else {Feature(source)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = sorted(str(name) for name in features.get_all_names())
        cls.calls.append(names)
        sources = {"beside_x": "beside_a", "beside_y": "beside_b"}
        rows = 3 if data is None else data.num_rows
        return pa.table({name: data[sources[name]] if name in sources else [7] * rows for name in names})


class OwnRootsReader(FeatureGroup):
    """own_d1 reads own_r1 and own_d2 reads own_r2; own_r1 and own_r2 declare no inputs."""

    calls: ClassVar[list[list[str]]] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"own_r1", "own_r2", "own_d1", "own_d2"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        source = {"own_d1": "own_r1", "own_d2": "own_r2"}.get(str(feature_name))
        return None if source is None else {Feature(source)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = sorted(str(name) for name in features.get_all_names())
        cls.calls.append(names)
        if data is None:
            return pa.table({name: {"own_r1": [1, 2, 3], "own_r2": [10, 20, 30]}[name] for name in names})
        for name in names:
            data = data.append_column(name, pc.add(data[name.replace("_d", "_r")], 1))
        return data


# b lists its keys in another order, so a positional join shows in the values.
# c has a key the others lack; a left join drops it.
SHARED_HEADER_ROWS = {"a": {1: 1, 2: 2}, "b": {2: 12, 1: 11}, "c": {1: 21, 2: 22, 3: 23}}


def _shared_header_sides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, distinct: bool, arrow: str = ""
) -> dict[str, type[SharedHeaderSide]]:
    """Write one csv per side, keyed by `id` or, if distinct, by a header of its own."""
    classes: list[type[SharedHeaderSide]] = [SharedHeaderSideA, SharedHeaderSideB, SharedHeaderSideC]
    sides = {side.side: side for side in classes}
    for name, side in sides.items():
        path = tmp_path / f"{name}.csv"
        header = f"id{name}" if distinct else "id"
        write_csv(path, {header: list(SHARED_HEADER_ROWS[name]), f"v{name}": list(SHARED_HEADER_ROWS[name].values())})
        monkeypatch.setattr(side, "path", str(path))
        monkeypatch.setattr(side, "header", header)
        if name in arrow:
            monkeypatch.setattr(side, "framework", PyArrowTable)
    return sides


def _shared_header_setup(
    sides: dict[str, type[SharedHeaderSide]],
    links: list[str],
    *consumers: type[SharedHeaderConsumer],
    link: Callable[[JoinSpec, JoinSpec], Link] = Link.left,
) -> dict[str, Any]:
    """Keyword arguments for prepare or run_all, with one link per named pair of sides."""
    return {
        "compute_frameworks": [PandasDataFrame, PyArrowTable],
        "links": {link(JoinSpec(sides[x], f"{x}_k"), JoinSpec(sides[y], f"{y}_k")) for x, y in map(tuple, links)},
        "data_access_collection": DataAccessCollection(files={side.path for side in sides.values()}),
        "plugin_collector": PluginCollector.enabled_feature_groups({*sides.values(), *consumers, CsvFG}),
    }


def _sorted_values(results: list[Any]) -> dict[str, list[int]]:
    return {name: sorted(frame[name].tolist()) for frame in results for name in frame.columns}


class TestMissingLinksError:
    """Test suite for missing Links validation"""

    def test_distinct_names_with_differing_data_types_run_as_one_step(self) -> None:
        results = mloda.run_all(
            features=[Feature.int32_of("DtypeCombiner")],
            links=set(),
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({SplitSourceDtype, DtypeCombiner}),
        )

        values = [table.column("DtypeCombiner").to_pylist() for table in results]
        assert values == [[110, 220, 330]]

    def test_data_type_split_raises_at_plan_time_when_merge_is_skipped(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            mloda.prepare(
                features=[Feature.int32_of("DtypeCombiner")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups({SplitSourceDtypeArtifact, DtypeCombiner}),
            )

        error_message = str(exc_info.value)
        assert "DtypeCombiner" in error_message
        assert "SplitSourceDtype" in error_message
        assert "missing Links" in error_message
        assert "separate steps" in error_message
        assert "Link.inner_on(SplitSourceDtypeArtifact, SplitSourceDtypeArtifact)" not in error_message
        # Discriminators match options only, so they cannot resolve a data-type split.
        assert "left_discriminator" not in error_message
        assert "data type" in error_message

    def test_option_split_hint_silent_when_spanned_buckets_differ_only_by_data_type(self) -> None:
        """DtypeCombiner's spanned buckets differ only by data type; the unrelated 'unit' split must not be blamed."""
        with pytest.raises(Exception) as exc_info:
            mloda.run_all(
                features=[Feature.int32_of("DtypeCombiner"), Feature.int32_of("DtypeOptionSibling")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {SplitSourceDtypeArtifact, DtypeCombiner, DtypeOptionSibling}
                ),
            )

        error_message = str(exc_info.value)
        assert "differing option" not in error_message.lower()
        assert "unlinked sources (missing Links)" in error_message

    def test_direct_option_split_raises_at_plan_time(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            mloda.prepare(
                features=[Feature.int32_of("DirectSplitConsumer")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups({SplitMetricSource, DirectSplitConsumer}),
            )

        error_message = str(exc_info.value)
        assert "DirectSplitConsumer" in error_message
        assert "unit" in error_message
        assert "left_discriminator" in error_message
        # The example must pass discriminators to Link.inner, not inside JoinSpec.
        assert '"shared_column", left_discriminator' not in error_message
        assert "left_discriminator={" in error_message
        assert "right_discriminator={" in error_message

    def test_non_root_split_raises_at_plan_time(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            mloda.prepare(
                features=[Feature.int32_of("NonRootSplitConsumer")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {SplitMetricSource, NonRootMetricRelay, NonRootSplitConsumer}
                ),
            )

        error_message = str(exc_info.value)
        assert "NonRootSplitConsumer" in error_message
        assert "NonRootMetricRelay" in error_message
        assert "missing Links" in error_message

    def test_linked_direct_split_still_runs(self) -> None:
        link = Link.inner(
            JoinSpec(LinkedSplitSource, "id"),
            JoinSpec(LinkedSplitSource, "id"),
            left_discriminator={"unit": "x"},
            right_discriminator={"unit": "y"},
        )

        results = mloda.run_all(
            features=[Feature.int32_of("LinkedDirectConsumer")],
            links={link},
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({LinkedSplitSource, LinkedDirectConsumer}),
        )

        values = [table.column("LinkedDirectConsumer").to_pylist() for table in results]
        assert values == [[110, 220, 330]]

    def test_missing_links_raises_helpful_error(self) -> None:
        """
        Test that a helpful error is raised when a feature has multiple dependencies
        but no Links are provided.

        Expected Error Location: At plan time (mloda.prepare)
        Expected Error Type: Exception (wraps ValueError)
        Expected Error Content:
            - Mentions "Links" or "multiple dependencies"
            - Lists the feature name (MultiDependencyFeature)
            - Provides example code with Link.inner() and JoinSpec
            - Shows Link.inner_on() for feature groups without index_columns()
            - Lists available join types
        """
        with pytest.raises(Exception) as exc_info:
            mloda.run_all(
                features=[Feature.int32_of("MultiDependencyFeature")],
                links=set(),  # EMPTY - this should trigger the error
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {RootFeatureA, RootFeatureB, MultiDependencyFeature}
                ),
            )

        error_message = str(exc_info.value)

        # Verify error message contains helpful information
        assert "MultiDependencyFeature" in error_message, "Error should mention the feature with missing Links"

        # Check for guidance keywords
        assert any(keyword in error_message.lower() for keyword in ["link", "multiple", "dependencies"]), (
            "Error should mention Links or dependencies"
        )

        # Check for example code
        assert "Link.inner" in error_message, "Error should show Link.inner() example"
        assert "JoinSpec" in error_message, "Error should show JoinSpec usage"

        # Check for join type documentation
        assert any(join_type in error_message for join_type in ["inner", "left", "right", "outer"]), (
            "Error should list available join types"
        )

    def test_missing_links_error_has_no_option_split_hint_when_no_split_occurred(self) -> None:
        """Regression pin: without an option-split root, the error must not carry the new hint."""
        with pytest.raises(Exception) as exc_info:
            mloda.run_all(
                features=[Feature.int32_of("MultiDependencyFeature")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {RootFeatureA, RootFeatureB, MultiDependencyFeature}
                ),
            )

        error_message = str(exc_info.value)
        assert "differing option" not in error_message.lower(), (
            "Error should not mention a differing-option split when the root feature groups never split by options"
        )

    def test_missing_links_error_hints_option_split_when_root_splits_by_options(self) -> None:
        """When a downstream step's ancestors span two option buckets of one root feature group,
        the error must name that root and the differing option key."""
        with pytest.raises(Exception) as exc_info:
            mloda.run_all(
                features=[Feature.int32_of("MetricCombiner")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {SplitMetricSource, MetricConverter, MetricCombiner}
                ),
            )

        error_message = str(exc_info.value)

        assert "differing option" in error_message.lower(), "Error should mention the differing-option split hint"
        assert "SplitMetricSource" in error_message, (
            "Error should name the feature group whose option-based split caused the mismatch"
        )
        assert "unit" in error_message, "Error should name the differing option key that caused the split"

    def test_option_split_hint_only_names_keys_differing_across_the_spanned_buckets(self) -> None:
        """Bug 1: SplitMetricSource has three buckets ({unit: 'x'}, {}, {unit: 'x', scale: 2}), but
        MetricCombiner's ancestors only span the first two. The hint must name only 'unit', the key
        that actually differs between those two buckets, not 'scale', which only differs because of
        the unrelated third bucket."""
        with pytest.raises(Exception) as exc_info:
            mloda.run_all(
                features=[Feature.int32_of("MetricCombiner"), Feature.int32_of("MetricConverterScale")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {SplitMetricSource, MetricConverter, MetricConverterScale, MetricCombiner}
                ),
            )

        error_message = str(exc_info.value)

        assert "unit" in error_message, "Error should still name 'unit', which differs across the spanned buckets"
        assert "scale" not in error_message, (
            "Error should not name 'scale': it only differs in an unrelated third bucket MetricCombiner never spans"
        )

    def test_unrelated_option_bucket_does_not_block_merged_data_type_step(self) -> None:
        results = mloda.run_all(
            features=[Feature.int32_of("DtypeCombiner"), Feature.int32_of("DtypeOptionSibling")],
            links=set(),
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {SplitSourceDtype, DtypeCombiner, DtypeOptionSibling}
            ),
        )

        by_name = {name: table.column(name).to_pylist() for table in results for name in table.column_names}
        assert by_name["DtypeCombiner"] == [110, 220, 330]
        assert by_name["DtypeOptionSibling"] == [10, 20, 30]

    def test_key_error_names_the_undeclared_column_read_despite_a_harmless_intermediate_split(self) -> None:
        """Bug 2: X5Intermediate (non-root) splits into two option buckets, but that split causes no
        actual problem since the option is never forwarded (both buckets compute identical data and
        merge without a Link). The real failure is an unrelated typo'd column access. The error must
        not blame X5Intermediate's harmless split."""
        with pytest.raises(Exception) as exc_info:
            mloda.run_all(
                features=[Feature.int32_of("Z5UnrelatedTypo")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups({R5Root, X5Intermediate, Z5UnrelatedTypo}),
            )

        error_message = str(exc_info.value)

        assert "differing option" not in error_message.lower(), (
            "X5Intermediate's harmless option split (never forwarded, buckets compute identical "
            "data) must not be blamed for the unrelated typo'd column access"
        )
        assert "Z5UnrelatedTypo" in error_message
        assert "column_that_does_not_exist" in error_message
        assert "input_features" in error_message
        assert "missing Links" not in error_message

    def test_key_error_names_the_undeclared_column_read_despite_an_already_linked_split(self) -> None:
        """Bug 3: LinkedSplitSource splits into two option buckets, but the user already added a
        Link that resolves the split (the run succeeds for that part). The real failure is an
        unrelated typo'd column access. The error must not claim the already-linked split is the
        likely cause."""
        link = Link.inner(
            JoinSpec(LinkedSplitSource, "id"),
            JoinSpec(LinkedSplitSource, "id"),
            left_discriminator={"unit": "x"},
            right_discriminator={"unit": "y"},
        )

        with pytest.raises(Exception) as exc_info:
            mloda.run_all(
                features=[Feature.int32_of("LinkedCombiner")],
                links={link},
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {LinkedSplitSource, LinkedConverter, LinkedCombiner}
                ),
            )

        error_message = str(exc_info.value)

        assert "differing option" not in error_message.lower(), (
            "The split of LinkedSplitSource is already resolved by an explicit Link; it must not be "
            "named as the likely cause of the unrelated typo'd column access"
        )
        assert "LinkedCombiner" in error_message
        assert "column_that_does_not_exist" in error_message
        assert "input_features" in error_message
        assert "missing Links" not in error_message

    def test_option_split_hint_does_not_crash_on_non_str_option_key(self) -> None:
        """Bug 4: MixedKeySource splits by an int option key (1) and a str option key ('unit'). The
        diagnostic must not let a TypeError from sorting mixed-type keys mask the intended, helpful
        ValueError."""
        with pytest.raises(ValueError) as exc_info:
            mloda.run_all(
                features=[Feature.int32_of("CombMixedKeys")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {MixedKeySource, ConvIntKey, ConvStrKey, CombMixedKeys}
                ),
            )

        assert "CombMixedKeys" in str(exc_info.value)

    @pytest.mark.parametrize(
        "consumer, source, fragments",
        [
            (SameNameOptionConsumer, SplitMetricSource, ["metric_a", "unit"]),
            (SameNameDtypeConsumer, SplitSourceDtype, ["d_a", "INT32", "INT64"]),
        ],
    )
    def test_same_name_variants_read_by_one_consumer_raise_at_plan_time(
        self, consumer: type[FeatureGroup], source: type[FeatureGroup], fragments: list[str]
    ) -> None:
        with pytest.raises(ValueError) as exc_info:
            mloda.prepare(
                features=[Feature.int32_of(consumer.get_class_name())],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups({source, consumer}),
            )

        error_message = str(exc_info.value)
        for fragment in [consumer.get_class_name(), source.get_class_name(), *fragments]:
            assert fragment in error_message
        assert "Link.inner" not in error_message
        assert "missing Links" not in error_message

    def test_different_consumer_features_read_their_own_source_variant(self) -> None:
        results = mloda.run_all(
            features=[Feature.int64_of("cons_x"), Feature.int64_of("cons_plain")],
            links=set(),
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({ScalingSource, ScalingConsumer}),
        )

        by_name = {name: table.column(name).to_pylist() for table in results for name in table.column_names}
        assert by_name["cons_x"] == [1000, 2000, 3000]
        assert by_name["cons_plain"] == [1, 2, 3]

    def test_consumer_features_reading_differing_variants_plan_as_separate_steps(self) -> None:
        session = mloda.prepare(
            features=[Feature.int64_of("cons_x"), Feature.int64_of("cons_plain")],
            links=set(),
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({ScalingSource, ScalingConsumer}),
        )

        assert session.engine is not None
        plan = session.engine.execution_planner.execution_plan
        consumer_steps = [
            step for step in plan if isinstance(step, FeatureGroupStep) and step.feature_group is ScalingConsumer
        ]
        assert len(consumer_steps) == 2

    def test_downstream_reading_both_consumer_features_raises_at_plan_time(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            mloda.prepare(
                features=[Feature.int64_of("ScalingDownstream")],
                links=set(),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {ScalingSource, ScalingConsumer, ScalingDownstream}
                ),
            )

        assert "ScalingConsumer" in str(exc_info.value)
        assert "differing variants" in str(exc_info.value)

    def test_consumer_member_reading_a_sibling_member_of_a_split_consumer_runs(self) -> None:
        results = mloda.run_all(
            features=[Feature.int64_of("iq_x"), Feature.int64_of("iq_plain"), Feature.int64_of("iq_dep")],
            links=set(),
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({ScalingSource, IntraDepConsumer}),
        )

        by_name = {name: table.column(name).to_pylist() for table in results for name in table.column_names}
        assert by_name["iq_x"] == [1000, 2000, 3000]
        assert by_name["iq_plain"] == [1, 2, 3]
        assert by_name["iq_dep"] == [2, 3, 4]

    @pytest.mark.parametrize("reader", ["a_ver_reader", "z_ver_reader"], ids=["reader_packed_first", "packed_last"])
    def test_member_reading_another_version_of_a_member_runs_in_its_own_call(
        self, monkeypatch: pytest.MonkeyPatch, reader: str
    ) -> None:
        monkeypatch.setattr(VersionedReader, "calls", [])

        results = mloda.run_all(
            [reader, "ver_value"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups({SplitMetricSource, VersionedReader}),
        )

        values = {name: frame[name].tolist() for frame in results for name in frame.columns}
        assert values == {reader: [100, 200, 300], "ver_value": [10, 20, 30]}
        # The version read is one call, the two requested features are one each.
        assert sorted(VersionedReader.calls) == sorted([["ver_value"], ["ver_value"], [reader]])

    @pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
    def test_groups_reading_each_other_still_plan(self, reverse: bool) -> None:
        names = list(_CYCLE_INPUTS)

        results = mloda.run_all(
            [Feature(name) for name in (names[::-1] if reverse else names)],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({R5Root, CycleGroupG, CycleGroupH}),
        )

        values = {name: table[name].to_pylist() for table in results for name in table.column_names}
        assert values == {"cycle_x1": [2, 3, 4], "cycle_y": [3, 4, 5], "cycle_x2": [4, 5, 6]}

    def test_split_consumer_that_is_a_link_side_computes(self) -> None:
        link = Link.inner(JoinSpec(LinkSideConsumer, "id"), JoinSpec(LinkSideOther, "id"))

        results = mloda.run_all(
            [Feature.int64_of("LinkSideDownstream"), Feature.int64_of("ls_x"), Feature.int64_of("ls_plain")],
            links={link},
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {ScalingSource, LinkSideConsumer, LinkSideOther, LinkSideDownstream}
            ),
        )

        by_name = {name: sorted(table[name].to_pylist()) for table in results for name in table.column_names}
        # ls_o reaches ids 1, 2, 3 as 30, 20, 10.
        assert by_name["LinkSideDownstream"] == [1030, 2020, 3010]
        assert by_name["ls_x"] == [1000, 2000, 3000]
        assert by_name["ls_plain"] == [1, 2, 3]

    def test_merged_data_type_groups_still_split_by_source(self) -> None:
        features = [Feature.int32_of("cons_x"), Feature.int64_of("cons_plain")]
        plugins = PluginCollector.enabled_feature_groups({ScalingSource, ScalingConsumer})

        session = mloda.prepare(
            features=features, links=set(), compute_frameworks=[PyArrowTable], plugin_collector=plugins
        )
        assert session.engine is not None
        plan = session.engine.execution_planner.execution_plan
        consumer_steps = [
            step for step in plan if isinstance(step, FeatureGroupStep) and step.feature_group is ScalingConsumer
        ]
        assert len(consumer_steps) == 2

        results = mloda.run_all(
            features=[Feature.int32_of("cons_x"), Feature.int64_of("cons_plain")],
            links=set(),
            compute_frameworks=[PyArrowTable],
            plugin_collector=plugins,
        )
        by_name = {name: table.column(name).to_pylist() for table in results for name in table.column_names}
        assert by_name["cons_x"] == [1000, 2000, 3000]
        assert by_name["cons_plain"] == [1, 2, 3]

    @pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
    @pytest.mark.parametrize(
        "members, links, arrow, distinct, calls",
        [
            pytest.param(["ab", "ab"], ["ab"], "", False, [["p1", "p2"]], id="equal"),
            pytest.param(["ab", "b"], ["ab"], "", False, [["p1"], ["p2"]], id="subset"),
            pytest.param(["ab", "a", "b"], ["ab"], "", False, [["p1"], ["p2"], ["p3"]], id="both_single_sides"),
            pytest.param(["a", "b"], [], "", False, [["p1"], ["p2"]], id="disjoint"),
            pytest.param(["ab", "bc", "ac"], ["ab", "bc", "ac"], "", False, [["p1"], ["p2"], ["p3"]], id="triangle"),
            pytest.param(["bc", "abc"], ["ab", "bc"], "", False, [["p1"], ["p2"]], id="nested_chain"),
            pytest.param(["bc", "abc"], ["ab", "bc"], "", True, [["p1"], ["p2"]], id="nested_chain_distinct_headers"),
            pytest.param(["ab", "bc"], ["ab", "bc"], "", False, [["p1"], ["p2"]], id="chain"),
            pytest.param(["ab", "p1", "ab"], ["ab"], "", False, [["p1", "p3"], ["p2"]], id="sibling_read"),
            pytest.param(["ab", "a"], ["ab"], "a", False, [["p1"], ["p2"]], id="arrow_joined_side"),
            pytest.param(
                ["ab", "c", "abc"], ["ab", "bc"], "c", False, [["p1"], ["p2"], ["p3"]], id="arrow_unjoined_side"
            ),
            pytest.param(
                ["a", "b", "c", "ab", "bc", "ac"],
                ["ab", "bc", "ac"],
                "",
                False,
                [["p1"], ["p2"], ["p3"], ["p4"], ["p5"], ["p6"]],
                id="every_side_and_pair",
            ),
            pytest.param(["ab", "bc"], ["ab", "bc"], "", True, [["p1"], ["p2"]], id="distinct_chain"),
            pytest.param(["ab", "ac"], ["ab", "ac"], "", True, [["p1"], ["p2"]], id="distinct_star"),
            pytest.param(["a", "b"], ["ab"], "", True, [["p1"], ["p2"]], id="distinct_disjoint"),
            pytest.param(
                ["ab", "bc", "b"],
                ["ab", "bc"],
                "",
                True,
                [["p1"], ["p2"], ["p3"]],
                id="distinct_covered_columns_run_apart",
            ),
            pytest.param(
                ["ab", "abc"], ["ab", "bc"], "", True, [["p1"], ["p2"]], id="distinct_subset_of_one_column_runs_apart"
            ),
        ],
    )
    def test_consumer_of_joined_csv_groups(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        members: list[str],
        links: list[str],
        arrow: str,
        distinct: bool,
        calls: list[list[str]],
        reverse: bool,
    ) -> None:
        sides = _shared_header_sides(tmp_path, monkeypatch, distinct, arrow)
        # A member given as "p1" reads that sibling member.
        reads = {
            f"p{i}": [("p1", None)] if member == "p1" else [(f"{name}_v", None) for name in member]
            for i, member in enumerate(members, 1)
        }
        monkeypatch.setattr(SharedHeaderConsumer, "reads", reads)
        monkeypatch.setattr(SharedHeaderConsumer, "calls", [])
        setup = _shared_header_setup(sides, links, SharedHeaderConsumer)

        results = mloda.run_all(list(reads)[::-1] if reverse else list(reads), **setup)

        assert sorted(SharedHeaderConsumer.calls) == calls
        assert len(results) == len(calls)
        summed = {f"p{i}": members[0] if member == "p1" else member for i, member in enumerate(members, 1)}
        # Left links keep the keys of the leftmost side a member reads, as if it were requested alone.
        expected = {
            member: sorted(
                sum(SHARED_HEADER_ROWS[side][key] for side in sides) for key in SHARED_HEADER_ROWS[min(sides)]
            )
            for member, sides in summed.items()
        }
        assert _sorted_values(results) == expected

    def test_split_consumer_beside_a_consumer_of_all_sides_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sides = _shared_header_sides(tmp_path, monkeypatch, distinct=True)
        reads: dict[str, list[tuple[str, str | None]]] = {"p1": [("a_v", None)], "p2": [("b_v", None), ("c_v", None)]}
        monkeypatch.setattr(SharedHeaderConsumer, "reads", reads)
        monkeypatch.setattr(SharedHeaderConsumer, "calls", [])
        monkeypatch.setattr(SharedHeaderAllSidesConsumer, "calls", [])
        setup = _shared_header_setup(sides, ["ab", "bc"], SharedHeaderConsumer, SharedHeaderAllSidesConsumer)

        results = mloda.run_all(["p1", "p2", "q1"], **setup)

        assert sorted(SharedHeaderConsumer.calls) == [["p1"], ["p2"]]
        assert SharedHeaderAllSidesConsumer.calls == [["q1"]]
        assert _sorted_values(results) == {"p1": [1, 2], "p2": [32, 34], "q1": [33, 36]}

    @pytest.mark.parametrize(
        "members, links, unlinked",
        [
            pytest.param(["bc", "abc"], ["ab", "ac"], [SharedHeaderSideB, SharedHeaderSideC], id="b_and_c"),
            pytest.param(["ac", "abc"], ["ab", "bc"], [SharedHeaderSideA, SharedHeaderSideC], id="a_and_c"),
        ],
    )
    def test_consumer_column_reading_unlinked_sides_raises_at_plan_time(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        members: list[str],
        links: list[str],
        unlinked: list[type[SharedHeaderSide]],
    ) -> None:
        sides = _shared_header_sides(tmp_path, monkeypatch, distinct=False)
        reads = {f"p{i}": [(f"{name}_v", None) for name in member] for i, member in enumerate(members, 1)}
        monkeypatch.setattr(SharedHeaderConsumer, "reads", reads)

        with pytest.raises(ValueError) as exc_info:
            mloda.prepare(list(reads), **_shared_header_setup(sides, links, SharedHeaderConsumer))

        error_message = str(exc_info.value)
        for fragment in ["SharedHeaderConsumer", "missing Links", *(side.get_class_name() for side in unlinked)]:
            assert fragment in error_message
        assert "Internal error" not in error_message

    def test_columns_of_one_middle_group_with_other_sources_run_apart(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sides = _shared_header_sides(tmp_path, monkeypatch, distinct=True)
        reads: dict[str, list[tuple[str, str | None]]] = {"p1": [("m1", None)], "p2": [("m2", None)]}
        monkeypatch.setattr(SharedHeaderConsumer, "reads", reads)
        monkeypatch.setattr(SharedHeaderConsumer, "calls", [])
        monkeypatch.setattr(SharedHeaderMiddle, "calls", [])
        setup = _shared_header_setup(sides, ["ab", "ac"], SharedHeaderConsumer, SharedHeaderMiddle)

        # m1, m2 and m3 each read other sides, so neither the middle nor the outer group shares a call.
        results = mloda.run_all(["p1", "p2", "m3"], **setup)

        assert sorted(SharedHeaderMiddle.calls) == [["m1"], ["m2"], ["m3"]]
        assert sorted(SharedHeaderConsumer.calls) == [["p1"], ["p2"]]
        assert _sorted_values(results) == {"p1": [12, 14], "p2": [22, 24], "m3": [33, 36]}

    def test_two_replacing_groups_over_one_source_are_two_sources(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sides = _shared_header_sides(tmp_path, monkeypatch, distinct=True)
        reads: dict[str, list[tuple[str, str | None]]] = {
            "p1": [("x_v", None), ("z_v", None)],
            "p2": [("x_v", None), ("b_v", None)],
        }
        monkeypatch.setattr(SharedHeaderConsumer, "reads", reads)
        for group in (SharedHeaderConsumer, SharedHeaderCopyX, SharedHeaderCopyZ):
            monkeypatch.setattr(group, "calls", [])
        setup = _shared_header_setup(sides, [], SharedHeaderConsumer, SharedHeaderCopyX, SharedHeaderCopyZ)
        setup["links"] = {
            Link.left(JoinSpec(SharedHeaderCopyX, "x_k"), JoinSpec(SharedHeaderCopyZ, "z_k")),
            Link.left(JoinSpec(SharedHeaderCopyX, "x_k"), JoinSpec(sides["b"], "b_k")),
        }

        results = mloda.run_all(list(reads), **setup)

        assert sorted(SharedHeaderConsumer.calls) == [["p1"], ["p2"]]
        assert _sorted_values(results) == {"p1": [3, 6], "p2": [12, 14]}

    def test_consumer_of_appended_csv_groups_splits_by_side(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sides = _shared_header_sides(tmp_path, monkeypatch, distinct=True)
        reads: dict[str, list[tuple[str, str | None]]] = {"p1": [("a_v", None)], "p2": [("b_v", None)]}
        monkeypatch.setattr(SharedHeaderConsumer, "reads", reads)
        monkeypatch.setattr(SharedHeaderConsumer, "calls", [])
        setup = _shared_header_setup(sides, ["ab"], SharedHeaderConsumer, link=Link.append)

        results = mloda.run_all(list(reads), **setup)

        assert sorted(SharedHeaderConsumer.calls) == [["p1"], ["p2"]]
        assert _sorted_values(results) == {"p1": [1, 2], "p2": [11, 12]}

    @pytest.mark.parametrize(
        "members, values",
        [
            # The column reading a sibling also reads side a, so its reads overlap another column's joins.
            pytest.param(
                [["a_v", "b_v"], ["b_v", "c_v"], ["p1", "a_v"]],
                [[12, 14], [32, 34], [13, 16]],
                id="sibling_reader_sorts_last",
            ),
            pytest.param(
                [["p2", "a_v"], ["a_v", "b_v"], ["b_v", "c_v"]],
                [[13, 16], [12, 14], [32, 34]],
                id="sibling_reader_sorts_first",
            ),
        ],
    )
    def test_appending_consumer_of_joined_csv_groups(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, members: list[list[str]], values: list[list[int]]
    ) -> None:
        sides = _shared_header_sides(tmp_path, monkeypatch, distinct=True)
        reads: dict[str, list[tuple[str, str | None]]] = {
            f"p{i}": [(column, None) for column in member] for i, member in enumerate(members, 1)
        }
        monkeypatch.setattr(SharedHeaderAppendingConsumer, "reads", reads)
        monkeypatch.setattr(SharedHeaderAppendingConsumer, "calls", [])
        setup = _shared_header_setup(sides, ["ab", "bc"], SharedHeaderAppendingConsumer)

        results = mloda.run_all(list(reads), **setup)

        assert sorted(SharedHeaderAppendingConsumer.calls) == [["p1"], ["p2"], ["p3"]]
        assert _sorted_values(results) == dict(zip(reads, values))

    @pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
    @pytest.mark.parametrize("distinct", [False, True], ids=["shared_header", "distinct_headers"])
    @pytest.mark.parametrize(
        "members, links",
        [
            pytest.param(["bc", "abc"], ["ab", "ac"], id="nested_without_their_link"),
            pytest.param(["ac", "abc"], ["ab", "bc"], id="ends_without_their_link"),
        ],
    )
    def test_consumer_member_without_its_own_link_is_refused_by_name(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        members: list[str],
        links: list[str],
        distinct: bool,
        reverse: bool,
    ) -> None:
        sides = _shared_header_sides(tmp_path, monkeypatch, distinct)
        reads = {f"p{i}": [(f"{name}_v", None) for name in member] for i, member in enumerate(members, 1)}
        monkeypatch.setattr(SharedHeaderConsumer, "reads", reads)
        monkeypatch.setattr(SharedHeaderConsumer, "calls", [])
        setup = _shared_header_setup(sides, links, SharedHeaderConsumer)

        with pytest.raises(ValueError, match="SharedHeaderConsumer"):
            mloda.run_all(list(reads)[::-1] if reverse else list(reads), **setup)

        assert SharedHeaderConsumer.calls == []

    @pytest.mark.parametrize(
        "reads, joins_sides, column",
        [
            pytest.param(
                {"p1": [("wa", "a"), ("wb", "b")], "p2": [("v", "a")], "p3": [("v", "b")]},
                False,
                "v",
                id="one_column_of_two_files",
            ),
            # p1's raw read of vb is also what b_v is computed from.
            pytest.param(
                {"p1": [("vb", "b"), ("b_v", None)], "p2": [("a_v", None), ("b_v", None)]},
                True,
                "vb",
                id="raw_read_below_another_input",
            ),
        ],
    )
    def test_consumer_reading_files_directly_raises_at_plan_time(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        reads: dict[str, list[tuple[str, str | None]]],
        joins_sides: bool,
        column: str,
    ) -> None:
        paths = {"a": str(tmp_path / "a.csv"), "b": str(tmp_path / "b.csv")}
        write_csv(Path(paths["a"]), {"id": [1, 2], "v": [1, 2], "wa": [1, 2], "va": [1, 2]})
        write_csv(Path(paths["b"]), {"id": [1, 2], "v": [11, 12], "wb": [11, 12], "vb": [11, 12]})
        monkeypatch.setattr(SharedHeaderSideA, "path", paths["a"])
        monkeypatch.setattr(SharedHeaderSideB, "path", paths["b"])
        resolved = {
            name: [(column, paths[file] if file else None) for column, file in columns]
            for name, columns in reads.items()
        }
        monkeypatch.setattr(SharedHeaderConsumer, "reads", resolved)
        # A row-replacing consumer would be rejected for that alone, whatever the split does.
        monkeypatch.setattr(SharedHeaderConsumer, "replaces", False)
        if joins_sides:
            link = Link.left(JoinSpec(SharedHeaderSideA, "a_k"), JoinSpec(SharedHeaderSideB, "b_k"))
        else:
            link = Link.inner(
                JoinSpec(CsvFG, "id"),
                JoinSpec(CsvFG, "id"),
                left_discriminator={"CsvFG": paths["a"]},
                right_discriminator={"CsvFG": paths["b"]},
            )
        groups = {SharedHeaderSideA, SharedHeaderSideB, SharedHeaderConsumer, CsvFG}

        with pytest.raises(ValueError) as exc_info:
            mloda.prepare(
                list(resolved),
                compute_frameworks=[PandasDataFrame],
                links={link},
                data_access_collection=DataAccessCollection(files=set(paths.values())),
                plugin_collector=PluginCollector.enabled_feature_groups(groups),
            )

        message = str(exc_info.value)
        for fragment in ["SharedHeaderConsumer", "CsvFG", "read each file through its own feature group"]:
            assert fragment in message
        assert re.search(rf"\b{column}\b", message)

    def test_row_replacing_consumer_reading_one_column_of_two_files_runs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        paths = {"a": str(tmp_path / "a.csv"), "b": str(tmp_path / "b.csv")}
        write_csv(Path(paths["a"]), {"id": [1, 2], "v": [1, 2], "wa": [1, 2]})
        write_csv(Path(paths["b"]), {"id": [1, 2], "v": [11, 12], "wb": [11, 12]})
        reads: dict[str, list[tuple[str, str | None]]] = {
            "p1": [("wa", paths["a"]), ("wb", paths["b"])],
            "p2": [("v", paths["a"])],
            "p3": [("v", paths["b"])],
        }
        monkeypatch.setattr(SharedHeaderConsumer, "reads", reads)
        monkeypatch.setattr(SharedHeaderConsumer, "calls", [])
        link = Link.inner(
            JoinSpec(CsvFG, "id"),
            JoinSpec(CsvFG, "id"),
            left_discriminator={"CsvFG": paths["a"]},
            right_discriminator={"CsvFG": paths["b"]},
        )

        results = mloda.run_all(
            list(reads),
            compute_frameworks=[PandasDataFrame],
            links={link},
            data_access_collection=DataAccessCollection(files=set(paths.values())),
            plugin_collector=PluginCollector.enabled_feature_groups({SharedHeaderConsumer, CsvFG}),
        )

        values = {name: sorted(frame[name].tolist()) for frame in results for name in frame.columns}
        assert values == {"p1": [12, 14], "p2": [1, 2], "p3": [11, 12]}

    @pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
    def test_consumer_reading_joined_sides_and_another_raw_column_of_one_file_keeps_all_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
    ) -> None:
        paths = {"a": str(tmp_path / "a.csv"), "b": str(tmp_path / "b.csv")}
        write_csv(Path(paths["a"]), {"id": [1, 2], "va": [1, 2]})
        # b has a row the join with a drops; reading wb alone keeps it.
        write_csv(Path(paths["b"]), {"id": [1, 2, 3], "vb": [11, 12, 13], "wb": [21, 22, 23]})
        monkeypatch.setattr(SharedHeaderSideA, "path", paths["a"])
        monkeypatch.setattr(SharedHeaderSideB, "path", paths["b"])
        reads: dict[str, list[tuple[str, str | None]]] = {
            "p1": [("a_v", None), ("b_v", None)],
            "p2": [("wb", paths["b"])],
        }
        monkeypatch.setattr(SharedHeaderConsumer, "reads", reads)
        monkeypatch.setattr(SharedHeaderConsumer, "replaces", False)

        def calculate(cls: type[SharedHeaderConsumer], data: Any, features: FeatureSet) -> Any:
            names = [str(name) for name in features.get_all_names()]
            return data.assign(**{name: data[[column for column, _ in cls.reads[name]]].sum(axis=1) for name in names})

        monkeypatch.setattr(SharedHeaderConsumer, "calculate_feature", classmethod(calculate))

        results = mloda.run_all(
            list(reads)[::-1] if reverse else list(reads),
            compute_frameworks=[PandasDataFrame],
            links={Link.left(JoinSpec(SharedHeaderSideA, "a_k"), JoinSpec(SharedHeaderSideB, "b_k"))},
            data_access_collection=DataAccessCollection(files=set(paths.values())),
            plugin_collector=PluginCollector.enabled_feature_groups(
                {SharedHeaderSideA, SharedHeaderSideB, SharedHeaderConsumer, CsvFG}
            ),
        )

        values = {name: sorted(frame[name].tolist()) for frame in results for name in reads if name in frame.columns}
        assert values == {"p1": [12, 14], "p2": [21, 22, 23]}

    def test_members_without_inputs_are_one_source_for_their_siblings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(OwnRootsReader, "calls", [])

        results = mloda.run_all(
            ["own_d1", "own_d2"],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({OwnRootsReader}),
        )

        values = {name: table[name].to_pylist() for table in results for name in table.column_names}
        assert values == {"own_d1": [2, 3, 4], "own_d2": [11, 21, 31]}
        assert OwnRootsReader.calls == [["own_r1", "own_r2"], ["own_d1", "own_d2"]]

    @pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
    def test_feature_without_inputs_next_to_a_split_runs_once(
        self, monkeypatch: pytest.MonkeyPatch, reverse: bool
    ) -> None:
        monkeypatch.setattr(BesideSplitConsumer, "calls", [])
        requests: list[Feature | str] = ["beside_x", "beside_y", "beside_none"]

        results = mloda.run_all(
            requests[::-1] if reverse else requests,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {BesideSplitSourceA, BesideSplitSourceB, BesideSplitConsumer}
            ),
        )

        values = {name: table[name].to_pylist() for table in results for name in table.column_names}
        assert values == {"beside_x": [1, 2, 3], "beside_y": [10, 20, 30], "beside_none": [7, 7, 7]}
        calls = BesideSplitConsumer.calls
        assert len(calls) == 2
        assert sum(call.count("beside_none") for call in calls) == 1
