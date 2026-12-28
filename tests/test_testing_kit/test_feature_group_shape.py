"""check_feature_group_shape: a conforming FeatureGroup passes, each broken one fails its own sub-check."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import date
from typing import Any, Literal, cast

import pytest

from mloda._testing import feature_group_shape as fgs
from mloda._testing.framework_adapter import (
    IcebergAdapter,
    PandasAdapter,
    PolarsAdapter,
    PyArrowAdapter,
    PythonDictAdapter,
)
from mloda._testing.typed_data import TypedTestData
from mloda.core.prepare.identify_feature_group import IdentifyFeatureGroupClass
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda._testing.feature_group_shape import _route_block, assert_feature_group_shape, check_feature_group_shape
from mloda.core.abstract_plugins.components.credential_handle import credential_handle_spec
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourceFeatureGroup
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.utils import escalate_match_abort
from mloda.core.abstract_plugins.components.property_spec import PropertySpec, property_spec
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.implementation import Implementation
from mloda.core.abstract_plugins.operation_feature_group import OperationFeatureGroup
from mloda.core.abstract_plugins.components.divergence import Cause, Divergence, DivergenceKind
from tests.mixins.name_path_group import make_name_path_group
from tests.test_core.test_abstract_plugins.name_bound_fixtures import make_name_bound_fg
from mloda.provider import DefaultOptionKeys, FeatureChainParserMixin, SubtypeDeclaration
from mloda.user.python_dict import PythonDictFramework
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup
from mloda_plugins.feature_group.experimental.environment.installed_packages_feature_group import (
    InstalledPackagesFeatureGroup,
)
from mloda_plugins.feature_group.experimental.environment.list_directory_feature_group import (
    ListDirectoryFeatureGroup,
)
from mloda_plugins.feature_group.experimental.source_input_feature import SourceInputFeature


def make_toy_group() -> type[FeatureGroup]:
    class ToyGroup(FeatureGroup):
        PROPERTY_MAPPING = {
            "mode": PropertySpec("Required mode.", allowed_values=("fast", "slow"), strict_validation=True),
            "scale": PropertySpec("Optional scale.", default="1"),
        }

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"toy_a"}

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature("toy_src")}

        @classmethod
        def return_data_type_rule(cls, feature: Feature) -> DataType | None:
            return DataType.INT64

        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            return _double_into(data, "toy_a", "toy_src")

    return ToyGroup


def _is_columnar_dict(data: Any) -> bool:
    return isinstance(data, dict)


def _double_into(data: Any, out: str, src: str) -> Any:
    """Add out = src * 2 to a dict, pandas, polars or Arrow table frame."""
    if _is_columnar_dict(data):
        data[out] = [v * 2 for v in data[src]]
        return data
    if hasattr(data, "iloc"):
        data[out] = data[src] * 2
        return data
    if hasattr(data, "with_columns"):
        import polars as pl

        return data.with_columns((pl.col(src) * 2).alias(out))
    import pyarrow.compute as pc

    return data.append_column(out, pc.multiply(data[src], 2))


_PART_KINDS = (
    "parts_ok",
    "parts_count_dependent",
    "parts_never_b",
    "nondeterministic_part",
    "part_in_one_run",
    "plain_in_one_run",
    "wrong_type_part",
    "plain_only",
    "pivot_extra",
)


def _write_parts(kind: str, data: dict[str, list[Any]], counter: list[int]) -> dict[str, list[Any]]:
    rows = len(data["rg_src"])
    doubled = [v * 2 for v in data["rg_src"]]
    counter[0] += 1
    later_clean_run = bool(rows) and counter[0] > 1 and data["rg_label"][0] == "alpha-secret"
    if kind == "parts_ok":
        data["rg_out~a"], data["rg_out~b"] = doubled, doubled
    elif kind == "parts_count_dependent":
        data["rg_out~a"] = doubled
        if rows:
            data["rg_out~b"] = doubled
    elif kind == "parts_never_b":
        data["rg_out~a"] = doubled
    elif kind == "nondeterministic_part":
        data["rg_out~a"] = [counter[0]] * rows
    elif kind == "part_in_one_run":
        data["rg_out~a"] = doubled
        if not later_clean_run:
            data["rg_out~b"] = doubled
    elif kind == "plain_in_one_run":
        if not later_clean_run:
            data["rg_out"] = doubled
    elif kind == "wrong_type_part":
        data["rg_out~a"] = [str(v) for v in doubled]
        data["rg_out~b"] = doubled
    elif kind == "plain_only":
        data["rg_out"] = doubled
    elif kind == "pivot_extra":
        data["rg_out"] = doubled
        if rows:
            data[f"pivot_{data['rg_label'][0]}"] = doubled
    return data


_DAYS = [date(2024, 1, 1), date(2024, 2, 2), date(2024, 3, 3)]


def make_run_group(
    kind: str = "ok",
    rule: set[type[ComputeFramework]] | None = None,
    output_parts: tuple[str, ...] | None = None,
    names: frozenset[str] = frozenset({"rg_out"}),
    modes: bool = False,
) -> type[FeatureGroup]:
    """A group over input rg_src (INT64) and rg_label (STRING) that writes rg_out; kind injects one defect.

    With modes, option rg_mode ("a" default, or "b") makes kind ok write rg_src * 2 or * 3.
    """
    counter = [0]
    cache: list[tuple[list[Any], list[Any]]] = []
    filters = kind in ("filters_in_place", "filters_copy")

    class RunGroup(FeatureGroup):
        if output_parts is not None:
            OUTPUT_PARTS = output_parts
        if modes:
            PROPERTY_MAPPING = {"rg_mode": PropertySpec("Mode.", allowed_values=("a", "b"), default="a")}

        @classmethod
        def replaces_rows(cls) -> bool:
            return filters

        @classmethod
        def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
            return rule

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return set(names)

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature("rg_src"), Feature("rg_label")}

        @classmethod
        def return_data_type_rule(cls, feature: Feature) -> DataType | None:
            if kind in ("undeclared_out", "int32_on_zero_rows", "raises_on_reframed_rerun", "helper_missing_on_rerun"):
                return None
            if kind == "double_out":
                return DataType.DOUBLE
            if kind == "object_date":
                return DataType.DATE
            if kind == "tz_out":
                return DataType.TIMESTAMP_MICROS_TZ
            if kind in ("object_string", "iceberg_scan"):
                return DataType.STRING
            if kind == "list_null_on_zero_rows":
                return DataType.LIST
            return DataType.INT64

        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            if kind in _PART_KINDS:
                return _write_parts(kind, data, counter)
            mode = next(iter(features.features)).options.get("rg_mode") or "a"
            factor = 3 if mode == "b" else 2
            if kind == "filters_in_place":
                if hasattr(data, "iloc"):
                    if len(data):
                        data.drop(data.index[-1], inplace=True)
                    data["rg_out"] = data["rg_src"] * 2
                    return data
                if data["rg_src"]:
                    for column in data:
                        data[column].pop()
                data["rg_out"] = [v * 2 for v in data["rg_src"]]
                return data
            if kind == "filters_copy":
                filtered = {column: values[:-1] for column, values in data.items()}
                filtered["rg_out"] = [v * 2 for v in filtered["rg_src"]]
                return filtered
            if kind == "overwrites_input_returns_copy":
                fresh = {column: list(values) for column, values in data.items()}
                fresh["rg_out"] = [v * 2 for v in data["rg_src"]]
                data["rg_src"] = [0 for _ in data["rg_src"]]
                return fresh
            if kind == "overwrites_input_new_dict":
                doubled = [v * 2 for v in data["rg_src"]]
                data["rg_src"] = [0 for _ in data["rg_src"]]
                return {**data, "rg_out": doubled}
            if kind == "shrinks_input_returns_copy":
                fresh = {column: list(values) for column, values in data.items()}
                fresh["rg_out"] = [v * 2 for v in data["rg_src"]]
                if data["rg_src"]:
                    for values in data.values():
                        values.pop()
                return fresh
            if kind == "reassigns_input_in_mode_b":
                data["rg_out"] = [v * factor for v in data["rg_src"]]
                if mode == "b":
                    data["rg_src"] = [0 for _ in data["rg_src"]]
                return data
            if kind == "shrinks_input_then_raises":
                for values in data.values():
                    values.pop()
                raise RuntimeError("broke after shrinking")
            if kind == "changes_input_values_then_raises":
                data["rg_src"][:] = [0 for _ in data["rg_src"]]
                raise RuntimeError("broke after changing values")
            if kind == "raises_untouched":
                raise RuntimeError("broke untouched")
            if kind == "removes_input_in_place":
                restored = {**data, "rg_out": [v * 2 for v in data["rg_src"]]}
                del data["rg_label"]
                return restored
            if kind == "caches_by_input":
                src = data["rg_src"]
                hit = next((out for key, out in cache if key is src), None)
                if hit is None:
                    hit = [v * factor for v in src]
                    cache.append((src, hit))
                data["rg_out"] = hit
                return data
            if kind == "overwrites_input_in_mode_b":
                if hasattr(data, "iloc"):
                    data["rg_out"] = data["rg_src"] * factor
                    if mode == "b":
                        data.loc[:, "rg_src"] = 0
                    return data
                data["rg_out"] = [v * factor for v in data["rg_src"]]
                if mode == "b":
                    data["rg_src"][:] = [0 for _ in data["rg_src"]]
                return data
            if kind == "raises_in_mode_b":
                if mode == "b":
                    raise RuntimeError("mode b broke")
                return _double_into(data, "rg_out", "rg_src")
            if modes and kind == "ok":
                data["rg_out"] = [v * factor for v in data["rg_src"]]
                return data
            if kind == "drops_output":
                return data
            if kind in ("grows_rows", "shrinks_rows"):
                if data["rg_src"]:
                    for column in data:
                        data[column] = data[column] + [data[column][-1]] if kind == "grows_rows" else data[column][:-1]
                data["rg_out"] = [v * 2 for v in data["rg_src"]]
                return data
            if kind == "writes_names":
                for written in sorted(names):
                    data[written] = [v * 2 for v in data["rg_src"]]
                return data
            if kind == "narrow_type":
                if hasattr(data, "iloc"):
                    data["rg_out"] = (data["rg_src"] * 2).astype("int32")
                    return data
                if hasattr(data, "with_columns"):
                    import polars as pl

                    return data.with_columns((pl.col("rg_src") * 2).cast(pl.Int32).alias("rg_out"))
                import pyarrow as pa
                import pyarrow.compute as pc

                return data.append_column("rg_out", pc.cast(pc.multiply(data["rg_src"], 2), pa.int32()))
            if kind == "int64_on_zero_rows":
                import pandas as pd

                values = [i * 2 for i in range(len(data))]
                data["rg_out"] = pd.Series(values, index=data.index, dtype="Int64" if values else "int64")
                return data
            if kind == "input_retyped_on_zero_rows":
                if len(data) == 0:
                    data["rg_src"] = data["rg_src"].astype("float64")
                return _double_into(data, "rg_out", "rg_src")
            if kind == "input_retyped_both":
                data = _double_into(data, "rg_out", "rg_src")
                data["rg_src"] = data["rg_src"].astype("float64" if len(data) else object)
                return data
            if kind == "input_widened_with_rows":
                data = _double_into(data, "rg_out", "rg_src")
                if len(data):
                    data["rg_src"] = data["rg_src"].astype("float64")
                return data
            if kind == "input_narrowed_with_rows":
                data = _double_into(data, "rg_out", "rg_src")
                if len(data):
                    data["rg_src"] = data["rg_src"].astype("Int32")
                return data
            if kind == "object_date":
                import pandas as pd
                from datetime import date

                data["rg_out"] = pd.Series([date(2024, 1, 1)] * len(data), index=data.index, dtype=object)
                return data
            if kind == "iceberg_scan":
                import pyarrow as pa

                table = data.scan().to_arrow()
                return table.append_column("rg_out", pa.array(["x"] * table.num_rows, type=pa.string()))
            if kind == "object_string":
                import pandas as pd

                data["rg_out"] = pd.Series(["x"] * len(data), index=data.index, dtype=object)
                return data
            if kind == "list_null_on_zero_rows":
                import polars as pl

                dtype = pl.List(pl.Int64) if len(data) else pl.List(pl.Null)
                return data.with_columns(pl.Series("rg_out", [[1]] * len(data), dtype=dtype))
            if kind == "tz_out":
                from datetime import UTC, datetime

                import pyarrow as pa

                stamps = [datetime(2024, 1, 1, tzinfo=UTC)] * data.num_rows
                return data.append_column("rg_out", pa.array(stamps, type=pa.timestamp("us", tz="UTC")))
            if kind == "overwrites_input":
                data = _double_into(data, "rg_out", "rg_src")
                data["rg_src"] = [0 for _ in data["rg_src"]]
                return data
            if kind in ("nulls_date", "restores_date"):
                data = _double_into(data, "rg_out", "rg_src")
                rows = len(data["rg_src"])
                data["rg_day"] = [None] * rows if kind == "nulls_date" else _DAYS[:rows]
                return data
            if kind == "int32_on_zero_rows":
                data = _double_into(data, "rg_out", "rg_src")
                if len(data) == 0:
                    data["rg_out"] = data["rg_out"].astype("int32")
                return data
            if kind == "raises_on_reframed_rerun":
                if len(data) == 0 and str(data["rg_src"].dtype) == "float64":
                    raise RuntimeError("zero rows with a float64 rg_src")
                return _double_into(data, "rg_out", "rg_src")
            if kind == "helper_missing_on_rerun":
                data = _double_into(data, "rg_out", "rg_src")
                if not (len(data) == 0 and str(data["rg_src"].dtype) == "float64"):
                    data["rg_helper"] = data["rg_src"] * 3
                return data
            if kind == "wrong_type":
                if _is_columnar_dict(data):
                    data["rg_out"] = [str(v) for v in data["rg_src"]]
                    return data
                if hasattr(data, "iloc"):
                    data["rg_out"] = data["rg_src"].astype("string")
                    return data
                import pyarrow as pa

                strings = [str(v) for v in data["rg_src"].to_pylist()]
                return data.append_column("rg_out", pa.array(strings, type=pa.string()))
            if kind == "part_retyped_on_zero_rows":
                import pandas as pd

                data["rg_out"] = data["rg_src"] * 2
                part_dtype = "string" if len(data) else "int64"
                data["rg_out~a"] = pd.Series([str(v) for v in data["rg_src"]], index=data.index, dtype=part_dtype)
                return data
            if kind == "emits_na":
                import pandas as pd

                data["rg_out"] = pd.array([1 if i % 2 == 0 else pd.NA for i in range(len(data))], dtype="Int64")
                return data
            if kind == "loses_schema_on_zero_rows":
                import pyarrow as pa

                if data.num_rows == 0:
                    return data.append_column("rg_out", pa.nulls(0))
                return _double_into(data, "rg_out", "rg_src")
            if kind == "leaks_cell_in_error":
                labels = data["rg_label"]
                if labels and labels[0] != "alpha-secret":
                    raise ValueError(f"unexpected label {labels[0]}")
                return _double_into(data, "rg_out", "rg_src")
            if kind == "nondeterministic":
                counter[0] += 1
                data["rg_out"] = [counter[0]] * len(data["rg_src"])
                return data
            return _double_into(data, "rg_out", "rg_src")

    return RunGroup


def make_operation_group(
    names: frozenset[str] = frozenset({"rg_out"}),
    variants: frozenset[str] = frozenset(),
    subtypes: bool = False,
    output_parts: tuple[str, ...] | None = None,
) -> type[FeatureGroup]:
    class OperationGroup(OperationFeatureGroup):
        if output_parts is not None:
            OUTPUT_PARTS = output_parts
        if variants:
            VARIANTS = variants
        if subtypes:
            SUBTYPES = SubtypeDeclaration(key="op_kind")
            PROPERTY_MAPPING = {
                "op_kind": PropertySpec("Kind.", allowed_values=("sum", "median"), strict_validation=True)
            }

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return set(names)

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature("rg_src"), Feature("rg_label")}

        @classmethod
        def return_data_type_rule(cls, feature: Feature) -> DataType | None:
            return DataType.INT64

    return OperationGroup


def make_static_run_group() -> type[FeatureGroup]:
    class StaticRunGroup(FeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"rg_out"}

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature("rg_src"), Feature("rg_label")}

        @classmethod
        def return_data_type_rule(cls, feature: Feature) -> DataType | None:
            return DataType.INT64

        @staticmethod
        def calculate_feature(data: Any, features: Any) -> Any:
            return _double_into(data, "rg_out", "rg_src")

    return StaticRunGroup


def _run_data() -> TypedTestData:
    return TypedTestData(
        {
            "rg_src": (DataType.INT64, [1, 2, 3]),
            "rg_label": (DataType.STRING, ["alpha-secret", "beta-secret", "gamma-secret"]),
        }
    )


def make_always_matches() -> type[FeatureGroup]:
    class AlwaysMatches(FeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"am_a"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return True

    return AlwaysMatches


def make_rejects_declared_name() -> type[FeatureGroup]:
    class RejectsDeclaredName(FeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"rd_a", "rd_b"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return str(feature_name) in {"rd_a", cls.get_class_name()}

    return RejectsDeclaredName


def make_self_input() -> type[FeatureGroup]:
    class SelfInput(FeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"self_in"}

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature("self_in")}

    return SelfInput


def make_ignores_strict_values() -> type[FeatureGroup]:
    class IgnoresStrictValues(FeatureGroup):
        PROPERTY_MAPPING = {
            "mode": PropertySpec("Mode.", allowed_values=("a", "b"), strict_validation=True, default="a"),
        }

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"is_a"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            return str(feature_name) in {"is_a", cls.get_class_name()}

    return IgnoresStrictValues


def make_matches_any_name_with_undeclared_option() -> type[FeatureGroup]:
    class MatchesWithUndeclaredOption(FeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"mu_a"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            if options.group or options.context:
                return True
            return str(feature_name) in {"mu_a", cls.get_class_name()}

    return MatchesWithUndeclaredOption


def make_raising_inputs() -> type[FeatureGroup]:
    class RaisingInputs(FeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"ri_a"}

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            raise AttributeError("broken input_features")

    return RaisingInputs


def make_falsy_first_allowed_value(values: tuple[Any, ...]) -> type[FeatureGroup]:
    class FalsyFirst(FeatureGroup):
        PROPERTY_MAPPING = {
            "mode": PropertySpec("Required mode.", allowed_values=values, strict_validation=True),
        }

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"ff_a"}

    return FalsyFirst


def make_ignores_strict_for_second_name() -> type[FeatureGroup]:
    class IgnoresStrictForSecondName(FeatureGroup):
        PROPERTY_MAPPING = {
            "mode": PropertySpec("Mode.", allowed_values=("a", "b"), strict_validation=True, default="a"),
        }

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"is2_a", "is2_b"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            if str(feature_name) == "is2_b":
                return True
            return super().match_feature_group_criteria(feature_name, options, data_access_collection)

    return IgnoresStrictForSecondName


def make_secret_group(options: dict[str, PropertySpec], not_secret: dict[str, Any] | None = None) -> type[FeatureGroup]:
    class SecretGroup(FeatureGroup):
        PROPERTY_MAPPING = options
        if not_secret is not None:
            NOT_SECRET_OPTIONS = not_secret

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"sg_a"}

    return SecretGroup


def make_plain_api_key() -> type[FeatureGroup]:
    return make_secret_group({"api_key": PropertySpec("API key.", default="placeholder")})


def make_env_named_key() -> type[FeatureGroup]:
    explanation = "Name of the environment variable holding the key."
    return make_secret_group({"pii_key_env": PropertySpec(explanation, default="PII_KEY")})


def make_source_group(option: str, spec: PropertySpec) -> type[FeatureGroup]:
    class SourceEnvGroup(SourceFeatureGroup):
        PROPERTY_MAPPING = {option: spec}

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"se_a"}

        @classmethod
        def find_sources(
            cls, route: Any, feature_name: str, options: Options, data_access_collection: Any
        ) -> list[Any]:
            return []

        @classmethod
        def load_neutral(cls, match: Any, features: Any) -> Any:
            return None

    return SourceEnvGroup


def make_bearer_default() -> type[FeatureGroup]:
    return make_secret_group({"auth": PropertySpec("Auth header.", default="Bearer abcdef1234567890xyz")})


def make_mapping_password_default() -> type[FeatureGroup]:
    return make_secret_group({"conn": PropertySpec("Connection.", default={"password": "x"})})


def make_uri_query_secret() -> type[FeatureGroup]:
    default = "https://api.example.com/v1?token=abc123"
    return make_secret_group({"endpoint": PropertySpec("Endpoint.", default=default)})


def make_azure_sas_secret() -> type[FeatureGroup]:
    default = "https://acct.blob.core.windows.net/c?sv=1&sig=abc123"
    return make_secret_group({"endpoint": PropertySpec("Endpoint.", default=default)})


def make_masked_then_real_secret() -> type[FeatureGroup]:
    default = "password=*** api_key=realsecret123"
    return make_secret_group({"conn": PropertySpec("Connection.", default=default)})


def make_bytes_password_default() -> type[FeatureGroup]:
    return make_secret_group({"conn": PropertySpec("Connection.", default={"password": b"x"})})


def _raise_boom(cls: Any) -> Any:
    raise RuntimeError("boom")


_BROKEN_DECLARATIONS: dict[str, tuple[str, Callable[[Any], Any]]] = {
    "version_empty": ("version", lambda cls: ""),
    "version_empty_inherited": ("inherited:version", lambda cls: ""),
    "version_non_str": ("version", lambda cls: 5),
    "version_raises": ("version", _raise_boom),
    "rule_set_of_int": ("compute_framework_rule", lambda cls: {int}),
    "rule_list": ("compute_framework_rule", lambda cls: [PandasDataFrame]),
    "rule_frozenset": ("compute_framework_rule", lambda cls: frozenset({PandasDataFrame})),
    "rule_raises": ("compute_framework_rule", _raise_boom),
}


def make_broken_declaration(broken: str) -> type[FeatureGroup]:
    """A toy group whose version() or compute_framework_rule() is broken; "not_a_group" is no FeatureGroup at all."""
    if broken == "not_a_group":
        return cast("type[FeatureGroup]", type("NotAGroup", (), {}))
    attr, body = _BROKEN_DECLARATIONS[broken]
    if attr.startswith("inherited:"):
        middle = type("BrokenMiddle", (make_toy_group(),), {"__module__": __name__, attr[10:]: classmethod(body)})
        return cast("type[FeatureGroup]", type("BrokenDeclaration", (middle,), {"__module__": __name__}))
    namespace = {"__module__": __name__, attr: classmethod(body)}
    return cast("type[FeatureGroup]", type("BrokenDeclaration", (make_toy_group(),), namespace))


def make_plural_env_named_key() -> type[FeatureGroup]:
    explanation = "Names the environment variables holding the key."
    return make_secret_group({"pii_key_env": PropertySpec(explanation, default="PII_KEY")})


def test_toy_group_passes() -> None:
    result = check_feature_group_shape(make_toy_group())
    assert result.check == "feature_group_shape"
    assert result.subject == "ToyGroup"
    assert result.failures == ()
    assert any("not run" in n for n in result.notes), result.notes


def test_toy_group_passes_with_explicit_base_options() -> None:
    result = check_feature_group_shape(make_toy_group(), base_options=Options(group={"mode": "slow"}))
    assert result.passed


@pytest.mark.parametrize(
    ("cls", "base"),
    [
        (InstalledPackagesFeatureGroup, None),
        (ListDirectoryFeatureGroup, None),
        (SourceInputFeature, Options(group={DefaultOptionKeys.in_features: frozenset(["src_feature"])})),
    ],
)
def test_builtin_groups_pass(cls: type[FeatureGroup], base: Options | None) -> None:
    assert check_feature_group_shape(cls, base_options=base).failures == ()


@pytest.mark.parametrize("values", [("", "b"), (0, 1)])
def test_falsy_first_allowed_value_is_buildable(values: tuple[Any, ...]) -> None:
    result = check_feature_group_shape(make_falsy_first_allowed_value(values))
    assert not any("cannot build" in f for f in result.failures), result.failures
    assert result.passed, result.failures


def test_undeclared_option_failure_is_named() -> None:
    result = check_feature_group_shape(make_matches_any_name_with_undeclared_option())
    assert any("undeclared option" in f for f in result.failures), result.failures


def test_option_based_request_on_a_mixin_group_passes_foreign_and_required() -> None:
    base = Options(context={"aggregation_type": "sum", DefaultOptionKeys.in_features: frozenset(["x"])})
    result = check_feature_group_shape(AggregatedFeatureGroup, requests=["my_sum", "my_mean"], base_options=base)
    assert not any(f.startswith("foreign:") for f in result.failures), result.failures
    required_notes = [n for n in result.notes if n.startswith("required:")]
    assert len(required_notes) == 1 and "aggregation_type" in required_notes[0], result.notes
    assert any(n.startswith("foreign:") and "in_features" in n for n in result.notes), result.notes
    assert result.passed, result.failures


def _make_toy_config_group() -> type[FeatureGroup]:
    namespace: dict[str, Any] = {
        "__module__": __name__,
        "PREFIX_PATTERN": r".*__toyop$",
        "MIN_IN_FEATURES": 1,
        "MAX_IN_FEATURES": 1,
        "NAME_ONLY_MATCH": False,
        "PROPERTY_MAPPING": {
            "op": PropertySpec("Operation.", context=True, allowed_values={"up": "Up", "down": "Down"}),
            "n": PropertySpec("Count.", context=True),
            DefaultOptionKeys.in_features: PropertySpec("Input feature.", context=True),
        },
        "feature_names_supported": classmethod(lambda cls: {"my_toy"}),
    }
    return type("ToyConfigGroup", (FeatureChainParserMixin, FeatureGroup), namespace)


def _toy_config_base() -> Options:
    return Options(context={"op": "up", "n": "1", DefaultOptionKeys.in_features: frozenset(["x"])})


def test_option_based_request_passes_required_when_resolution_names_the_key() -> None:
    result = check_feature_group_shape(_make_toy_config_group(), requests=["my_toy"], base_options=_toy_config_base())
    assert not any(f.startswith("required:") for f in result.failures), result.failures
    assert not any(n.startswith("required:") for n in result.notes), result.notes
    assert result.passed, result.failures


def test_required_failure_stays_when_resolution_names_no_absent_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        IdentifyFeatureGroupClass, "config_path_absent_required_reason", staticmethod(lambda *args: None)
    )
    result = check_feature_group_shape(_make_toy_config_group(), requests=["my_toy"], base_options=_toy_config_base())
    msgs = [f for f in result.failures if f.startswith("required: no rejection recorded without required option")]
    assert any("'op'" in m for m in msgs) and any("'n'" in m for m in msgs), result.failures


def test_required_still_fails_for_a_silent_decline_on_an_owned_name() -> None:
    def match(cls: Any, feature_name: Any, options: Options, data_access_collection: Any = None) -> bool:
        if options.get("op") is None:
            return False
        return bool(super(cls, cls).match_feature_group_criteria(feature_name, options, data_access_collection))

    namespace: dict[str, Any] = {
        "__module__": __name__,
        "PREFIX_PATTERN": r".*__ownsil$",
        "RECOGNITION_ONLY_PATTERN": True,
        "MIN_IN_FEATURES": 1,
        "MAX_IN_FEATURES": 1,
        "NAME_ONLY_MATCH": False,
        "PROPERTY_MAPPING": {
            "op": PropertySpec("Operation.", context=True, allowed_values={"up": "Up"}),
            DefaultOptionKeys.in_features: PropertySpec("Input feature.", context=True),
        },
        "match_feature_group_criteria": classmethod(match),
    }
    group = type("OwnedSilentDeclineGroup", (FeatureChainParserMixin, FeatureGroup), namespace)
    base = Options(context={"op": "up", DefaultOptionKeys.in_features: frozenset(["x"])})
    result = check_feature_group_shape(group, requests=["x__ownsil"], base_options=base)
    assert "required: no rejection recorded without required option 'op'" in result.failures, result.failures
    assert not any(n.startswith("required:") for n in result.notes), result.notes


def _make_config_gated_mixin_group(*, name_only: bool, needs: tuple[str, ...]) -> type[FeatureGroup]:
    def match(cls: Any, feature_name: Any, options: Options, data_access_collection: Any = None) -> bool:
        keys = {str(getattr(k, "value", k)) for k in (*options.group, *options.context)}
        if all(k in keys for k in needs):
            return True
        return str(feature_name) in {"cg_a", cls.get_class_name()}

    namespace: dict[str, Any] = {
        "__module__": __name__,
        "PREFIX_PATTERN": r".*__cg$",
        "MIN_IN_FEATURES": 1,
        "MAX_IN_FEATURES": 1,
        "NAME_ONLY_MATCH": name_only,
        "PROPERTY_MAPPING": {"mode": PropertySpec("Mode.", context=True, default="a")},
        "feature_names_supported": classmethod(lambda cls: {"cg_a"}),
        "match_feature_group_criteria": classmethod(match),
    }
    return type("ConfigGatedMixinGroup", (FeatureChainParserMixin, FeatureGroup), namespace)


@pytest.mark.parametrize(
    ("name_only", "needs", "foreign_fails", "label", "in_group"),
    [
        (False, ("mode",), True, "without in_features", False),
        (True, ("in_features",), True, "with base options", False),
        (False, ("in_features",), False, "", True),
    ],
    ids=["option_gated_matcher", "name_only_keeps_full_base", "in_features_gated_not_name_only"],
)
def test_foreign_probe_strips_in_features_only_on_the_configuration_path(
    name_only: bool, needs: tuple[str, ...], foreign_fails: bool, label: str, in_group: bool
) -> None:
    group = _make_config_gated_mixin_group(name_only=name_only, needs=needs)
    entries = {"mode": "a", DefaultOptionKeys.in_features: frozenset(["x"])}
    base = Options(group=entries) if in_group else Options(context=entries)
    result = check_feature_group_shape(group, base_options=base)
    foreign = [f for f in result.failures if f.startswith("foreign:")]
    assert bool(foreign) is foreign_fails, result.failures
    if foreign_fails:
        assert label in foreign[0], foreign
    notes = [n for n in result.notes if n.startswith("foreign:") and "in_features" in n]
    assert bool(notes) is (not name_only), result.notes


@pytest.mark.parametrize(
    ("make", "prefix"),
    [
        (make_always_matches, "foreign:"),
        (make_rejects_declared_name, "names:"),
        (make_self_input, "inputs:"),
        (make_ignores_strict_values, "strict:"),
        (make_matches_any_name_with_undeclared_option, "foreign:"),
        (make_raising_inputs, "inputs:"),
        (make_ignores_strict_for_second_name, "strict:"),
        (make_plain_api_key, "secrets:"),
        (make_env_named_key, "secrets:"),
        (make_bearer_default, "secrets:"),
        (make_mapping_password_default, "secrets:"),
        (make_uri_query_secret, "secrets:"),
        (make_azure_sas_secret, "secrets:"),
        (make_masked_then_real_secret, "secrets:"),
        (make_bytes_password_default, "secrets:"),
        (make_plural_env_named_key, "secrets:"),
        *[
            pytest.param(functools.partial(make_broken_declaration, broken), "declaration:", id=broken)
            for broken in ("not_a_group", *_BROKEN_DECLARATIONS)
        ],
    ],
)
def test_broken_group_fails_only_its_sub_check(make: Callable[[], type[FeatureGroup]], prefix: str) -> None:
    result = check_feature_group_shape(make())
    assert not result.passed
    assert all(f.startswith(prefix) for f in result.failures), result.failures


def test_unbuildable_request_is_reported_not_raised() -> None:
    class NoDerivableKey(FeatureGroup):
        PROPERTY_MAPPING = {"free": PropertySpec("Free-form required key.")}

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"nd_a"}

    result = check_feature_group_shape(NoDerivableKey)
    assert any(f.startswith("names:") and "cannot build a matching request" in f for f in result.failures)


def test_secret_named_options_declared_as_handles_pass() -> None:
    api = make_secret_group({"api_key": credential_handle_spec("API key handle.", default="my_api")})
    db = make_secret_group({"db_password": credential_handle_spec("DB handle.", default="my_db")})
    assert check_feature_group_shape(api).failures == ()
    assert check_feature_group_shape(db).failures == ()


@pytest.mark.parametrize(
    ("make", "handle"),
    [(make_plain_api_key, "api_key_handle"), (make_env_named_key, "pii_key_handle")],
)
def test_secret_failure_suggests_handle(make: Callable[[], type[FeatureGroup]], handle: str) -> None:
    result = check_feature_group_shape(make())
    assert any(handle in f and "credential_handle_spec" in f for f in result.failures), result.failures
    if handle == "api_key_handle":
        assert any("api_key" in f for f in result.failures), result.failures


@pytest.mark.parametrize("make", [make_plain_api_key, make_env_named_key, make_bearer_default])
def test_check_feature_group_secrets_matches_the_shape_secret_failures(make: Callable[[], type[FeatureGroup]]) -> None:
    group = make()
    secrets = fgs.check_feature_group_secrets(group)
    expected = tuple(f for f in check_feature_group_shape(group).failures if f.startswith("secrets:"))
    assert expected
    assert secrets.failures == expected


def test_check_feature_group_secrets_passes_a_clean_group() -> None:
    group = make_secret_group({"agg": PropertySpec("Aggregation.", default="mean")})
    assert fgs.check_feature_group_secrets(group).failures == ()


def test_secret_default_failure_does_not_echo_value() -> None:
    result = check_feature_group_shape(make_bearer_default())
    assert any("auth" in f for f in result.failures), result.failures
    assert "abcdef1234567890xyz" not in repr(result)


def test_benign_url_default_and_deployment_environment_pass() -> None:
    group = make_secret_group(
        {
            "endpoint": PropertySpec("Endpoint.", default="https://api.example.com/v1?format=json"),
            "target_env": PropertySpec("Deployment environment: dev or prod.", default="dev"),
            "agg": PropertySpec("Aggregation.", default="mean"),
            "conn_defaults": PropertySpec("Connection defaults.", default={"password": ""}),
            "template": PropertySpec("Template.", default="password="),
            "limits": PropertySpec("Limits.", default="max_token=5"),
            "cwd": PropertySpec("Working directory.", default="PWD=/home/runner/work"),
        }
    )
    assert check_feature_group_shape(group).failures == ()


def test_not_secret_options_silences_one_option_only() -> None:
    reason = "public lookup id, not a credential"
    options = {"token": PropertySpec("Lookup id.", default="abc")}
    result = check_feature_group_shape(make_secret_group(options, {"token": reason}))
    assert result.passed, result.failures
    assert any(n.startswith("secrets:") and "token" in n and reason in n for n in result.notes), result.notes
    both = {**options, "password": PropertySpec("Password.", default="x")}
    result = check_feature_group_shape(make_secret_group(both, {"token": reason}))
    assert any(f.startswith("secrets:") and "password" in f for f in result.failures), result.failures
    assert not any("token" in f for f in result.failures), result.failures


@pytest.mark.parametrize("not_secret", [{"ghost": "reason"}, {"api_key": "  "}, {"api_key": 5}, ("api_key",)])
def test_invalid_not_secret_options_fail(not_secret: Any) -> None:
    group = make_secret_group({"api_key": PropertySpec("API key.", default="placeholder")}, not_secret)
    result = check_feature_group_shape(group)
    assert any(f.startswith("secrets:") for f in result.failures), result.failures
    marker = next(iter(not_secret)) if isinstance(not_secret, dict) else "NOT_SECRET_OPTIONS"
    assert any(f.startswith("secrets:") and marker in f for f in result.failures), result.failures


def test_unbuildable_group_reports_names_and_secrets_failures() -> None:
    group = make_secret_group(
        {"free": PropertySpec("Free-form required key."), "password": PropertySpec("Pw.", default="x")}
    )
    result = check_feature_group_shape(group)
    assert any(f.startswith("names:") and "cannot build a matching request" in f for f in result.failures)
    assert any(f.startswith("secrets:") for f in result.failures), result.failures


def test_secret_check_over_several_groups_flags_only_failing_ones() -> None:
    groups = [make_plain_api_key(), make_bearer_default(), make_toy_group()]
    results = [check_feature_group_shape(g) for g in groups]
    assert [r.subject for r in results] == [g.__name__ for g in groups]
    assert [r.passed for r in results] == [False, False, True]


def test_assert_passes_silently_for_conforming_group() -> None:
    assert_feature_group_shape(make_toy_group())


def test_assert_raises_pytest_failure_for_broken_group() -> None:
    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_feature_group_shape(make_always_matches())
    assert "foreign:" in str(excinfo.value)


@pytest.mark.parametrize("default", [None, "fast"])
@pytest.mark.parametrize("name", ["x__tt_fast", "x__tt_slow"])
def test_requests_probe_a_name_path_group(default: str | None, name: str) -> None:
    result = check_feature_group_shape(make_name_path_group(default), requests=[name])
    assert result.passed, result.failures


@pytest.mark.parametrize(
    ("requested", "parts"), [("x__tt_slow", None), ("x__tt_slow~p", ("p",))], ids=["plain", "part"]
)
def test_requests_keep_an_unbound_required_key_checked(
    requested: str, parts: tuple[str, ...] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class PartedGroup(make_name_path_group(with_level=True)):  # type: ignore[misc]
        OUTPUT_PARTS = parts

    seen: list[tuple[str, bool, bool]] = []
    real = fgs._probe

    def spy(cls: type[FeatureGroup], name: str, options: Options, dac: Any = None) -> Any:
        outcome = real(cls, name, options, dac)
        seen.append((name, "level" in {**options.group, **options.context}, outcome.matched))
        return outcome

    monkeypatch.setattr(fgs, "_probe", spy)
    result = check_feature_group_shape(PartedGroup, requests=[requested])
    assert result.passed, result.failures
    assert (requested, False, False) in seen


def test_requests_leave_user_base_options_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    carried: list[Any] = []
    real = fgs._probe

    def spy(cls: type[FeatureGroup], name: str, options: Options, dac: Any = None) -> Any:
        merged = {**options.group, **options.context}
        if "mode" in merged:
            carried.append(merged["mode"])
        return real(cls, name, options, dac)

    monkeypatch.setattr(fgs, "_probe", spy)
    check_feature_group_shape(make_name_path_group(), Options(group={"mode": "fast"}), requests=["x__tt_fast"])
    assert carried
    assert all(m == "fast" for m in carried), carried
    assert "slow" not in carried


def test_requests_replace_the_probed_names(monkeypatch: pytest.MonkeyPatch) -> None:
    group = make_toy_group()
    base = Options(group={"mode": "slow"})
    probed: set[str] = set()
    real = fgs._probe

    def spy(cls: type[FeatureGroup], name: str, options: Options, dac: Any = None) -> Any:
        probed.add(name)
        return real(cls, name, options, dac)

    monkeypatch.setattr(fgs, "_probe", spy)
    assert check_feature_group_shape(group, base, requests=["toy_a"]).passed
    result = check_feature_group_shape(group, base, requests=["toy_missing"])
    assert any(f.startswith("names:") and "toy_missing" in f for f in result.failures), result.failures
    assert group.get_class_name() not in probed


def test_empty_requests_fail_and_assert_forwards_requests() -> None:
    result = check_feature_group_shape(make_toy_group(), requests=[])
    assert result.failures == ("names: no requests to check",)
    assert_feature_group_shape(make_name_path_group(), requests=["x__tt_slow"])
    with pytest.raises(pytest.fail.Exception):
        assert_feature_group_shape(make_toy_group(), requests=[])


def test_generator_requests_behave_like_a_list() -> None:
    group = make_name_path_group()
    requests: Any = (n for n in ["x__tt_fast", "nonsense"])
    result = check_feature_group_shape(group, requests=requests)
    assert any(f.startswith("names:") and "nonsense" in f for f in result.failures), result.failures


@pytest.mark.parametrize("broken", [None, "version_empty"])
def test_string_requests_fail_as_not_a_sequence(broken: str | None) -> None:
    requests: Any = "x__tt_fast"
    group = make_name_path_group() if broken is None else make_broken_declaration(broken)
    result = check_feature_group_shape(group, requests=requests)
    assert any(f.startswith("names:") and "sequence" in f and "string" in f for f in result.failures), result.failures
    if broken is not None:
        assert any(f.startswith("declaration:") for f in result.failures), result.failures


def test_requests_binding_different_key_sets_fail_with_one_clear_message() -> None:
    namespace: dict[str, Any] = {
        "__module__": __name__,
        "PREFIX_PATTERN": r".*__tt_(?P<mode>fast|slow)$",
        "MIN_IN_FEATURES": 1,
        "MAX_IN_FEATURES": 1,
        "PROPERTY_MAPPING": {
            "mode": PropertySpec("Name-bound mode.", context=True, allowed_values=("fast", "slow"), default="fast")
        },
        "_get_prefix_patterns": classmethod(lambda cls: [r".*__tt_(?P<mode>fast|slow)$", r".*__plain$"]),
    }
    group = type("TwoPatternGroup", (FeatureChainParserMixin, FeatureGroup), namespace)
    result = check_feature_group_shape(group, requests=["x__tt_fast", "x__plain"])
    names = [f for f in result.failures if f.startswith("names:")]
    assert len(names) == 1, result.failures
    assert "separate" in names[0], names
    assert "is declared but" not in names[0]
    assert any(n.startswith("declaration: inherited version() raised") for n in result.notes), result.notes
    assert not any(f.startswith("declaration:") for f in result.failures), result.failures


def test_no_requests_keeps_required_option_check_for_declared_name_bound_key() -> None:
    mapping = {"mode": PropertySpec("Name-bound mode.", context=True, allowed_values=("fast", "slow"))}
    namespace: dict[str, Any] = {
        "__module__": __name__,
        "PREFIX_PATTERN": r".*__tt_(?P<mode>fast|slow)$",
        "MIN_IN_FEATURES": 1,
        "MAX_IN_FEATURES": 1,
        "PROPERTY_MAPPING": mapping,
        "feature_names_supported": classmethod(lambda cls: {"x__tt_fast"}),
    }
    group = type("DeclaredNamePathGroup", (FeatureChainParserMixin, FeatureGroup), namespace)
    result = check_feature_group_shape(group)
    assert any("required: matches without required option 'mode'" in f for f in result.failures), result.failures


def test_empty_requests_still_report_the_secret_failure() -> None:
    group = make_secret_group({"api_key": PropertySpec("API key.", default="placeholder")})
    result = check_feature_group_shape(group, requests=[])
    assert any(f == "names: no requests to check" for f in result.failures), result.failures
    assert any(f.startswith("secrets:") for f in result.failures), result.failures


def test_unmatched_name_wording_depends_on_requests() -> None:
    requested = check_feature_group_shape(make_toy_group(), requests=["toy_missing"])
    assert any("is requested but" in f for f in requested.failures), requested.failures
    assert not any("is declared but" in f for f in requested.failures), requested.failures
    declared = check_feature_group_shape(make_rejects_declared_name())
    assert any("is declared but" in f for f in declared.failures), declared.failures


def test_requests_run_on_the_requested_names() -> None:
    result = check_feature_group_shape(
        make_run_group(), requests=["rg_out"], input_data=_run_data(), adapter=PythonDictAdapter()
    )
    assert result.failures == (), result.failures
    assert not any(n.startswith("run:") and "skip" in n for n in result.notes), result.notes
    broken = check_feature_group_shape(
        make_run_group("drops_output"), requests=["rg_out"], input_data=_run_data(), adapter=PythonDictAdapter()
    )
    assert any(f.startswith("outputs:") and "rg_out" in f for f in broken.failures), broken.failures


def _require_backend(adapter_cls: type[Any]) -> None:
    if adapter_cls is not PythonDictAdapter:
        pytest.importorskip("pyarrow")
    if adapter_cls is IcebergAdapter:
        pytest.importorskip("pyiceberg")
    if adapter_cls is PandasAdapter:
        pytest.importorskip("pandas")
    if adapter_cls is PolarsAdapter:
        pytest.importorskip("polars")


def _toy_data() -> TypedTestData:
    return TypedTestData({"toy_src": (DataType.INT64, [1, 2, 3])})


@pytest.mark.parametrize("adapter_cls", [PythonDictAdapter, PyArrowAdapter, PandasAdapter, PolarsAdapter])
def test_toy_group_passes_run_checks(adapter_cls: type[Any]) -> None:
    _require_backend(adapter_cls)
    result = check_feature_group_shape(make_toy_group(), input_data=_toy_data(), adapter=adapter_cls())
    assert result.failures == ()
    assert not any(n.startswith("twins: not checked") for n in result.notes), result.notes


def test_static_calculate_feature_run_group_passes() -> None:
    result = check_feature_group_shape(make_static_run_group(), input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures


def test_pandas_na_output_passes_determinism() -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    result = check_feature_group_shape(make_run_group("emits_na"), input_data=_run_data(), adapter=PandasAdapter())
    assert result.failures == (), result.failures


def _widened_frame(table: Any) -> Any:
    from mloda_plugins.compute_framework.base_implementations.pandas.pandas_pyarrow_transformer import (
        _decimal_types_mapper,
    )

    return table.to_pandas(types_mapper=_decimal_types_mapper)


class _WideningPandasDataFrame(PandasDataFrame):
    """A pandas framework that widens a null-bearing int to float64 when it takes an Arrow table."""

    def transform(self, data: Any, feature_names: Sequence[str]) -> Any:
        import pyarrow as pa

        if isinstance(data, pa.Table):
            return _widened_frame(data)
        return super().transform(data, feature_names)


class _WideningFrameworkAdapter(PandasAdapter):
    """Hands nullable frames but runs a framework that widens a null-bearing int to float64."""

    def compute_framework(self) -> type[ComputeFramework]:
        return _WideningPandasDataFrame


class _WideningPandasAdapter(PandasAdapter):
    """Frames like a framework that widens ints: a null-bearing int is float64, and int64 on zero rows."""

    def compute_framework(self) -> type[ComputeFramework]:
        return _WideningPandasDataFrame

    def from_arrow(self, table: Any) -> Any:
        return _widened_frame(table)


def _null_int_data() -> TypedTestData:
    return TypedTestData({"rg_src": (DataType.INT64, [1, None, 3]), "rg_label": _RUN_LABELS})


@pytest.mark.parametrize(
    ("kind", "fails", "adapter_cls", "names_out"),
    [
        ("input_widened_with_rows", False, _WideningFrameworkAdapter, False),
        ("input_retyped_on_zero_rows", True, PandasAdapter, False),
        ("input_narrowed_with_rows", True, PandasAdapter, False),
        ("undeclared_out", False, _WideningPandasAdapter, False),
        ("int32_on_zero_rows", True, _WideningPandasAdapter, True),
        ("raises_on_reframed_rerun", True, _WideningPandasAdapter, True),
        ("helper_missing_on_rerun", True, _WideningPandasAdapter, False),
    ],
    ids=[
        "widened",
        "retyped",
        "narrowed",
        "follows_reframed_int",
        "group_retype_still_fails",
        "rerun_raises",
        "helper_missing_on_rerun",
    ],
)
def test_pandas_null_input_zero_rows_excuses_only_the_adapter_retype(
    kind: str, fails: bool, adapter_cls: type[Any], names_out: bool
) -> None:
    """Only the adapter's own zero-row reframing of an input is excused, not a group retype."""
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    result = check_feature_group_shape(make_run_group(kind), input_data=_null_int_data(), adapter=adapter_cls())
    if fails:
        assert result.failures
        assert all(f.startswith("zero_rows:") for f in result.failures), result.failures
        if names_out:
            assert any("'rg_out'" in f for f in result.failures), result.failures
    else:
        assert result.failures == (), result.failures


@pytest.mark.parametrize("record", [False, True], ids=["no_record", "type_record"])
def test_typed_output_following_a_reframed_int_needs_no_record(record: bool) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    group = make_run_group("double_out")
    if record:
        setattr(group, "DIVERGENCES", (_record(DivergenceKind.TYPE),))
    result = check_feature_group_shape(group, input_data=_null_int_data(), adapter=_WideningPandasAdapter())
    assert result.failures == (), result.failures
    assert not any("stale" in n for n in result.notes), result.notes
    noted = any(n.startswith("type:") and "'rg_out' changes type on zero rows" in n for n in result.notes)
    assert noted is record, result.notes


@pytest.mark.parametrize(
    ("kind", "adapter_cls"),
    [
        ("int64_on_zero_rows", PandasAdapter),
        ("tz_out", PyArrowAdapter),
    ],
)
def test_exact_type_run_group_passes(kind: str, adapter_cls: type[Any]) -> None:
    _require_backend(adapter_cls)
    result = check_feature_group_shape(make_run_group(kind), input_data=_run_data(), adapter=adapter_cls())
    assert result.failures == (), result.failures


_RUN_LABELS = (DataType.STRING, ["alpha-secret", "beta-secret", "gamma-secret"])


@pytest.mark.parametrize("kind", ["ok", "undeclared_out"])
@pytest.mark.parametrize("adapter_cls", [PyArrowAdapter, PandasAdapter, PolarsAdapter])
@pytest.mark.parametrize(
    "columns",
    [
        {"rg_src": (DataType.INT64, [1, None, 3]), "rg_label": _RUN_LABELS},
        {
            "rg_src": (DataType.INT64, [1, 2, 3]),
            "rg_label": _RUN_LABELS,
            "rg_list": (DataType.LIST, [[1, 2], [3], [4, 5]]),
        },
    ],
    ids=["nullable_int", "list_passthrough"],
)
def test_default_run_group_passes_with_input(kind: str, adapter_cls: type[Any], columns: dict[str, Any]) -> None:
    _require_backend(adapter_cls)
    result = check_feature_group_shape(make_run_group(kind), input_data=TypedTestData(columns), adapter=adapter_cls())
    assert result.failures == (), result.failures


def test_default_run_group_passes_with_list_input_on_python_dict() -> None:
    columns: dict[str, Any] = {
        "rg_src": (DataType.INT64, [1, 2, 3]),
        "rg_label": _RUN_LABELS,
        "rg_list": (DataType.LIST, [[1, 2], [3], [4, 5]]),
    }
    result = check_feature_group_shape(make_run_group(), input_data=TypedTestData(columns), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures


class _NoNativeInt64Adapter(PyArrowAdapter):
    no_native_type = frozenset({DataType.INT64})


class _NoReadbackAdapter(PyArrowAdapter):
    def _exact_instance(self, result: Any) -> Any:
        return None


def _checker(which: str) -> Callable[..., Any]:
    return check_feature_group_shape if which == "shape" else fgs.check_feature_group_result_types


def _unresolved_case(case: str) -> tuple[type[FeatureGroup], Any]:
    _require_backend(PandasAdapter if case in ("object_date", "object_string") else PyArrowAdapter)
    if case in ("object_date", "object_string"):
        return make_run_group(case), PandasAdapter()
    return make_run_group("ok"), _NoNativeInt64Adapter()


@pytest.mark.parametrize("which", ["shape", "result_types"])
@pytest.mark.parametrize("case", ["object_date", "object_string", "no_native_type"])
@pytest.mark.parametrize("record", [None, DivergenceKind.GAP, DivergenceKind.TYPE], ids=["none", "gap", "type"])
def test_unresolved_type_fails_unless_a_gap_record_covers_it(
    which: str, case: str, record: DivergenceKind | None
) -> None:
    group, adapter = _unresolved_case(case)
    if record is not None:
        setattr(group, "DIVERGENCES", (_record(record),))
    result = _checker(which)(group, input_data=_run_data(), adapter=adapter)
    if record is DivergenceKind.GAP:
        assert result.failures == (), result.failures
        assert any(n.startswith("type: ") and "stores ints as strings" in n for n in result.notes), result.notes
    else:
        assert any(f.startswith("type:") for f in result.failures), result.failures
        assert not any("stale" in f for f in result.failures), result.failures


@pytest.mark.parametrize(
    ("adapter_cls", "noted"),
    [(_NoReadbackAdapter, True), (PythonDictAdapter, False)],
    ids=["no_readback", "python_dict"],
)
def test_adapter_without_exact_readback_notes_value_only_check_never_fails(adapter_cls: type[Any], noted: bool) -> None:
    _require_backend(adapter_cls)
    result = check_feature_group_shape(make_run_group("ok"), input_data=_run_data(), adapter=adapter_cls())
    assert result.failures == (), result.failures
    assert any("checked by value only" in n for n in result.notes) is noted, result.notes


def test_root_group_run_notes_skipped_checks(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    monkeypatch.chdir(tmp_path)
    result = check_feature_group_shape(ListDirectoryFeatureGroup, input_data=TypedTestData({}), adapter=PandasAdapter())
    assert any("zero_rows" in n and "error_values" in n and "not run" in n for n in result.notes), result.notes


def test_assert_forwards_run_keywords() -> None:
    assert_feature_group_shape(make_toy_group(), input_data=_toy_data(), adapter=PythonDictAdapter())
    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_feature_group_shape(make_run_group("drops_output"), input_data=_run_data(), adapter=PythonDictAdapter())
    assert "outputs:" in str(excinfo.value)
    twin = Options(group={"rg_mode": "b"})
    with pytest.raises(pytest.fail.Exception) as twin_excinfo:
        assert_feature_group_shape(
            make_run_group("overwrites_input_in_mode_b", modes=True),
            input_data=_run_data(),
            adapter=PythonDictAdapter(),
            twin_options=twin,
        )
    assert "twins:" in str(twin_excinfo.value)


_NO_TWIN_NOTE = "twins: not checked: no second option set; pass twin_options"


@pytest.mark.parametrize(
    ("kind", "modes"), [("ok", False), ("filters_copy", False), ("ok", True)], ids=["plain", "filters_copy", "modes"]
)
def test_run_group_conforms(kind: str, modes: bool) -> None:
    result = check_feature_group_shape(
        make_run_group(kind, modes=modes), input_data=_run_data(), adapter=PythonDictAdapter()
    )
    assert result.failures == (), result.failures
    twin_notes = [n for n in result.notes if n.startswith("twins:")]
    assert twin_notes == ([] if modes else [_NO_TWIN_NOTE]), result.notes


def test_nondeterministic_group_suppresses_twins_with_a_note() -> None:
    group = make_run_group("nondeterministic", modes=True)
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures
    assert all(f.startswith("determinism:") for f in result.failures), result.failures
    assert "twins: not checked: the determinism check failed" in result.notes, result.notes


def test_failed_first_run_skips_the_twin_check() -> None:
    group = make_run_group("filters_in_place", modes=True)
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures
    assert all(f.startswith("outputs:") for f in result.failures), result.failures
    assert "twins: not checked: the first run failed" in result.notes, result.notes


def test_twin_whose_run_alone_raises_is_noted_not_failed() -> None:
    group = make_run_group("raises_in_mode_b", modes=True)
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures
    assert "twins: not checked: the run alone under the twin options raised" in result.notes, result.notes


def test_caller_twin_options_whose_run_alone_raises_fail_twins() -> None:
    result = check_feature_group_shape(
        make_run_group("raises_in_mode_b", modes=True),
        input_data=_run_data(),
        adapter=PythonDictAdapter(),
        twin_options=Options(group={"rg_mode": "b"}),
    )
    assert result.failures, result.notes
    assert all(f.startswith("twins:") for f in result.failures), result.failures
    assert any(f.startswith("twins: the run alone under twin_options raised:") for f in result.failures), (
        result.failures
    )


def test_framework_without_seed_frame_notes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(PythonDictFramework, "seed_frame", classmethod(lambda cls, data: None))
    result = check_feature_group_shape(
        make_run_group("ok", modes=True), input_data=_run_data(), adapter=PythonDictAdapter()
    )
    assert result.failures == (), result.failures
    assert "twins: not checked: PythonDictFramework has no seed_frame" in result.notes, result.notes


@pytest.mark.parametrize(
    ("kind", "twin_mode", "needle", "adapter_cls"),
    [
        (
            "caches_by_input",
            None,
            "twins: 'rg_out' under the twin options differs from its run alone",
            PythonDictAdapter,
        ),
        (
            "overwrites_input_in_mode_b",
            "b",
            "twins: input column 'rg_src' was changed in place under the twin options",
            PythonDictAdapter,
        ),
        (
            "overwrites_input_in_mode_b",
            "b",
            "twins: input column 'rg_src' was changed in place under the twin options",
            PandasAdapter,
        ),
        (
            "reassigns_input_in_mode_b",
            "b",
            "twins: input column 'rg_src' was changed in place under the twin options",
            PythonDictAdapter,
        ),
    ],
    ids=["caches", "overwrites_dict", "overwrites_pandas", "reassigns_dict"],
)
def test_twin_defect_fails_only_twins(kind: str, twin_mode: str | None, needle: str, adapter_cls: type[Any]) -> None:
    _require_backend(adapter_cls)
    twin = None if twin_mode is None else Options(group={"rg_mode": twin_mode})
    result = check_feature_group_shape(
        make_run_group(kind, modes=True), input_data=_run_data(), adapter=adapter_cls(), twin_options=twin
    )
    assert result.failures
    assert all(f.startswith("twins:") for f in result.failures), result.failures
    assert needle in result.failures, result.failures


@pytest.mark.parametrize("seed", [True, False], ids=["seed", "no_seed"])
def test_twin_options_that_match_no_name_fail_twins(seed: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if not seed:
        monkeypatch.setattr(PythonDictFramework, "seed_frame", classmethod(lambda cls, data: None))
    result = check_feature_group_shape(
        make_toy_group(),
        input_data=_toy_data(),
        adapter=PythonDictAdapter(),
        twin_options=Options(group={"mode": "unknown"}),
    )
    assert result.failures
    assert all(f.startswith("twins:") for f in result.failures), result.failures
    assert "twins: twin_options do not match 'toy_a'" in result.failures, result.failures


def _make_selection_group(
    blocked: str | None = None,
    single: bool = False,
    in_features: bool = False,
    as_set: bool = False,
    context: bool = False,
) -> type[Any]:
    """A group with options tw_a (x, y, z), tw_b (p, q) and optionally in_features; y under tw_a is blocked."""
    in_key = DefaultOptionKeys.in_features.value

    class SelectionGroup(FeatureGroup):
        PROPERTY_MAPPING = {
            **({in_key: PropertySpec("Inputs.", allowed_values=("in1", "in2"), default="in1")} if in_features else {}),
            "tw_a": PropertySpec(
                "A.",
                allowed_values=("x",) if single else ({"z", "y", "x"} if as_set else ("x", "y", "z")),
                default="x",
                context=context,
            ),
            "tw_b": PropertySpec("B.", allowed_values=("p",) if single else ("p", "q"), default="p"),
        }

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"tw_out"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            if blocked == "match" and options.get("tw_a") == "y":
                return False
            return bool(super().match_feature_group_criteria(feature_name, options, data_access_collection))

        @classmethod
        def supports_compute_framework(
            cls, feature_name: Any, options: Options, compute_framework: Any, *, part: str | None = None
        ) -> bool:
            if blocked == "route" and options.get("tw_a") == "y":
                return False
            return bool(super().supports_compute_framework(feature_name, options, compute_framework, part=part))

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            extra = {Feature("tw_missing")} if blocked == "input" and options.get("tw_a") == "y" else set()
            return {Feature("tw_src"), *extra}

        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            return _double_into(data, "tw_out", "tw_src")

    return SelectionGroup


_SELECTION_BASE = {"tw_a": "x", "tw_b": "p"}


@pytest.mark.parametrize(
    ("group_kwargs", "bound", "caller", "expected", "source"),
    [
        ({}, {}, None, {"tw_a": "y", "tw_b": "p"}, "auto"),
        ({}, {"tw_out": frozenset({"tw_a"})}, None, {"tw_a": "x", "tw_b": "q"}, "auto"),
        (
            {"in_features": True},
            {},
            None,
            {"in_features": "in1", "tw_a": "y", "tw_b": "p"},
            "auto",
        ),
        ({"blocked": "match"}, {}, None, {"tw_a": "z", "tw_b": "p"}, "auto"),
        ({"blocked": "route"}, {}, None, {"tw_a": "z", "tw_b": "p"}, "auto"),
        ({"blocked": "input"}, {}, None, {"tw_a": "z", "tw_b": "p"}, "auto"),
        ({"single": True}, {}, None, None, None),
        ({}, {}, Options(group={"tw_a": "zzz"}), {"tw_a": "zzz", "tw_b": "p"}, "caller"),
        ({"as_set": True}, {}, None, {"tw_a": "y", "tw_b": "p"}, "auto"),
        ({"held": "tuple"}, {}, None, {"tw_a": ("y",), "tw_b": "p"}, "auto"),
        ({"context": True}, {}, None, {"tw_a": "y", "tw_b": "p"}, "auto"),
    ],
    ids=[
        "base_value",
        "bound_key",
        "in_features",
        "no_match",
        "no_route",
        "input_problem",
        "no_candidate",
        "caller",
        "set_values",
        "sequence_values",
        "context_held",
    ],
)
def test_twin_selection(
    group_kwargs: dict[str, Any],
    bound: dict[str, frozenset[str]],
    caller: Options | None,
    expected: dict[str, Any] | None,
    source: str | None,
) -> None:
    """_twin_options returns (twin, source): source is "caller", "auto" or None when there is no twin."""
    kwargs = {k: v for k, v in group_kwargs.items() if k != "held"}
    group = _make_selection_group(**kwargs)
    base = Options(group=dict(_SELECTION_BASE))
    if group_kwargs.get("held") == "tuple":
        base = Options(group={**_SELECTION_BASE, "tw_a": ("x",)})
    if group_kwargs.get("context"):
        base = Options(group={"tw_b": "p"}, context={"tw_a": "x"})
    if group_kwargs.get("in_features"):
        base = Options(group={**_SELECTION_BASE, DefaultOptionKeys.in_features.value: "in1"})
    data = TypedTestData({"tw_src": (DataType.INT64, [1, 2, 3])})
    twin, found = fgs._twin_options(group, base, ["tw_out"], bound, caller, PythonDictAdapter(), data, None)
    assert found == source
    if expected is None:
        assert twin is None
        return
    assert twin is not None
    assert {key: twin.get(key) for key in expected} == expected
    if group_kwargs.get("context"):
        assert twin.context["tw_a"] == "y"
        assert "tw_a" not in twin.group


def test_caller_overlay_context_key_replaces_base_and_keeps_other_keys() -> None:
    base = Options(group={"tw_a": "x"}, context={"ctx": "base", "keep": "kept"})
    twin, source = fgs._twin_options(
        _make_selection_group(),
        base,
        ["tw_out"],
        {},
        Options(context={"ctx": "over"}),
        PythonDictAdapter(),
        TypedTestData({"tw_src": (DataType.INT64, [1])}),
        None,
    )
    assert source == "caller"
    assert twin is not None
    assert twin.context == {"ctx": "over", "keep": "kept"}
    assert twin.group == {"tw_a": "x"}


def test_missing_declared_input_fails_outputs_and_skips_run_checks() -> None:
    data = TypedTestData({"rg_src": (DataType.INT64, [1])})
    result = check_feature_group_shape(make_run_group(), input_data=data, adapter=PythonDictAdapter())
    assert result.failures
    assert all(f.startswith("outputs:") for f in result.failures), result.failures
    assert any("rg_label" in f for f in result.failures), result.failures


def test_requested_name_already_in_input_data_fails_outputs() -> None:
    data = TypedTestData(
        {
            "rg_src": (DataType.INT64, [1]),
            "rg_label": (DataType.STRING, ["alpha-secret"]),
            "rg_out": (DataType.INT64, [9]),
        }
    )
    result = check_feature_group_shape(make_run_group(), input_data=data, adapter=PythonDictAdapter())
    assert result.failures
    assert all(f.startswith("outputs:") for f in result.failures), result.failures


@pytest.mark.parametrize(
    ("kind", "prefix", "adapter_cls"),
    [
        ("drops_output", "outputs:", PythonDictAdapter),
        ("overwrites_input", "outputs:", PythonDictAdapter),
        ("overwrites_input_returns_copy", "outputs:", PythonDictAdapter),
        ("filters_in_place", "outputs:", PandasAdapter),
        ("wrong_type", "type:", PythonDictAdapter),
        ("wrong_type", "type:", PyArrowAdapter),
        ("wrong_type", "type:", PandasAdapter),
        ("narrow_type", "type:", PyArrowAdapter),
        ("narrow_type", "type:", PandasAdapter),
        ("narrow_type", "type:", PolarsAdapter),
        ("loses_schema_on_zero_rows", "zero_rows:", PyArrowAdapter),
        ("list_null_on_zero_rows", "zero_rows:", PolarsAdapter),
        ("input_retyped_on_zero_rows", "zero_rows:", PandasAdapter),
        ("input_retyped_both", "zero_rows:", PandasAdapter),
        ("input_widened_with_rows", "zero_rows:", PandasAdapter),
        ("part_retyped_on_zero_rows", "zero_rows:", PandasAdapter),
        ("iceberg_scan", "zero_rows:", IcebergAdapter),
        ("leaks_cell_in_error", "error_values:", PythonDictAdapter),
        ("nondeterministic", "determinism:", PythonDictAdapter),
        ("nondeterministic_part", "determinism:", PythonDictAdapter),
        ("part_in_one_run", "determinism:", PythonDictAdapter),
        ("plain_in_one_run", "determinism:", PythonDictAdapter),
    ],
)
def test_broken_run_group_fails_only_its_sub_check(kind: str, prefix: str, adapter_cls: type[Any]) -> None:
    _require_backend(adapter_cls)
    adapter = adapter_cls()
    if not adapter.is_available():
        pytest.skip(f"{adapter_cls.__name__} backend unavailable")
    with adapter:
        result = check_feature_group_shape(make_run_group(kind), input_data=_run_data(), adapter=adapter)
    assert not result.passed
    assert all(f.startswith(prefix) for f in result.failures), result.failures


@pytest.mark.parametrize(
    ("kind", "needle"),
    [
        ("grows_rows", "replaces_rows()"),
        ("shrinks_rows", "replaces_rows()"),
        ("filters_in_place", "the group changed the frame it received from 3 to 2 rows; return a new frame instead"),
        (
            "shrinks_input_returns_copy",
            "the group changed the frame it received from 3 to 2 rows; return a new frame instead",
        ),
    ],
)
def test_undeclared_row_count_change_is_named_once(kind: str, needle: str) -> None:
    result = check_feature_group_shape(make_run_group(kind), input_data=_run_data(), adapter=PythonDictAdapter())
    outputs = [f for f in result.failures if f.startswith("outputs:")]
    assert len(outputs) == 1, result.failures
    assert needle in outputs[0]
    assert len(result.failures) == 1, result.failures
    assert not any("was changed" in f for f in result.failures), result.failures


def test_run_that_shrinks_its_input_and_raises_reports_the_change_not_the_error() -> None:
    result = check_feature_group_shape(
        make_run_group("shrinks_input_then_raises"), input_data=_run_data(), adapter=PythonDictAdapter()
    )
    assert any(
        "the group changed the frame it received from 3 to 2 rows; return a new frame instead" in f
        for f in result.failures
    ), result.failures
    assert not any("run raised" in f for f in result.failures), result.failures


def test_run_that_changes_input_values_and_raises_reports_both() -> None:
    result = check_feature_group_shape(
        make_run_group("changes_input_values_then_raises"), input_data=_run_data(), adapter=PythonDictAdapter()
    )
    assert any("in place" in f for f in result.failures), result.failures
    assert any(f.startswith("outputs: run raised: ") and "broke after changing values" in f for f in result.failures), (
        result.failures
    )


def test_run_that_raises_without_touching_its_input_reports_the_error() -> None:
    result = check_feature_group_shape(
        make_run_group("raises_untouched"), input_data=_run_data(), adapter=PythonDictAdapter()
    )
    assert any(f.startswith("outputs: run raised: ") and "broke untouched" in f for f in result.failures), (
        result.failures
    )


def make_runtime_group(seen: list[Any], hook: str = "calculate", key: str = "rp_factor") -> type[FeatureGroup]:
    """A group with runtime key rp_factor, plain key rp_plain and group-only key rp_only."""

    class RuntimeGroup(FeatureGroup):
        PROPERTY_MAPPING = {
            "rp_factor": property_spec("Factor.", default=2, runtime=True),
            "rp_plain": property_spec("Plain.", default="p"),
            "rp_only": property_spec("Only.", default="g", context=False, group_only=True),
        }

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"rp_out"}

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature("toy_src")}

        @classmethod
        def return_data_type_rule(cls, feature: Feature) -> DataType | None:
            if hook != "type":
                return DataType.INT64
            seen.append(feature.options.get(key))
            return DataType.INT64 if feature.options.get(key) == 2 else DataType.STRING

        @classmethod
        def validate_input_features(cls, data: Any, features: Any) -> None:
            if hook == "validate":
                seen.append(next(iter(features.features)).options.get(key))

        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            if hook == "calculate":
                seen.append(features.runtime_parameter(key, next(iter(features.features))))
            return _double_into(data, "rp_out", "toy_src")

    return RuntimeGroup


@pytest.mark.parametrize(
    ("hook", "base", "expected"),
    [
        ("calculate", None, 2),
        ("calculate", Options(context={"rp_factor": 5}), 5),
        ("validate", Options(), 2),
        ("type", Options(), 2),
    ],
    ids=["default", "baseline", "validate_hook", "type_rule"],
)
def test_run_hooks_see_declared_defaults_and_baselines(hook: str, base: Options | None, expected: int) -> None:
    seen: list[Any] = []
    result = check_feature_group_shape(make_runtime_group(seen, hook=hook), base, input_data=_toy_data())
    assert result.failures == (), result.failures
    assert set(seen) == {expected}, seen


def make_default_reading_group(seen: list[Any], hook: str) -> type[FeatureGroup]:
    """One resolution hook records rp_mode and answers differently unless it reads the declared default."""

    class DefaultReadingGroup(FeatureGroup):
        PROPERTY_MAPPING = {"rp_mode": property_spec("Mode.", default="a")}

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"rp_out"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            if hook == "match":
                seen.append(options.get("rp_mode"))
                if options.get("rp_mode") != "a":
                    return False
            return super().match_feature_group_criteria(feature_name, options, data_access_collection)

        @classmethod
        def supports_compute_framework(
            cls, feature_name: Any, options: Options, compute_framework: Any, part: str | None = None
        ) -> bool:
            if hook != "route":
                return True
            seen.append(options.get("rp_mode"))
            return bool(options.get("rp_mode") == "a")

        @classmethod
        def output_parts(cls, feature_name: str, options: Options) -> tuple[str, ...] | None:
            if hook != "parts":
                return None
            seen.append(options.get("rp_mode"))
            return ("q",) if options.get("rp_mode") == "a" else ("p",)

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            if hook != "inputs":
                return {Feature("toy_src")}
            seen.append(options.get("rp_mode"))
            return {Feature("toy_src" if options.get("rp_mode") == "a" else "rp_missing")}

        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            return _double_into(data, "rp_out~q" if hook == "parts" else "rp_out", "toy_src")

    return DefaultReadingGroup


@pytest.mark.parametrize("hook", ["match", "route", "parts", "inputs"])
def test_resolution_hooks_see_no_declared_default_without_base_options(hook: str) -> None:
    seen: list[Any] = []
    group = make_default_reading_group(seen, hook)
    result = check_feature_group_shape(group, input_data=_toy_data(), require_run=True)
    assert set(seen) == {None}, seen
    explicit = check_feature_group_shape(group, Options(), input_data=_toy_data(), require_run=True)
    assert explicit.failures != ()
    assert result.failures == explicit.failures


_RUNTIME_IN_GROUP = (Options(group={"rp_factor": 5}), "'rp_factor' is a runtime parameter")
_GROUP_ONLY_IN_CONTEXT = (Options(context={"rp_only": "x"}), "'rp_only' is group-only")


@pytest.mark.parametrize(
    ("which", "argument", "with_data"),
    [("shape", "base_options", True), ("shape", "twin_options", False), ("result_types", "base_options", True)],
    ids=["base_options", "twin_options_without_input_data", "result_types"],
)
@pytest.mark.parametrize(
    ("options", "phrase"), [_RUNTIME_IN_GROUP, _GROUP_ONLY_IN_CONTEXT], ids=["runtime_in_group", "group_only"]
)
def test_a_key_in_the_refused_section_fails(
    which: str, argument: str, with_data: bool, options: Options, phrase: str
) -> None:
    kwargs: dict[str, Any] = {argument: options._fork()}
    if with_data:
        kwargs["input_data"] = _toy_data()
    result = _checker(which)(make_runtime_group([]), **kwargs)
    assert any(f.startswith("options:") and phrase in f and argument in f for f in result.failures), result.failures


def test_a_group_only_key_in_group_passes() -> None:
    result = check_feature_group_shape(make_runtime_group([]), Options(group={"rp_only": "x"}), input_data=_toy_data())
    assert result.failures == (), result.failures


def test_the_kit_places_keys_in_their_section() -> None:
    class RequiredRuntimeGroup(make_runtime_group([])):  # type: ignore[misc]
        PROPERTY_MAPPING = {
            "rp_factor": property_spec("Factor.", allowed_values=(2, 3), strict=True, runtime=True),
            "rp_plain": property_spec("Plain.", default="p"),
            "rp_context": property_spec("Context.", allowed_values=("a", "b"), default="a"),
            "rp_grouped": property_spec("Grouped.", allowed_values=("a", "b"), default="a", context=False),
        }

    base = fgs._base_options(RequiredRuntimeGroup)
    assert base is not None
    assert "rp_factor" in base.context and "rp_factor" not in base.group
    moved = fgs._with_value(RequiredRuntimeGroup, base, "rp_factor", 3)
    assert moved.context["rp_factor"] == 3 and "rp_factor" not in moved.group
    added = fgs._with_value(RequiredRuntimeGroup, Options(), "rp_factor", 3)
    assert added.context == {"rp_factor": 3} and not added.group, added
    held = fgs._with_value(RequiredRuntimeGroup, Options(context={"rp_plain": "p"}), "rp_plain", "q")
    assert held.context.get("rp_plain") == "q" and "rp_plain" not in held.group, held
    for start in (base, Options()):
        in_context = fgs._with_value(RequiredRuntimeGroup, start, "rp_context", "b")
        assert in_context.context.get("rp_context") == "b" and "rp_context" not in in_context.group, in_context
        in_group = fgs._with_value(RequiredRuntimeGroup, start, "rp_grouped", "b")
        assert in_group.group.get("rp_grouped") == "b" and "rp_grouped" not in in_group.context, in_group
    kept = fgs._with_value(RequiredRuntimeGroup, Options(group={"rp_context": "a"}), "rp_context", "b")
    assert kept.group == {"rp_context": "b"} and not kept.context, kept
    result = check_feature_group_shape(RequiredRuntimeGroup, input_data=_toy_data())
    assert result.failures == (), result.failures


_BoundCall = list[tuple[str, Any, frozenset[str]]]


def _make_bound_type_group(
    parts: tuple[str, ...] | None = None, kind_default: str | None = "a", calls: list[_BoundCall] | None = None
) -> type[FeatureGroup]:
    """Binds kind from the name; the type rule is INT64 only for the base name with kind "b"."""
    name = "toy_src__shapetype_b"
    defaults = None if kind_default is None else {"kind": kind_default}
    bound = make_name_bound_fg("ShapeTypeRule", __name__, "shapetype", ("kind",), defaults=defaults)

    class BoundTypeGroup(bound):  # type: ignore[valid-type, misc]
        OUTPUT_PARTS = parts

        @classmethod
        def return_data_type_rule(cls, feature: Feature) -> DataType | None:
            bound_to_base = str(feature.name) == name and feature.options.get("kind") == "b"
            return DataType.INT64 if bound_to_base else DataType.STRING

        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            """Writes only the part columns of a feature with requested parts, else the plain column."""
            if calls is not None:
                calls.append([(str(f.name), f.options.get("kind"), f.requested_parts) for f in features.features])
            for feature in features.features:
                columns = [f"{feature.name}~{p}" for p in sorted(feature.requested_parts)] or [str(feature.name)]
                for column in columns:
                    data = _double_into(data, column, "toy_src")
            return data

    return BoundTypeGroup


_BOUND = "toy_src__shapetype_b"


@pytest.mark.parametrize(
    ("requests", "parts", "kind_default", "expected_parts"),
    [
        ([f"{_BOUND}~p"], ("p",), "a", {"p"}),
        ([f"{_BOUND}~p"], ("p",), None, {"p"}),
        ([_BOUND, f"{_BOUND}~p"], ("p",), "a", {"p"}),
        ([f"{_BOUND}~p", f"{_BOUND}~q"], ("p", "q"), "a", {"p", "q"}),
        ([f"{_BOUND}~p"], ("*",), None, {"p"}),
    ],
    ids=["one_part", "required_bound_key", "base_and_part", "two_parts", "run_time_required_key"],
)
def test_part_requests_reach_the_group_as_one_base_feature(
    requests: list[str], parts: tuple[str, ...], kind_default: str | None, expected_parts: set[str]
) -> None:
    calls: list[_BoundCall] = []
    group = _make_bound_type_group(parts, kind_default, calls)
    result = check_feature_group_shape(group, requests=requests, input_data=_toy_data(), require_run=True)
    assert result.failures == (), result.failures
    assert calls
    assert all(call == [(_BOUND, "b", frozenset(expected_parts))] for call in calls), calls


def test_an_undeclared_tilde_name_reaches_the_hooks_whole() -> None:
    seen: dict[str, set[str]] = {"match": set(), "inputs": set(), "calculate": set()}

    class WholeNameGroup(FeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"toy_a~y"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            seen["match"].add(str(feature_name))
            return super().match_feature_group_criteria(feature_name, options, data_access_collection)

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            seen["inputs"].add(str(feature_name))
            return {Feature("toy_src")}

        @classmethod
        def calculate_feature(cls, data: Any, features: Any) -> Any:
            seen["calculate"].update(str(f.name) for f in features.features)
            return _double_into(data, "toy_a~y", "toy_src")

    result = check_feature_group_shape(WholeNameGroup, requests=["toy_a~y"], input_data=_toy_data(), require_run=True)
    assert result.failures == (), result.failures
    assert all("toy_a~y" in names and "toy_a" not in names for names in seen.values()), seen


def test_an_undeclared_part_request_fails_names() -> None:
    result = check_feature_group_shape(_make_bound_type_group(("p",)), requests=[f"{_BOUND}~q"])
    assert any(f.startswith("names:") and f"{_BOUND}~q" in f for f in result.failures), result.failures


def test_a_part_request_declaring_its_base_as_input_fails_inputs() -> None:
    received: set[str] = set()

    class SelfInputGroup(_make_bound_type_group(("p",))):  # type: ignore[misc]
        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            received.add(str(feature_name))
            return {Feature(_BOUND)}

    result = check_feature_group_shape(SelfInputGroup, requests=[f"{_BOUND}~p"])
    assert any(f.startswith("inputs:") and "declares itself as an input" in f for f in result.failures), result.failures
    assert received == {_BOUND}


def test_the_type_rule_sees_the_value_the_name_binds() -> None:
    name = "toy_src__shapetype_b"
    result = check_feature_group_shape(_make_bound_type_group(), Options(), requests=[name], input_data=_toy_data())
    assert result.failures == (), result.failures


def test_the_type_rule_reads_an_undeclared_part_name_whole() -> None:
    requested = f"{_BOUND}~x"
    group = _make_bound_type_group()
    assert fgs._expected_types(group, [requested], Options()) == {requested: DataType.STRING}


def test_run_reading_a_plain_key_as_runtime_parameter_lists_only_runtime_keys() -> None:
    result = check_feature_group_shape(make_runtime_group([], key="rp_plain"), input_data=_toy_data())
    expected = "'rp_plain' is not a declared runtime parameter of this step: ['rp_factor']"
    assert any(f.startswith("outputs: run raised: ") and expected in f for f in result.failures), result.failures


def test_in_place_change_carried_into_the_result_is_reported_once() -> None:
    result = check_feature_group_shape(
        make_run_group("overwrites_input_new_dict"), input_data=_run_data(), adapter=PythonDictAdapter()
    )
    changed = [f for f in result.failures if "input column 'rg_src' was changed" in f]
    assert len(changed) == 1, result.failures
    assert all(f.startswith("outputs:") for f in result.failures), result.failures


def test_removed_input_column_is_named_and_fails_only_outputs() -> None:
    result = check_feature_group_shape(
        make_run_group("removes_input_in_place"), input_data=_run_data(), adapter=PythonDictAdapter()
    )
    assert all(f.startswith("outputs:") for f in result.failures), result.failures
    assert "outputs: input column 'rg_label' was removed in place" in result.failures, result.failures


class _UnframeableAdapter(PythonDictAdapter):
    def from_typed(self, data: TypedTestData, arrow_types: Mapping[str, Any] | None = None) -> Any:
        raise RuntimeError("cannot frame")


@pytest.mark.parametrize("which", ["shape", "result_types"])
def test_frame_that_cannot_be_built_is_reported_not_raised(which: str) -> None:
    result = _checker(which)(make_run_group(), input_data=_run_data(), adapter=_UnframeableAdapter())
    assert result.failures, result.notes
    assert result.failures[0].startswith("outputs: run raised:"), result.failures


class _IsoTextAdapter(PythonDictAdapter):
    """Frames DATE values as ISO text, like an adapter whose computed columns hold text."""

    def from_typed(self, data: TypedTestData, arrow_types: Mapping[str, Any] | None = None) -> Any:
        columns = data.to_python_dict()
        dates = {n for n, t in data.types.items() if t == DataType.DATE}
        return {n: [v.isoformat() if n in dates and v is not None else v for v in vs] for n, vs in columns.items()}


@pytest.mark.parametrize(
    ("kind", "changed"),
    [("ok", None), ("restores_date", None), ("overwrites_input", "rg_src"), ("nulls_date", "rg_day")],
)
def test_pass_through_column_the_adapter_reads_back_differently_is_not_changed(kind: str, changed: str | None) -> None:
    columns: dict[str, Any] = {
        "rg_src": (DataType.INT64, [1, 2, 3]),
        "rg_label": _RUN_LABELS,
        "rg_day": (DataType.DATE, _DAYS),
    }
    data = TypedTestData(columns)
    result = check_feature_group_shape(make_run_group(kind), input_data=data, adapter=_IsoTextAdapter())
    if changed is None:
        assert result.failures == (), result.failures
        return
    assert all(f.startswith("outputs:") for f in result.failures), result.failures
    assert any(f"input column '{changed}' was changed" in f for f in result.failures), result.failures
    others = {"rg_src", "rg_day"} - {changed}
    assert not any(f"'{c}' was changed" in f for f in result.failures for c in others), result.failures


def test_list_directory_runs_on_pandas(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    (tmp_path / "a.txt").write_text("x")
    monkeypatch.chdir(tmp_path)
    result = check_feature_group_shape(ListDirectoryFeatureGroup, input_data=TypedTestData({}), adapter=PandasAdapter())
    assert result.failures == (), result.failures


def test_installed_packages_runs_on_pandas() -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    result = check_feature_group_shape(
        InstalledPackagesFeatureGroup, input_data=TypedTestData({}), adapter=PandasAdapter()
    )
    assert result.failures == (), result.failures


def _source_input_feature_case() -> tuple[type[FeatureGroup], Options, str, bool]:
    base = Options(group={DefaultOptionKeys.in_features: frozenset(["src_feature"])})
    return SourceInputFeature, base, "not applicable", True


def _toy_source_case() -> tuple[type[FeatureGroup], Options, str, bool]:
    pytest.importorskip("pyarrow")
    from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import ToySourceFG

    return ToySourceFG, Options(), "not applicable to source groups", False


@pytest.mark.parametrize("case", [_source_input_feature_case, _toy_source_case], ids=["source_input", "toy_source"])
def test_source_group_run_is_not_applicable(case: Callable[[], tuple[type[FeatureGroup], Options, str, bool]]) -> None:
    group, base, note, must_pass = case()
    result = check_feature_group_shape(
        group, base_options=base, input_data=TypedTestData({}), adapter=PythonDictAdapter()
    )
    if must_pass:
        assert result.passed, result.failures
    assert any(n.startswith("run:") and note in n for n in result.notes), result.notes
    assert not any(f.startswith("outputs:") for f in result.failures), result.failures


_SECRET_CELL = 987654


def _credential_variant(kind: str) -> type[FeatureGroup]:
    """A ToySourceFG variant, built per call so it does not register globally."""
    from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import (
        TOY_KEY,
        TOY_TOKEN,
        ToySourceFG,
    )
    from mloda.provider import CoreDeclineCode, SourceMatch

    if kind == "abort_secret":

        class AbortsWithSecret(ToySourceFG):
            @classmethod
            def find_sources(
                cls, route: Any, feature_name: str, options: Options, data_access_collection: Any
            ) -> list[SourceMatch]:
                if data_access_collection is None:
                    return []
                pw = data_access_collection.credentials["h1"]["token"]
                cls._abort(ValueError(f"login failed for {pw}"), code=CoreDeclineCode.POINTER_INVALID)
                return []

        return AbortsWithSecret

    if kind == "raises_secret":

        class RaisesWithSecret(ToySourceFG):
            @classmethod
            def match_credentials(cls, match: SourceMatch) -> Any:
                raise ValueError(f"bad {TOY_TOKEN}")

        return RaisesWithSecret

    if kind == "hidden":

        class HidesBinding(ToySourceFG):
            """Hides its credential binding by returning no credential."""

            @classmethod
            def match_credentials(cls, match: SourceMatch) -> Any:
                return None

        return HidesBinding

    if kind in ("optional_hidden", "optional_registered"):
        from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import ToyColumns

        class OptionalBinder(ToySourceFG):
            """One fixed source with or without the h1 slot; the slot is only held when registered."""

            @classmethod
            def find_sources(
                cls, route: Any, feature_name: str, options: Options, data_access_collection: Any
            ) -> list[SourceMatch]:
                dac = data_access_collection
                held = dac.credentials.get("h1") if dac else None
                access = ToyColumns({"toyfmt_col": [_SECRET_CELL]}, held)
                return [SourceMatch(source="toyfmt:optional", access=access)]

            if kind == "optional_hidden":

                @classmethod
                def match_credentials(cls, match: SourceMatch) -> Any:
                    return None

        return OptionalBinder

    class ReturnsSubMapping(ToySourceFG):
        @classmethod
        def match_credentials(cls, match: SourceMatch) -> Any:
            return match.access.credentials[TOY_KEY]

    return ReturnsSubMapping


def _credential_failures(result: Any) -> list[str]:
    return [f for f in result.failures if f.startswith("credentials:")]


@pytest.mark.parametrize(
    ("case", "flagged", "needles", "names_aborted"),
    [
        ("hidden_named", True, ["h1", "match_credentials", "'toyfmt_col'"], False),
        ("hidden_auto_handle", True, ["<unnamed>"], False),
        ("registered", False, [], False),
        ("sub_mapping", True, ["h1", "match_credentials"], False),
        ("abort_secret", False, [], True),
        ("raises_secret", True, ["raised"], False),
        ("optional_hidden", True, ["h1", "match_credentials", "'toyfmt_col'"], False),
        ("optional_registered", False, [], False),
        ("optional_unbound", False, [], False),
    ],
)
def test_source_credential_binding_shape(case: str, flagged: bool, needles: list[str], names_aborted: bool) -> None:
    pytest.importorskip("pyarrow")
    from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
    from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import (
        TOY_KEY,
        TOY_TOKEN,
        ToySourceFG,
        foreign_dac,
        toy_dac,
        toy_token_dac,
    )

    cell = {"toyfmt_col": [_SECRET_CELL]}
    if case.startswith("hidden"):
        group: type[FeatureGroup] = _credential_variant("hidden")
    elif case == "registered":
        group = ToySourceFG
    elif case == "optional_unbound":
        group = _credential_variant("optional_hidden")
    else:
        group = _credential_variant(case)
    if case == "hidden_auto_handle":
        dac = DataAccessCollection(credentials=[{TOY_KEY: cell}])
    elif case == "optional_unbound":
        dac = foreign_dac()
    elif case.endswith("_secret"):
        dac = toy_token_dac(h1=cell)
    else:
        dac = toy_dac(h1=cell)
    result = check_feature_group_shape(group, requests=["toyfmt_col"], data_access_collection=dac)
    failures = _credential_failures(result)
    assert len(failures) == (1 if flagged else 0), result.failures
    for needle in needles:
        assert needle in failures[0], failures
    names = [f for f in result.failures if f.startswith("names:")]
    if names_aborted:
        assert any("aborted" in f for f in names), result.failures
    else:
        assert not names, result.failures
    assert str(_SECRET_CELL) not in repr(result)
    assert TOY_TOKEN not in repr(result)


@pytest.mark.parametrize(
    "holder", ["itself", "mapping_value", "attribute", "toy_columns", "unrelated", "tuple_item", "lazy_mapping"]
)
def test_held_handles_finds_an_entry_held_by_identity(holder: str) -> None:
    pytest.importorskip("pyarrow")
    from types import SimpleNamespace

    from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import (
        ToyColumns,
        toy_dac,
    )

    dac = toy_dac(h1={"toyfmt_col": [1]}, h2={"toyfmt_col": [2]})
    entry = dac.credentials["h1"]

    class _LazyMapping(Mapping[str, Any]):
        def __getitem__(self, key: str) -> Any:
            return entry

        def __iter__(self) -> Iterator[str]:
            return iter(["k"])

        def __len__(self) -> int:
            return 1

    access: Any = {
        "tuple_item": ("path", entry),
        "lazy_mapping": _LazyMapping(),
        "itself": entry,
        "mapping_value": {"k": entry, "other": 1},
        "attribute": SimpleNamespace(credentials=entry),
        "toy_columns": ToyColumns({"toyfmt_col": [1]}, entry),
        "unrelated": {"toyfmt_col": [1], "copy": dict(entry)},
    }[holder]
    expected = [] if holder in ("unrelated", "lazy_mapping") else ["h1"]
    assert fgs._held_handles(dac, access) == expected


def test_pointer_only_claim_needs_no_match_credentials() -> None:
    pytest.importorskip("pyarrow")
    from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import (
        ToyOpenFG,
        toy_dac,
    )

    key = next(iter(ToyOpenFG.pointer_keys()))
    result = check_feature_group_shape(
        ToyOpenFG,
        base_options=Options({key: {"toyfmt_col": [1]}}),
        requests=["toyfmt_col"],
        data_access_collection=toy_dac(h1={"toyfmt_col": [1]}),
    )
    assert _credential_failures(result) == [], result.failures


def test_source_group_without_a_collection_notes_the_unchecked_binding() -> None:
    pytest.importorskip("pyarrow")
    from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import ToySourceFG

    source = [n for n in check_feature_group_shape(ToySourceFG).notes if n.startswith("credentials:")]
    assert len(source) == 1, source
    assert "data_access_collection" in source[0], source
    plain = check_feature_group_shape(make_toy_group())
    assert not any(n.startswith("credentials:") for n in plain.notes), plain.notes


def test_read_db_group_with_its_collection_passes_the_credential_check(tmp_path: Any) -> None:
    pytest.importorskip("pyarrow")
    from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
    from mloda_plugins.feature_group.input_data.db_sources.sqlite_fg import SqliteFG
    from tests.mixins.reader_feature_groups.format_file_writers import write_sqlite

    path = tmp_path / "shape.db"
    write_sqlite(path, {"shape_table": {"shape_sqlite_col": [1, 2]}})
    dac = DataAccessCollection(credentials={"db_handle": {"sqlite": str(path)}})
    result = check_feature_group_shape(SqliteFG, requests=["shape_sqlite_col"], data_access_collection=dac)
    assert _credential_failures(result) == [], result.failures
    assert not any(f.startswith("names:") for f in result.failures), result.failures


def _serve_with(
    make_implementation: Callable[..., type[Implementation[Any]]],
    group: type[FeatureGroup],
    kind: str,
    framework: type[ComputeFramework] = PythonDictFramework,
) -> type[Implementation[Any]]:
    run_group = make_run_group(kind)
    return make_implementation(group, framework, lambda _, data, features: run_group.calculate_feature(data, features))


def test_operation_group_conforms_with_serving_implementation(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    group = make_operation_group()
    _serve_with(make_implementation, group, "ok")
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures
    assert not any(n.startswith("run:") for n in result.notes), result.notes


@pytest.mark.parametrize(
    ("kind", "prefix"),
    [
        ("drops_output", "outputs:"),
        ("wrong_type", "type:"),
        ("leaks_cell_in_error", "error_values:"),
        ("nondeterministic", "determinism:"),
    ],
)
def test_broken_operation_group_fails_only_its_sub_check(
    make_implementation: Callable[..., type[Implementation[Any]]], kind: str, prefix: str
) -> None:
    group = make_operation_group()
    _serve_with(make_implementation, group, kind)
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert not result.passed
    assert all(f.startswith(prefix) for f in result.failures), result.failures
    assert not any("found no implementation" in f for f in result.failures), result.failures


def _record(
    kind: DivergenceKind, subtypes: frozenset[str] = frozenset(), outputs: frozenset[str] = frozenset()
) -> Divergence:
    return Divergence(
        kind=kind, cause=Cause.BACKEND, reason="stores ints as strings", subtypes=subtypes, outputs=outputs
    )


_TYPE = DivergenceKind.TYPE
_SUM = Options(group={"op_kind": "sum"})


@pytest.mark.parametrize(
    ("kind", "subtypes", "excused"),
    [
        (_TYPE, frozenset(), True),
        (DivergenceKind.GAP, frozenset(), False),
        (DivergenceKind.VALUE, frozenset(), False),
        (_TYPE, frozenset({"median"}), False),
        (_TYPE, frozenset({"sum"}), True),
    ],
    ids=["type", "gap_does_not_excuse", "value_does_not_excuse", "other_subtype", "matching_subtype"],
)
def test_implementation_record_excuses_a_type_failure(
    make_implementation: Callable[..., type[Implementation[Any]]],
    kind: DivergenceKind,
    subtypes: frozenset[str],
    excused: bool,
) -> None:
    group = make_operation_group(subtypes=bool(subtypes))
    setattr(_serve_with(make_implementation, group, "wrong_type"), "divergences", (_record(kind, subtypes),))
    base = _SUM if subtypes else None
    result = check_feature_group_shape(group, base, input_data=_run_data(), adapter=PythonDictAdapter())
    if excused:
        assert result.failures == (), result.failures
        assert any(n.startswith("type: ") and "stores ints as strings" in n for n in result.notes), result.notes
    else:
        assert result.failures
        assert all(f.startswith("type:") for f in result.failures), result.failures


def test_group_record_excuses_a_type_failure() -> None:
    group = make_run_group("wrong_type")
    setattr(group, "DIVERGENCES", (_record(_TYPE),))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures
    assert any(n.startswith("type: ") and "stores ints as strings" in n for n in result.notes), result.notes


@pytest.mark.parametrize(
    ("outputs", "requests", "excused"),
    [
        (frozenset({"a"}), None, True),
        (frozenset({"a"}), ["rg_out~a"], True),
        (frozenset({"b"}), ["rg_out~a"], False),
    ],
    ids=["part_record_whole_request", "part_record_part_request", "other_part_record_part_request"],
)
def test_part_record_excuses_a_zero_row_type_change(
    outputs: frozenset[str], requests: list[str] | None, excused: bool
) -> None:
    group = make_run_group(
        "part_retyped_on_zero_rows",
        output_parts=("a", "b"),
    )
    setattr(group, "DIVERGENCES", (_record(_TYPE, outputs=outputs),))
    result = check_feature_group_shape(group, requests=requests, input_data=_run_data(), adapter=PandasAdapter())
    needle = "column 'rg_out~a' changes type on zero rows"
    if excused:
        assert result.failures == (), result.failures
        assert any(needle in n and "stores ints as strings" in n for n in result.notes), result.notes
    else:
        assert result.failures == (f"zero_rows: {needle}",), result.failures


@pytest.mark.parametrize(
    ("records", "excused"),
    [
        ((_TYPE,), True),
        ((DivergenceKind.GAP,), False),
        ((DivergenceKind.GAP, _TYPE), True),
    ],
    ids=["type", "gap_does_not_excuse", "gap_listed_before_type"],
)
def test_only_a_type_record_excuses_an_exact_mismatch_on_pyarrow(
    records: tuple[DivergenceKind, ...], excused: bool
) -> None:
    _require_backend(PyArrowAdapter)
    group = make_run_group("wrong_type")
    setattr(group, "DIVERGENCES", tuple(_record(k) for k in records))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PyArrowAdapter())
    if excused:
        assert result.failures == (), result.failures
        assert any(n.startswith("type: ") and "stores ints as strings" in n for n in result.notes), result.notes
    else:
        assert any(f.startswith("type:") for f in result.failures), result.failures


def test_type_record_is_never_stale_on_an_untyped_adapter(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    group = make_operation_group()
    setattr(_serve_with(make_implementation, group, "ok"), "divergences", (_record(_TYPE),))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert not any("stale" in f for f in result.failures), result.failures


def test_stale_type_record_on_a_typed_framework_fails(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    _require_backend(PyArrowAdapter)
    from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable

    group = make_operation_group()
    setattr(_serve_with(make_implementation, group, "ok", PyArrowTable), "divergences", (_record(_TYPE),))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PyArrowAdapter())
    assert any(f.startswith("type:") and "stale" in f for f in result.failures), result.failures


def test_unneeded_group_type_record_on_a_typed_framework_notes_once() -> None:
    _require_backend(PyArrowAdapter)
    group = make_run_group("ok")
    setattr(group, "DIVERGENCES", (_record(_TYPE),))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PyArrowAdapter())
    assert result.failures == (), result.failures
    assert len([n for n in result.notes if n.startswith("type: ") and "does not need" in n]) == 1, result.notes


@pytest.mark.parametrize("record", [_TYPE, DivergenceKind.GAP], ids=["type", "gap_does_not_excuse"])
def test_zero_rows_only_type_record_excuses_and_is_not_stale(
    make_implementation: Callable[..., type[Implementation[Any]]], record: DivergenceKind
) -> None:
    _require_backend(PyArrowAdapter)
    from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable

    group = make_operation_group()
    impl = _serve_with(make_implementation, group, "loses_schema_on_zero_rows", PyArrowTable)
    setattr(impl, "divergences", (_record(record),))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PyArrowAdapter())
    if record is _TYPE:
        assert result.failures == (), result.failures
        assert any(n.startswith("type: ") and "stores ints as strings" in n for n in result.notes), result.notes
    else:
        assert result.failures
        assert all(f.startswith("zero_rows:") for f in result.failures), result.failures


@pytest.mark.parametrize(
    ("kind", "prefix", "adapter_cls"),
    [
        ("wrong_type", "type:", PythonDictAdapter),
        ("wrong_type", "type:", PyArrowAdapter),
        ("drops_output", "outputs:", PythonDictAdapter),
        ("overwrites_input_returns_copy", "outputs:", PythonDictAdapter),
        ("loses_schema_on_zero_rows", None, PyArrowAdapter),
        ("leaks_cell_in_error", None, PythonDictAdapter),
        ("nondeterministic", None, PythonDictAdapter),
        ("ok", None, PythonDictAdapter),
    ],
)
def test_result_type_check_reports_only_run_and_type_failures(
    kind: str, prefix: str | None, adapter_cls: type[Any]
) -> None:
    _require_backend(adapter_cls)
    result = fgs.check_feature_group_result_types(make_run_group(kind), input_data=_run_data(), adapter=adapter_cls())
    assert result.check == "feature_group_result_types"
    if prefix is None:
        assert result.failures == (), result.failures
    else:
        assert result.failures
        assert all(f.startswith(prefix) for f in result.failures), result.failures


@pytest.mark.parametrize(
    ("case", "require_run"),
    [
        ("not_a_group", False),
        ("string_requests", False),
        ("empty_requests", False),
        ("malformed_rule", False),
        ("rule_excluded", False),
        ("rule_excluded", True),
    ],
)
def test_result_type_check_error_paths_carry_its_check_name(case: str, require_run: bool) -> None:
    group = (
        make_run_group("ok", rule={PandasDataFrame})
        if case == "rule_excluded"
        else make_run_group("ok")
        if case == "empty_requests"
        else make_broken_declaration(
            "rule_list" if case == "malformed_rule" else "not_a_group" if case == "not_a_group" else "version_empty"
        )
    )
    requests: Any = "x" if case == "string_requests" else [] if case == "empty_requests" else None
    result = fgs.check_feature_group_result_types(
        group, input_data=_run_data(), adapter=PythonDictAdapter(), requests=requests, require_run=require_run
    )
    assert result.check == "feature_group_result_types"
    if case == "rule_excluded":
        excluded = "run: PythonDictFramework excluded by compute_framework_rule"
        assert (excluded in result.notes) is not require_run, result
        assert any(f.startswith("run:") for f in result.failures) is require_run, result.failures
    else:
        assert result.failures, result
    if case == "string_requests":
        assert any("requests must be a sequence of names, not a string" in f for f in result.failures), result.failures
    if case == "empty_requests":
        assert any(f.startswith("names:") for f in result.failures), result.failures
    if case == "malformed_rule":
        assert "run: not run (compute_framework_rule is malformed)" in result.notes, result.notes


@pytest.mark.parametrize("other_framework", [None, PandasDataFrame])
def test_operation_group_without_serving_implementation_notes_run_skipped(
    make_implementation: Callable[..., type[Implementation[Any]]], other_framework: type[ComputeFramework] | None
) -> None:
    group = make_operation_group()
    if other_framework is not None:
        make_implementation(group, other_framework, lambda _, data, features: data)
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures
    assert f"run: no implementation of {group.__name__} serves PythonDictFramework" in result.notes, result.notes


class _UnavailableAdapter(PythonDictAdapter):
    def is_available(self) -> bool:
        return False


def test_framework_excluded_by_rule_notes_run_skipped() -> None:
    group = make_run_group("drops_output", rule={PandasDataFrame})
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures
    assert "run: PythonDictFramework excluded by compute_framework_rule" in result.notes, result.notes


@pytest.mark.parametrize("broken", ["rule_set_of_int", "rule_list", "rule_frozenset", "rule_raises"])
def test_malformed_rule_skips_run_with_declaration_failure(broken: str) -> None:
    group = make_broken_declaration(broken)
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert any(f.startswith("declaration:") and "compute_framework_rule" in f for f in result.failures), result.failures
    assert "run: not run (compute_framework_rule is malformed)" in result.notes, result.notes
    if broken == "rule_list":
        assert any("got list" in f for f in result.failures), result.failures


def test_unavailable_adapter_notes_run_skipped() -> None:
    result = check_feature_group_shape(
        make_run_group("drops_output"), input_data=_run_data(), adapter=_UnavailableAdapter()
    )
    assert result.failures == (), result.failures
    assert "run: PythonDictFramework is not available" in result.notes, result.notes


@pytest.mark.parametrize("parts", [None, ("*",), ("a", "b")])
def test_part_writing_run_group_conforms(parts: tuple[str, ...] | None) -> None:
    group = make_run_group("parts_ok", output_parts=parts)
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures


@pytest.mark.parametrize(
    ("parts", "requests"),
    [(None, None), (("*",), None), (("*",), ["rg_out~a"])],
    ids=["undeclared", "run_time", "run_time_part_request"],
)
def test_run_time_part_count_passes_zero_rows(parts: tuple[str, ...] | None, requests: list[str] | None) -> None:
    group = make_run_group("parts_count_dependent", output_parts=parts)
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter(), requests=requests)
    assert result.failures == (), result.failures


@pytest.mark.parametrize(
    ("kind", "requests", "prefix", "phrase"),
    [
        ("parts_count_dependent", None, "zero_rows:", "rg_out~b"),
        ("parts_never_b", None, "outputs:", "declared part 'rg_out~b' is missing from the result"),
        ("parts_count_dependent", ["rg_out~a"], "zero_rows:", "column names differ"),
    ],
    ids=["count_dependent", "never_b", "count_dependent_part_request"],
)
def test_concrete_declared_parts_fail_only_their_sub_check(
    kind: str, requests: list[str] | None, prefix: str, phrase: str
) -> None:
    group = make_run_group(kind, output_parts=("a", "b"))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter(), requests=requests)
    assert not result.passed
    assert all(f.startswith(prefix) for f in result.failures), result.failures
    assert any(phrase in f for f in result.failures), result.failures


@pytest.mark.parametrize(
    ("parts", "requests"),
    [(None, None), (("a", "b"), None), (("a", "b"), ["rg_out~a"])],
    ids=["whole_request_undeclared", "whole_request_declared", "part_request"],
)
def test_part_of_another_type_passes(parts: tuple[str, ...] | None, requests: list[str] | None) -> None:
    group = make_run_group("wrong_type_part", output_parts=parts)
    result = check_feature_group_shape(group, requests=requests, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures


def test_declared_name_with_tilde_has_no_parts_of_its_own() -> None:
    group = make_run_group("writes_names", output_parts=("a", "b"), names=frozenset({"rg~a", "rg~b"}))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert not any("declared part" in f for f in result.failures), result.failures


def test_separate_tilde_name_does_not_count_as_writing_its_prefix() -> None:
    group = make_run_group("parts_never_b", names=frozenset({"rg_out", "rg_out~a"}))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert "outputs: 'rg_out' is missing from the result" in result.failures, result.failures


def test_plain_column_without_part_columns_satisfies_concrete_parts() -> None:
    group = make_run_group("plain_only", output_parts=("a", "b"))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert not any(f.startswith("outputs:") for f in result.failures), result.failures


def test_zero_rows_failure_does_not_echo_unmapped_columns() -> None:
    result = check_feature_group_shape(
        make_run_group("pivot_extra"), input_data=_run_data(), adapter=PythonDictAdapter()
    )
    assert any(f.startswith("zero_rows:") for f in result.failures), result.failures
    assert not any("alpha-secret" in f for f in result.failures), result.failures


def test_input_column_with_a_part_name_cannot_fake_an_output() -> None:
    data = TypedTestData(
        {
            "rg_src": (DataType.INT64, [1, 2, 3]),
            "rg_label": (DataType.STRING, ["alpha-secret", "beta-secret", "gamma-secret"]),
            "rg_out~x": (DataType.STRING, ["x", "y", "z"]),
        }
    )
    result = check_feature_group_shape(make_run_group("drops_output"), input_data=data, adapter=PythonDictAdapter())
    assert any(f.startswith("outputs:") and "rg_out" in f for f in result.failures), result.failures
    assert not any(f.startswith("type:") for f in result.failures), result.failures


def _decline(impl: type[Implementation[Any]], calls: list[tuple[str, str | None]], *, raises: bool = False) -> None:
    def accepts(cls: Any, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        calls.append((feature_name, part))
        if raises:
            raise RuntimeError("accepts exploded")
        return False

    setattr(impl, "accepts", classmethod(accepts))


def _recording(
    make_implementation: Callable[..., type[Implementation[Any]]], group: type[FeatureGroup], ran: list[int]
) -> type[Implementation[Any]]:
    run_group = make_run_group("ok")

    def calculate(_: Any, data: Any, features: Any) -> Any:
        ran.append(1)
        return run_group.calculate_feature(data, features)

    return make_implementation(group, PythonDictFramework, calculate)


VARIANT_RECORD = Divergence(kind=DivergenceKind.VARIANT, cause=Cause.BACKEND, variant="v", reason="variant changed")
SUM = Options(group={"op_kind": "sum"})


@pytest.mark.parametrize("how", ["accepts", "supported"])
def test_declined_name_notes_run_skipped_and_does_not_run(
    make_implementation: Callable[..., type[Implementation[Any]]], how: str
) -> None:
    group = make_operation_group(subtypes=True)
    ran: list[int] = []
    impl = _recording(make_implementation, group, ran)
    if how == "accepts":
        _decline(impl, [])
    else:
        setattr(impl, "supported", frozenset({"median"}))
    result = check_feature_group_shape(group, SUM, input_data=_run_data(), adapter=PythonDictAdapter())
    assert result.failures == (), result.failures
    notes = [n for n in result.notes if n.startswith("run:") and "rg_out" in n]
    assert notes, result.notes
    assert group.__name__ in notes[0] and "PythonDictFramework" in notes[0], notes
    assert ran == []


@pytest.mark.parametrize("require_run", [False, True])
def test_raising_accepts_is_a_run_failure_and_does_not_run(
    make_implementation: Callable[..., type[Implementation[Any]]], require_run: bool
) -> None:
    group = make_operation_group()
    ran: list[int] = []
    _decline(_recording(make_implementation, group, ran), [], raises=True)
    result = check_feature_group_shape(
        group, input_data=_run_data(), adapter=PythonDictAdapter(), require_run=require_run
    )
    assert any(f.startswith("run:") and "accepts exploded" in f for f in result.failures), result.failures
    assert any(group.__name__ in f for f in result.failures), result.failures
    assert ran == []


def test_partial_decline_still_checks_the_other_name(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    group = make_operation_group(names=frozenset({"rg_a", "rg_b"}))

    def accepts(cls: Any, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        return feature_name != "rg_a"

    impl = make_implementation(group, PythonDictFramework, lambda _, data, features: data)
    setattr(impl, "accepts", classmethod(accepts))
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert any(n.startswith("run:") and "rg_a" in n for n in result.notes), result.notes
    assert any(f.startswith("outputs:") and "'rg_b'" in f for f in result.failures), result.failures
    assert not any("'rg_a'" in f for f in result.failures), result.failures


def test_unallowed_implementation_variant_notes_run_skipped_and_allowed_one_runs(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    group = make_operation_group(variants=frozenset({"v"}))
    ran: list[int] = []
    setattr(_recording(make_implementation, group, ran), "divergences", (VARIANT_RECORD,))
    blocked = check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert blocked.failures == (), blocked.failures
    assert any(n.startswith("run:") and "allow_variants" in n for n in blocked.notes), blocked.notes
    assert ran == []
    allowing = Options(group={str(DefaultOptionKeys.allow_variants): "v"})
    allowed = check_feature_group_shape(group, allowing, input_data=_run_data(), adapter=PythonDictAdapter())
    assert allowed.failures == (), allowed.failures
    assert not any(n.startswith("run:") for n in allowed.notes), allowed.notes
    assert ran != []


def test_undeclared_part_name_reaches_accepts_whole(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    group = make_operation_group(names=frozenset({"rg_out~0"}))
    calls: list[tuple[str, str | None]] = []
    _decline(make_implementation(group, PythonDictFramework, lambda _, data, features: data), calls)
    check_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert ("rg_out~0", None) in calls, calls


def _case_no_implementation(mi: Callable[..., type[Implementation[Any]]]) -> tuple[type[FeatureGroup], Any]:
    return make_operation_group(), PythonDictAdapter()


def _case_route_block(mi: Callable[..., type[Implementation[Any]]]) -> tuple[type[FeatureGroup], Any]:
    group = make_operation_group()
    _decline(_serve_with(mi, group, "ok"), [])
    return group, PythonDictAdapter()


def _case_rule_excluded(mi: Callable[..., type[Implementation[Any]]]) -> tuple[type[FeatureGroup], Any]:
    return make_run_group("drops_output", rule={PandasDataFrame}), PythonDictAdapter()


def _case_unavailable(mi: Callable[..., type[Implementation[Any]]]) -> tuple[type[FeatureGroup], Any]:
    return make_run_group("drops_output"), _UnavailableAdapter()


@pytest.mark.parametrize(
    ("require_run", "case", "fails_when_required", "phrase"),
    [
        pytest.param(False, _case_no_implementation, True, "", id="no_implementation-optional"),
        pytest.param(True, _case_no_implementation, True, "", id="no_implementation-required"),
        pytest.param(False, _case_route_block, True, "", id="route_block-optional"),
        pytest.param(True, _case_route_block, True, "", id="route_block-required"),
        pytest.param(True, _case_rule_excluded, True, "compute_framework_rule", id="rule_excluded-required"),
        pytest.param(True, _case_unavailable, False, "", id="unavailable-required"),
    ],
)
def test_skipped_run_is_a_note_unless_required(
    make_implementation: Callable[..., type[Implementation[Any]]],
    require_run: bool,
    case: Callable[..., tuple[type[FeatureGroup], Any]],
    fails_when_required: bool,
    phrase: str,
) -> None:
    group, adapter = case(make_implementation)
    result = check_feature_group_shape(group, input_data=_run_data(), adapter=adapter, require_run=require_run)
    if require_run and fails_when_required:
        assert any(f.startswith("run:") and phrase in f for f in result.failures), result.failures
    else:
        assert result.failures == (), result.failures
        assert any(n.startswith("run:") for n in result.notes), result.notes


@pytest.mark.parametrize(
    "make",
    [make_operation_group, functools.partial(make_run_group, "drops_output", {PandasDataFrame})],
    ids=["no_implementation", "rule_excluded"],
)
def test_assert_fails_on_skipped_run_unless_run_not_required(make: Callable[[], type[FeatureGroup]]) -> None:
    group = make()
    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter())
    assert "run:" in str(excinfo.value)
    assert_feature_group_shape(group, input_data=_run_data(), adapter=PythonDictAdapter(), require_run=False)


def test_encoding_feature_group_part_columns_are_found_on_pandas() -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from mloda_plugins.feature_group.experimental.sklearn.encoding.base import EncodingFeatureGroup
    from mloda_plugins.feature_group.experimental.sklearn.encoding.pandas import PandasEncoding  # noqa: F401

    base = Options(
        group={EncodingFeatureGroup.ENCODER_TYPE: "onehot", DefaultOptionKeys.in_features: frozenset(["cat"])}
    )
    data = TypedTestData({"cat": (DataType.STRING, ["a", "b", "c", "a"])})
    result = check_feature_group_shape(EncodingFeatureGroup, base, input_data=data, adapter=PandasAdapter())
    assert not any(f.startswith(("outputs:", "determinism:")) for f in result.failures), result.failures
    assert not any(n.startswith("run:") for n in result.notes), result.notes


_RouteCase = tuple[type[FeatureGroup], str, Options, Literal["routed", "capability", "variant", "raised", "aborted"]]
_RAISED_TEXT = {"raised": ("accepts exploded", RuntimeError), "aborted": ("match aborted", ValueError)}
_MakeImpl = Callable[..., type[Implementation[Any]]]


def _route_routed(mi: _MakeImpl) -> _RouteCase:
    group = make_operation_group()
    _serve_with(mi, group, "ok")
    return group, "rg_out", Options(), "routed"


def _route_accepts_declines(mi: _MakeImpl) -> _RouteCase:
    group, _ = _case_route_block(mi)
    return group, "rg_out", Options(), "capability"


def _route_subtype_unsupported(mi: _MakeImpl) -> _RouteCase:
    group = make_operation_group(subtypes=True)
    setattr(_serve_with(mi, group, "ok"), "supported", frozenset({"median"}))
    return group, "rg_out", SUM, "capability"


def _route_variant_unallowed(mi: _MakeImpl) -> _RouteCase:
    group = make_operation_group(variants=frozenset({"v"}))
    setattr(_serve_with(mi, group, "ok"), "divergences", (VARIANT_RECORD,))
    return group, "rg_out", Options(), "variant"


def _route_variant_allowed(mi: _MakeImpl) -> _RouteCase:
    group = make_operation_group(variants=frozenset({"v"}))
    setattr(_serve_with(mi, group, "ok"), "divergences", (VARIANT_RECORD,))
    return group, "rg_out", Options(group={str(DefaultOptionKeys.allow_variants): "v"}), "routed"


def _part_impl(mi: _MakeImpl, group: type[FeatureGroup]) -> None:
    def accepts(cls: Any, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        return feature_name == "rg_out" and part != "b"

    setattr(_serve_with(mi, group, "ok"), "accepts", classmethod(accepts))


def _route_part_routed(mi: _MakeImpl) -> _RouteCase:
    group = make_operation_group(output_parts=("a", "b"))
    _part_impl(mi, group)
    return group, "rg_out~a", Options(), "routed"


def _route_part_declined(mi: _MakeImpl) -> _RouteCase:
    group = make_operation_group(output_parts=("a", "b"))
    _part_impl(mi, group)
    return group, "rg_out~b", Options(), "capability"


def _exact_call_impl(mi: _MakeImpl, group: type[FeatureGroup], *, routes: bool) -> None:
    def accepts(cls: Any, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        return (feature_name == "rg_out~x" and part is None) == routes

    setattr(_serve_with(mi, group, "ok"), "accepts", classmethod(accepts))


def _route_undeclared_part_routed(mi: _MakeImpl) -> _RouteCase:
    group = make_operation_group(names=frozenset({"rg_out~x"}))
    _exact_call_impl(mi, group, routes=True)
    return group, "rg_out~x", Options(), "routed"


def _route_undeclared_part_declined(mi: _MakeImpl) -> _RouteCase:
    group = make_operation_group(names=frozenset({"rg_out~x"}))
    _exact_call_impl(mi, group, routes=False)
    return group, "rg_out~x", Options(), "capability"


_PART_B_VARIANT = Divergence(
    kind=DivergenceKind.VARIANT, cause=Cause.BACKEND, variant="v", reason="variant changed", outputs=frozenset({"b"})
)


def _part_variant_group(mi: _MakeImpl) -> type[FeatureGroup]:
    group = make_operation_group(variants=frozenset({"v"}), output_parts=("a", "b"))
    setattr(_serve_with(mi, group, "ok"), "divergences", (_PART_B_VARIANT,))
    return group


def _route_part_variant_routed(mi: _MakeImpl) -> _RouteCase:
    return _part_variant_group(mi), "rg_out~a", Options(), "routed"


def _route_part_variant_blocked(mi: _MakeImpl) -> _RouteCase:
    return _part_variant_group(mi), "rg_out~b", Options(), "variant"


def _route_matched_options(mi: _MakeImpl) -> _RouteCase:
    base = make_operation_group()

    class Marking(base):  # type: ignore[valid-type, misc]
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            matched = super().match_feature_group_criteria(feature_name, options, data_access_collection)
            if matched:
                options.add_to_group("probed", "yes")
            return bool(matched)

    def accepts(cls: Any, feature_name: str, options: Options, *, part: str | None = None) -> bool:
        return bool(options.get("probed") == "yes")

    setattr(_serve_with(mi, Marking, "ok"), "accepts", classmethod(accepts))
    return Marking, "rg_out", Options(), "routed"


def _route_raising_accepts(mi: _MakeImpl) -> _RouteCase:
    group = make_operation_group()
    _decline(_serve_with(mi, group, "ok"), [], raises=True)
    return group, "rg_out", Options(), "raised"


def _route_aborting_match(mi: _MakeImpl) -> _RouteCase:
    base = make_operation_group()

    class Aborting(base):  # type: ignore[valid-type, misc]
        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            raise escalate_match_abort(ValueError("match aborted"))

    _serve_with(mi, Aborting, "ok")
    return Aborting, "rg_out", Options(), "aborted"


@pytest.mark.parametrize(
    "case",
    [
        _route_routed,
        _route_accepts_declines,
        _route_subtype_unsupported,
        _route_variant_unallowed,
        _route_variant_allowed,
        _route_part_routed,
        _route_part_declined,
        _route_undeclared_part_routed,
        _route_undeclared_part_declined,
        _route_part_variant_routed,
        _route_part_variant_blocked,
        _route_matched_options,
        _route_raising_accepts,
        _route_aborting_match,
    ],
)
def test_route_block_agrees_with_the_planner(
    make_implementation: _MakeImpl, case: Callable[[_MakeImpl], _RouteCase]
) -> None:
    group, name, options, expected = case(make_implementation)
    block, raised = _route_block(group, PythonDictAdapter(), name, options._fork())
    accessible: dict[type[FeatureGroup], set[type[ComputeFramework]]] = {group: {PythonDictFramework}}
    feature = Feature(name, options=options._fork())
    if expected in _RAISED_TEXT:
        text, error_type = _RAISED_TEXT[expected]
        assert raised is not None
        assert text in raised
        assert block is None
        with pytest.raises(error_type, match=text):
            IdentifyFeatureGroupClass.evaluate(feature, accessible, None)
        return
    result = IdentifyFeatureGroupClass.evaluate(feature, accessible, None)
    assert raised is None
    routed = PythonDictFramework in result.identified.get(group, set())
    assert routed == (expected == "routed")
    assert (block is None) == routed
    if not routed:
        assert result.eliminations[group].stage == expected
        assert block is not None
        assert ("is not routed" if expected == "capability" else "allow_variants") in block


def make_aborting_group() -> type[FeatureGroup]:
    class AbortingGroup(FeatureGroup):
        PROPERTY_MAPPING = {
            "ab_mode": PropertySpec("Required mode.", allowed_values=("a", "b")),
            "ab_strict": PropertySpec("Strict mode.", allowed_values=("a", "b"), strict_validation=True),
        }

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"ab_a"}

        @classmethod
        def match_feature_group_criteria(
            cls, feature_name: Any, options: Options, data_access_collection: Any = None
        ) -> bool:
            raise escalate_match_abort(ValueError("match aborted"))

    return AbortingGroup


@pytest.mark.parametrize(
    ("prefix", "needle"),
    [
        ("names:", "does not match it"),
        ("foreign:", "carries no decline code"),
        ("required:", "no rejection recorded"),
        ("strict:", "lacks code option_value_rejected"),
    ],
)
def test_escalated_match_abort_is_a_failure_not_a_raise(prefix: str, needle: str) -> None:
    result = check_feature_group_shape(make_aborting_group())
    ours = [f for f in result.failures if f.startswith(prefix)]
    assert ours, result.failures
    assert all("match aborted" in f for f in ours), ours
    assert not any(needle in f for f in ours), ours


def _scaling_group() -> type[FeatureGroup]:
    pytest.importorskip("sklearn")
    from mloda_plugins.feature_group.experimental.sklearn.scaling.base import ScalingFeatureGroup

    return ScalingFeatureGroup


@pytest.mark.parametrize(
    ("factory", "options", "request_name", "token"),
    [
        pytest.param(make_name_path_group, Options(group={"mode": "fast"}), "x__tt_slow", "encodes 'slow'", id="toy"),
        pytest.param(
            _scaling_group, Options(group={"scaler_type": "minmax"}), "x__standard_scaled", "standard", id="scaling"
        ),
    ],
)
def test_name_path_request_contradicting_the_options_reports_the_abort(
    factory: Callable[[], type[FeatureGroup]], options: Options, request_name: str, token: str
) -> None:
    result = check_feature_group_shape(factory(), options, requests=[request_name])
    assert any(f.startswith("names:") and token in f for f in result.failures), result.failures
    assert not any("does not match it" in f for f in result.failures), result.failures


@pytest.mark.parametrize(
    ("option", "spec", "marker", "handle"),
    [
        (
            "pii_key_env",
            PropertySpec("Name of the environment variable holding the key.", default="PII_KEY"),
            "environment variable",
            "pii_key_handle",
        ),
        ("api_key", PropertySpec("API key.", default="placeholder"), "api_key", "api_key_handle"),
    ],
)
def test_source_group_env_failure_names_match_time_binding(
    option: str, spec: PropertySpec, marker: str, handle: str
) -> None:
    result = check_feature_group_shape(make_source_group(option, spec))
    env = [f for f in result.failures if marker in f]
    assert env, result.failures
    assert all("match time" in f and "data_access_handle" not in f for f in env), env
    assert not any(f"declare '{handle}' with credential_handle_spec" in f for f in env), env
