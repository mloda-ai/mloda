"""Shared throwaway feature groups for name-bound option tests (pattern group plus root source).

Classes are created per call with a caller-chosen prefix (unique per call site) and the caller's
``__module__``, so the autouse registry no-leak guard still attributes them to the calling test module.
"""

from __future__ import annotations

from typing import Any, Callable

import pyarrow as pa

from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.provider import FeatureChainParser, FeatureChainParserMixin, DataCreatorFeatureGroup, PropertySpec


def make_name_bound_fg(
    prefix: str,
    module: str,
    tag: str,
    bound_keys: tuple[str, ...],
    unbound_keys: tuple[str, ...] = (),
    defaults: dict[str, str] | None = None,
    seen: dict[str, Any] | None = None,
    input_column: str | None = None,
    bound_context: bool = True,
    converters: dict[str, Callable[[str], Any]] | None = None,
    capture: str = "[a-z]",
    calls: list[list[str]] | None = None,
    append_columns: bool = False,
    replaces_rows: bool = False,
    *,
    input_compute_framework: str | None = None,
    group_only: tuple[str, ...] = (),
    split_keys: tuple[str, ...] = (),
    skip_agreement_check: bool = False,
) -> type[FeatureGroup]:
    """Pattern group binding ``bound_keys`` from ``<name>__<tag>_<x>_<y>``; records option tuples in ``seen``.

    ``defaults`` maps key to its declared default (None declares none). Without ``input_column`` the
    group returns ``data`` unchanged; with it, each feature gets that input column. ``converters`` maps
    key to its ``name_converter``; ``capture`` is the regex class of each captured segment. ``calls``
    gets one list of feature names (repeats kept) appended per calculate_feature call; ``append_columns``
    makes the group append one pyarrow column per feature instead of returning a dict; ``replaces_rows``
    makes the group declare ``replaces_rows()`` True; ``input_compute_framework`` pins each input feature
    to that framework; ``split_keys`` lists keys declared with ``split_key=True``; ``skip_agreement_check``
    makes the match call only the chain parser, so a value contradicting the name is accepted.
    """
    pattern = rf".*__{tag}_" + "_".join(rf"(?P<{key}>{capture})" for key in bound_keys) + "$"
    keys = (*bound_keys, *unbound_keys)
    mapping = {}
    for key in keys:
        context = bound_context if key in bound_keys else True
        extra: dict[str, Any] = {}
        if key in group_only:
            context = False
            extra["group_only"] = True
        if converters is not None and key in converters:
            extra["name_converter"] = converters[key]
        if key in split_keys:
            extra["split_key"] = True
        if defaults is None:
            mapping[key] = PropertySpec("Declared key.", context=context, **extra)
        else:
            mapping[key] = PropertySpec("Declared key.", context=context, default=defaults[key], **extra)

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        if calls is not None:
            calls.append([str(feature.name) for feature in features.features])
        if seen is not None:
            for feature in features.features:
                seen[str(feature.name)] = tuple(feature.options.get(key) for key in keys)
        if input_column is None:
            return data
        if append_columns:
            for feature in features.features:
                data = data.append_column(str(feature.name), data[input_column])
            return data
        return {str(feature.name): data[input_column] for feature in features.features}

    namespace = {
        "__module__": module,
        "PREFIX_PATTERN": pattern,
        "MIN_IN_FEATURES": 1,
        "MAX_IN_FEATURES": 1,
        "PROPERTY_MAPPING": mapping,
        "calculate_feature": classmethod(calculate_feature),
    }
    if skip_agreement_check:

        def match_feature_group_criteria(
            cls: Any, feature_name: Any, options: Any, data_access_collection: Any = None
        ) -> bool:
            return bool(
                FeatureChainParser.match_configuration_feature_chain_parser(
                    feature_name=feature_name,
                    options=options,
                    property_mapping=cls.PROPERTY_MAPPING,
                    prefix_patterns=cls._get_prefix_patterns(),
                )
            )

        namespace["match_feature_group_criteria"] = classmethod(match_feature_group_criteria)
    if replaces_rows:
        namespace["replaces_rows"] = classmethod(lambda cls: True)
    if input_compute_framework is not None:

        def input_features(self: Any, options: Any, feature_name: Any) -> Any:
            inputs = FeatureChainParserMixin.input_features(self, options, feature_name)
            if inputs is None:
                return None
            return {Feature(f.name, f.options, compute_framework=input_compute_framework) for f in inputs}

        namespace["input_features"] = input_features
    return type(f"{prefix}NameBoundFeatureGroup", (FeatureChainParserMixin, FeatureGroup), namespace)


def make_root_fg(
    prefix: str,
    module: str,
    column: str,
    rows: list[Any],
    seen: dict[str, Any] | None = None,
    observe_key: str | None = None,
    append_columns: bool = False,
    calls: list[list[str]] | None = None,
) -> type[FeatureGroup]:
    """Root group serving ``column``; can record ``observe_key`` in ``seen``, append columns, log ``calls``."""

    def feature_names_supported(cls: Any) -> set[str]:
        return {column}

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        if calls is not None:
            calls.append([str(feature.name) for feature in features.features])
        if seen is not None and observe_key is not None:
            for feature in features.features:
                seen["child"] = feature.options.get(observe_key)
        if append_columns:
            table = pa.table({"root_base": rows})
            for feature in features.features:
                table = table.append_column(str(feature.name), pa.array(rows))
            return table
        return {column: rows}

    namespace = {
        "__module__": module,
        "feature_names_supported": classmethod(feature_names_supported),
        "calculate_feature": classmethod(calculate_feature),
    }
    return type(f"{prefix}RootFeatureGroup", (DataCreatorFeatureGroup,), namespace)
