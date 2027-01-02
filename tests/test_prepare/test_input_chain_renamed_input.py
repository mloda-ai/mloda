"""Regression tests for read-only renamed input name/part lookup (issue #3722)."""

from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.prepare.input_chain import (
    normalize_input_name,
    renamed_input_name,
    renamed_input_part,
    resolution_environment,
)


class _RenamingGroup(FeatureGroup):
    """Renames 'requested' to 'renamed' and records the column part."""

    @classmethod
    def set_feature_name(cls, options: Options, feature_name: FeatureName) -> FeatureName:
        if str(feature_name) == "requested":
            return FeatureName("renamed")
        return feature_name


def _environment():
    return resolution_environment({}, None, None)


def test_renamed_input_name_returns_renamed_name_without_mutating_feature() -> None:
    feature = Feature("requested")
    original_name = feature.name
    original_options = feature.options

    result = renamed_input_name(_environment(), feature, _RenamingGroup(), None)

    assert result == FeatureName("renamed")
    assert feature.name == original_name
    assert feature.options is original_options


def test_renamed_input_part_returns_column_part_without_mutating_feature() -> None:
    feature = Feature("requested")
    original_name = feature.name
    original_options = feature.options

    part = renamed_input_part(_environment(), feature, _RenamingGroup(), None)

    assert part is None
    assert feature.name == original_name
    assert feature.options is original_options


def test_renamed_input_name_does_not_mutate_feature_on_provider_error() -> None:
    class _FailingGroup(FeatureGroup):
        @classmethod
        def set_feature_name(cls, options: Options, feature_name: FeatureName) -> FeatureName:
            raise RuntimeError("boom")

    feature = Feature("requested")
    original_name = feature.name
    original_options = feature.options

    try:
        renamed_input_name(_environment(), feature, _FailingGroup(), None)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError")

    assert feature.name == original_name
    assert feature.options is original_options


def test_normalize_input_name_still_mutates_feature() -> None:
    feature = Feature("requested")

    normalize_input_name(_environment(), feature, _RenamingGroup(), None)

    assert feature.name == FeatureName("renamed")
