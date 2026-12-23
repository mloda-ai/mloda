"""Contract tests for deterministic, sorted-tuple name accessors on FeatureSet (#613 follow-up).

These pin the NEW API:
- get_all_names() -> tuple[str, ...] sorted alphabetically
- get_initial_requested_features() -> tuple[FeatureName, ...] sorted alphabetically
- get_sorted_features() -> tuple[Feature, ...] sorted by feature.name, then data type
- name_of_one_feature / get_name_of_one_feature() -> alphabetically smallest name, order-independent
"""

import itertools

import pytest

from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.components.plan_freeze import FrozenPlanError
from mloda.user import DataType


class TestGetAllNamesSortedTuple:
    def test_returns_alphabetically_sorted_names(self) -> None:
        features = FeatureSet()
        features.add(Feature("c_col"))
        features.add(Feature("a_col"))
        features.add(Feature("b_col"))

        assert features.get_all_names() == ("a_col", "b_col", "c_col")

    def test_returns_tuple(self) -> None:
        features = FeatureSet()
        features.add(Feature("c_col"))
        features.add(Feature("a_col"))
        features.add(Feature("b_col"))

        assert isinstance(features.get_all_names(), tuple)


class TestGetInitialRequestedFeaturesSortedTuple:
    def test_returns_alphabetically_sorted_requested_names_only(self) -> None:
        features = FeatureSet()
        features.add(Feature("z_req", initial_requested_data=True))
        features.add(Feature("m_req", initial_requested_data=True))
        features.add(Feature("not_req"))

        assert features.get_initial_requested_features() == (FeatureName("m_req"), FeatureName("z_req"))

    def test_returns_tuple(self) -> None:
        features = FeatureSet()
        features.add(Feature("z_req", initial_requested_data=True))
        features.add(Feature("m_req", initial_requested_data=True))
        features.add(Feature("not_req"))

        assert isinstance(features.get_initial_requested_features(), tuple)


class TestGetSortedFeatures:
    def test_returns_features_sorted_by_name(self) -> None:
        features = FeatureSet()
        features.add(Feature("c_col"))
        features.add(Feature("a_col"))
        features.add(Feature("b_col"))

        sorted_features = features.get_sorted_features()

        assert tuple(feature.name for feature in sorted_features) == ("a_col", "b_col", "c_col")

    def test_returns_tuple_of_features(self) -> None:
        features = FeatureSet()
        features.add(Feature("b_col"))
        features.add(Feature("a_col"))

        sorted_features = features.get_sorted_features()

        assert isinstance(sorted_features, tuple)
        assert all(isinstance(feature, Feature) for feature in sorted_features)

    SPECS = [
        (DataType.STRING, "a"),
        (DataType.INT64, "b"),
        (DataType.BOOLEAN, "c"),
        (DataType.DOUBLE, "d"),
    ]
    EXPECTED = [
        (DataType.BOOLEAN, "c"),
        (DataType.DOUBLE, "d"),
        (DataType.INT64, "b"),
        (DataType.STRING, "a"),
    ]

    @staticmethod
    def _feature(data_type: DataType, part: str) -> Feature:
        feature = Feature("x", data_type=data_type)
        feature.record_part(part)
        return feature

    def test_same_named_features_sort_by_data_type_whatever_the_insertion_order(self) -> None:
        for ordering in itertools.permutations(self.SPECS):
            features = FeatureSet()
            for data_type, part in ordering:
                features.add(self._feature(data_type, part))

            ordered = [(f.data_type, sorted(f.requested_parts)) for f in features.get_sorted_features()]

            assert ordered == [(data_type, [part]) for data_type, part in self.EXPECTED]


class TestGetResultIndexColumns:
    def test_same_named_features_of_different_types_union_their_key_columns_in_any_order(self) -> None:
        specs = [(DataType.INT64, ("id", "a")), (DataType.STRING, ("id", "b"))]

        for ordering in itertools.permutations(specs):
            features = FeatureSet()
            for data_type, columns in ordering:
                feature = Feature("x", data_type=data_type, initial_requested_data=True)
                feature.result_index_columns = columns
                features.add(feature)

            assert features.get_result_index_columns() == {"x": ("id", "a", "b")}


class TestNameOfOneFeatureDeterministic:
    def test_out_of_order_add_picks_alphabetically_smallest_attribute(self) -> None:
        features = FeatureSet()
        features.add(Feature("c_col"))
        features.add(Feature("a_col"))
        features.add(Feature("b_col"))

        assert features.name_of_one_feature == FeatureName("a_col")

    def test_out_of_order_add_picks_alphabetically_smallest_via_getter(self) -> None:
        features = FeatureSet()
        features.add(Feature("c_col"))
        features.add(Feature("a_col"))
        features.add(Feature("b_col"))

        assert features.get_name_of_one_feature() == FeatureName("a_col")

    def test_last_added_feature_is_not_always_the_result(self) -> None:
        # Guards against the old "last call wins" behavior: adding the alphabetically
        # smallest name first must not make it lose to a later, larger name.
        features = FeatureSet()
        features.add(Feature("a_col"))
        features.add(Feature("z_col"))

        assert features.get_name_of_one_feature() == FeatureName("a_col")

    def test_order_independent_across_explicit_orderings(self) -> None:
        names = ["c_col", "a_col", "b_col"]
        orderings = [names, list(reversed(names)), sorted(names), ["b_col", "c_col", "a_col"]]

        results = set()
        for ordering in orderings:
            features = FeatureSet()
            for name in ordering:
                features.add(Feature(name))
            results.add(features.get_name_of_one_feature())

        assert results == {FeatureName("a_col")}

    def test_order_independent_across_all_permutations(self) -> None:
        names = ["delta", "alpha", "charlie", "bravo"]
        expected = FeatureName(min(names))

        for ordering in itertools.permutations(names):
            features = FeatureSet()
            for name in ordering:
                features.add(Feature(name))

            assert features.get_name_of_one_feature() == expected
            assert features.name_of_one_feature == expected


class TestAddArtifactNameDeterministic:
    """add_artifact_name() must resolve artifact_to_save deterministically, regardless of add() order."""

    def test_artifact_to_save_is_alphabetically_smallest_name(self) -> None:
        features = FeatureSet()
        features.add(Feature("c_col"))
        features.add(Feature("a_col"))
        features.add(Feature("b_col"))

        features.add_artifact_name()

        assert features.artifact_to_save == "a_col"

    def test_artifact_to_save_matches_across_explicit_orderings(self) -> None:
        names = ["c_col", "a_col", "b_col"]
        orderings = [names, list(reversed(names)), sorted(names), ["b_col", "c_col", "a_col"]]

        results = set()
        for ordering in orderings:
            features = FeatureSet()
            for name in ordering:
                features.add(Feature(name))
            features.add_artifact_name()
            results.add(features.artifact_to_save)

        assert results == {"a_col"}

    def test_artifact_to_save_matches_across_all_permutations(self) -> None:
        names = ["delta", "alpha", "charlie", "bravo"]
        expected = min(names)

        for ordering in itertools.permutations(names):
            features = FeatureSet()
            for name in ordering:
                features.add(Feature(name))
            features.add_artifact_name()

            assert features.artifact_to_save == expected


class TestNameOfOneFeatureMatchesSortedNamesInvariant:
    def test_name_of_one_feature_equals_first_of_get_all_names(self) -> None:
        features = FeatureSet()
        features.add(Feature("z_col"))
        features.add(Feature("m_col"))
        features.add(Feature("d_col"))
        features.add(Feature("a_col"))

        assert features.name_of_one_feature == features.get_all_names()[0]


class TestFeatureSetConstructorConvergesToAlphabeticallySmallest:
    """FeatureSet(features=[...]) is a distinct entry point into add(); must converge like direct .add() calls."""

    def test_name_of_one_feature_via_constructor(self) -> None:
        features = FeatureSet(features=[Feature("c_col"), Feature("a_col"), Feature("b_col")])

        assert features.name_of_one_feature == FeatureName("a_col")

    def test_add_artifact_name_via_constructor(self) -> None:
        features = FeatureSet(features=[Feature("c_col"), Feature("a_col"), Feature("b_col")])

        features.add_artifact_name()

        assert features.artifact_to_save == "a_col"


class TestGetNameOfOneFeatureEmptyNameNotTreatedAsUnset:
    """An empty-string FeatureName is a genuinely set value, not the "unset" sentinel."""

    def test_empty_name_does_not_raise(self) -> None:
        features = FeatureSet()
        features.add(Feature(""))

        assert features.get_name_of_one_feature() == FeatureName("")

    def test_empty_name_wins_as_alphabetically_smallest(self) -> None:
        features = FeatureSet()
        features.add(Feature("a_col"))
        features.add(Feature(""))

        assert features.name_of_one_feature == FeatureName("")
        assert features.get_name_of_one_feature() == FeatureName("")


class TestFeatureSetFreeze:
    @staticmethod
    def _frozen() -> FeatureSet:
        features = FeatureSet()
        features.add(Feature("a_col", options={"k": 1}))
        features.declared_input_columns = {"a_col": ("src",)}
        features.run_parameters = {"p": 1}
        features.freeze()
        return features

    def test_attribute_write_and_features_add_raise(self) -> None:
        features = self._frozen()
        with pytest.raises(FrozenPlanError, match="save_artifact"):
            features.save_artifact = "x"
        with pytest.raises(FrozenPlanError):
            features.add(Feature("b_col"))
        with pytest.raises(FrozenPlanError):
            features.features.add(Feature("b_col"))
        assert features.prepared is True

    def test_in_place_writes_into_declared_input_columns_and_run_parameters_raise(self) -> None:
        features = self._frozen()
        assert features.declared_input_columns is not None
        with pytest.raises(TypeError):
            features.declared_input_columns["a_col"] = ("forged",)
        with pytest.raises(TypeError):
            features.run_parameters["p"] = 2  # type: ignore[index]

    def test_freeze_freezes_features_and_options(self) -> None:
        features = self._frozen()
        (feature,) = features.features
        with pytest.raises(FrozenPlanError):
            feature.options.set("n", 1)
        assert features.options is not None
        with pytest.raises(FrozenPlanError):
            features.options.set("n", 1)

    def test_for_run_view_is_writable_not_frozen_and_prepared(self) -> None:
        view = self._frozen().for_run(None)
        view.save_artifact = "x"
        assert view.save_artifact == "x"
        assert view.prepared is True
        assert view.__dict__.get("_frozen", False) is False

    def test_never_frozen_feature_set_is_not_prepared(self) -> None:
        features = FeatureSet()
        features.add(Feature("a_col"))
        assert features.prepared is False
