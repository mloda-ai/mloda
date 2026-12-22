import copy
import enum
import pickle  # nosec B403
import re
from pathlib import Path
from typing import Any

import pytest
from mloda.provider import ComputeFramework
from mloda.user import Feature
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.domain import Domain
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import ToySourceBase
from mloda.core.abstract_plugins.components.input_data.claim_route import SourceMatch
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.plan_freeze import FrozenPlanError
from mloda.core.abstract_plugins.components.utils import get_all_subclasses
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame  # noqa: F401
from tests.mixins.reader_feature_groups.lazy_source_group import load_document_group


def test_feature_equals() -> None:
    feature1 = Feature(name="Feature1", options={"option1": 1})
    feature2 = Feature(name="Feature1", options={"option1": 1})
    feature3 = Feature(name="Feature2", options={"option2": 2})
    assert feature1 == feature2
    assert feature1 != feature3


def test_feature_set_compute_framework() -> None:
    feature = Feature(name="Feature1")

    # Test if frameworks are not found
    with pytest.raises(ValueError):
        feature._set_compute_framework(None, "ComputeFrameworkNotExists")
    with pytest.raises(ValueError):
        feature._set_compute_framework("ComputeFrameworkNotExists", None)

    # Test when neither compute_framework nor compute_framework_options are set
    assert feature._set_compute_framework(None, None) is None

    # Test valid cases
    valid_fw_subclases = get_all_subclasses(ComputeFramework)
    result1 = feature._set_compute_framework(next(iter(valid_fw_subclases)).get_class_name(), None)
    result2 = feature._set_compute_framework(None, next(iter(valid_fw_subclases)).get_class_name())
    assert result1 == result2 is not None


def test_feature_set_domain() -> None:
    feature = Feature(name="Feature1")

    # Test when domain is set
    result = feature._set_domain("example_domain", None)
    assert result.name == "example_domain"  # type: ignore

    # Test when domain_options is set
    result = feature._set_domain(None, "example_domain_options")
    assert result.name == "example_domain_options"  # type: ignore

    # Test when neither domain nor domain_options are set
    assert feature._set_domain(None, None) is None


def test_feature_set_domain_accepts_already_built_domain() -> None:
    """Passing a Domain instance for domain must not re-wrap it."""
    feature = Feature(name="Feature1")

    result = feature._set_domain(Domain("example_domain"), None)
    assert result.name == "example_domain"  # type: ignore


def test_feature_set_domain_options_accepts_already_built_domain() -> None:
    """Passing a Domain instance for domain_options must not re-wrap it."""
    feature = Feature(name="Feature1")

    result = feature._set_domain(None, Domain("example_domain_options"))
    assert result.name == "example_domain_options"  # type: ignore


def test_feature_domain_param_matches_domain_str_param() -> None:
    """Feature(domain=Domain(...)) must resolve identically to Feature(domain="...")."""
    assert Feature("x", domain=Domain("m")) == Feature("x", domain="m")


def test_feature_domain_options_matches_domain_str_param() -> None:
    """Feature(options={"domain": Domain(...)}) must resolve identically to Feature(domain="...")."""
    assert Feature("x", options={"domain": Domain("m")}) == Feature("x", domain="m")


def test_feature_construction_does_not_mutate_a_shared_options_object() -> None:
    """A caller-owned Options instance reused across features must keep its "domain" key."""
    shared = Options({"domain": "sales"})

    first = Feature("a", shared)
    second = Feature("b", shared)

    assert shared.group.get("domain") == "sales"
    assert first.domain.name == "sales"  # type: ignore
    assert second.domain.name == "sales"  # type: ignore


def test_feature_domain_param_does_not_double_wrap() -> None:
    """feature.domain.name must be the plain str, not a nested Domain instance."""
    feature = Feature("x", domain=Domain("m"))
    assert isinstance(feature.domain.name, str)  # type: ignore
    assert feature.domain.name == "m"  # type: ignore


def test_feature_data_type_from_string() -> None:
    for name in ("INT32", "FLOAT", "STRING", "BOOLEAN"):
        feature = Feature("f", data_type=name)
        assert feature.data_type == DataType(name)


def test_feature_data_type_from_enum() -> None:
    feature = Feature("f", data_type=DataType.INT32)
    assert feature.data_type == DataType.INT32


def test_feature_data_type_invalid_string_raises() -> None:
    with pytest.raises(ValueError):
        Feature("f", data_type="NOT_A_TYPE")


def test_feature_data_type_none_default() -> None:
    feature = Feature("f")
    assert feature.data_type is None


def test_feature_data_type_invalid_type_raises() -> None:
    with pytest.raises(TypeError):
        Feature("f", data_type=42)  # type: ignore[arg-type]


def test_feature_data_type_string_equals_enum() -> None:
    f1 = Feature("f", data_type="INT32")
    f2 = Feature("f", data_type=DataType.INT32)
    assert f1 == f2
    assert hash(f1) == hash(f2)


# required_declarations: a resolver-read constraint, excluded from identity


class _ReqUnit(str):
    """A str subclass a caller might pass as a required value."""


class _ReqLevel(enum.IntEnum):
    """An int-subclass enum a caller might pass as a required value."""

    THREE = 3


TYPED_HELPERS = [
    "str_of",
    "int32_of",
    "int64_of",
    "float_of",
    "double_of",
    "boolean_of",
    "binary_of",
    "date_of",
    "timestamp_millis_of",
    "timestamp_micros_of",
    "decimal_of",
]


def test_required_declarations_defaults_to_none() -> None:
    assert Feature("subject_token").required_declarations is None


def test_required_declarations_stored_as_dict() -> None:
    feature = Feature("subject_token", required_declarations={"scale": None, "unit": "m"})
    assert feature.required_declarations == {"scale": None, "unit": "m"}
    assert type(feature.required_declarations) is dict


def test_required_declarations_empty_mapping_is_none() -> None:
    assert Feature("subject_token", required_declarations={}).required_declarations is None


def test_required_declarations_none_is_none() -> None:
    assert Feature("subject_token", required_declarations=None).required_declarations is None


def test_required_declarations_value_is_copied() -> None:
    required: dict[str, str | int | float | bool | None] = {"scale": None}
    feature = Feature("subject_token", required_declarations=required)
    required["unit"] = "m"
    assert feature.required_declarations == {"scale": None}


def test_required_declarations_excluded_from_equality() -> None:
    assert Feature("subject_token", required_declarations={"scale": None}) == Feature("subject_token")


def test_required_declarations_excluded_from_hash() -> None:
    required = Feature("subject_token", required_declarations={"scale": None})
    plain = Feature("subject_token")
    assert hash(required) == hash(plain)
    assert len({required, plain}) == 1


def test_required_declarations_excluded_from_similarity_hash() -> None:
    required = Feature("subject_token", required_declarations={"scale": None})
    plain = Feature("subject_token")
    assert required.similarity_hash() == plain.similarity_hash()
    assert required.base_similarity_hash() == plain.base_similarity_hash()


def test_required_declarations_kept_by_copy() -> None:
    feature = Feature("subject_token", required_declarations={"scale": None})
    assert copy.copy(feature).required_declarations == {"scale": None}


def test_required_declarations_kept_by_deepcopy() -> None:
    feature = Feature("subject_token", required_declarations={"scale": None})
    assert copy.deepcopy(feature).required_declarations == {"scale": None}


def test_required_declarations_kept_by_pickle_round_trip() -> None:
    feature = Feature("subject_token", required_declarations={"scale": None, "unit": "m"})
    assert pickle.loads(pickle.dumps(feature)).required_declarations == {"scale": None, "unit": "m"}  # nosec B301


def test_required_declarations_non_mapping_raises_typeerror() -> None:
    assert Feature("subject_token", required_declarations={"scale": None}).required_declarations
    with pytest.raises(TypeError):
        Feature("subject_token", required_declarations=["scale"])  # type: ignore[arg-type]


def test_required_declarations_non_str_key_raises_typeerror() -> None:
    assert Feature("subject_token", required_declarations={"scale": None}).required_declarations
    with pytest.raises(TypeError):
        Feature("subject_token", required_declarations={1: None})  # type: ignore[dict-item]


@pytest.mark.parametrize("bad", [["a"], {"a": 1}], ids=["list", "dict"])
def test_required_declarations_non_scalar_value_raises_typeerror(bad: object) -> None:
    assert Feature("subject_token", required_declarations={"scale": None}).required_declarations
    with pytest.raises(TypeError):
        Feature("subject_token", required_declarations={"scale": bad})  # type: ignore[dict-item]


def test_required_declarations_scalar_subclasses_are_normalized() -> None:
    feature = Feature(
        "subject_token",
        required_declarations={"unit": _ReqUnit("m"), "level": _ReqLevel.THREE, "flag": True},
    )
    required = feature.required_declarations
    assert required == {"unit": "m", "level": 3, "flag": True}
    assert required is not None
    assert type(required["unit"]) is str
    assert type(required["level"]) is int
    assert type(required["flag"]) is bool


def test_required_declarations_positional_callers_unaffected() -> None:
    """Passing every earlier parameter positionally leaves required_declarations None."""
    feature = Feature("subject_token", {"k": "v"}, None, None, None, False, None, None, None, None, None, frozenset())
    assert feature.required_declarations is None
    assert feature.options.get("k") == "v"


def test_not_typed_stores_required_declarations() -> None:
    feature = Feature.not_typed("subject_token", required_declarations={"scale": None, "unit": "m"})
    assert feature.required_declarations == {"scale": None, "unit": "m"}
    assert type(feature.required_declarations) is dict


def test_not_typed_empty_required_declarations_is_none() -> None:
    assert Feature.not_typed("subject_token", required_declarations={}).required_declarations is None


def test_not_typed_required_declarations_are_validated() -> None:
    assert Feature.not_typed("subject_token", required_declarations={"scale": None}).required_declarations
    with pytest.raises(TypeError):
        Feature.not_typed("subject_token", required_declarations={"scale": [1]})  # type: ignore[dict-item]


@pytest.mark.parametrize("helper", TYPED_HELPERS)
def test_typed_helpers_store_required_declarations(helper: str) -> None:
    feature = getattr(Feature, helper)("subject_token", required_declarations={"scale": None})
    assert feature.required_declarations == {"scale": None}


def test_typed_helper_required_declarations_are_validated() -> None:
    assert Feature.double_of("subject_token", required_declarations={"scale": None}).required_declarations
    with pytest.raises(TypeError):
        Feature.double_of("subject_token", required_declarations=["scale"])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Feature.double_of("subject_token", required_declarations={1: None})  # type: ignore[dict-item]


class FeatureMatchReaderA(ToySourceBase):
    """Source group stub for input_data_match identity tests."""


class FeatureMatchReaderB(ToySourceBase):
    """Second source group stub, same name and options but another source kind."""


def _matched(reader: type[ToySourceBase], access: Any) -> Feature:
    feature = Feature("feature_match_col", options={"opt": 1})
    feature.input_data_match = (reader, access)
    return feature


def _source(name: str) -> SourceMatch:
    return SourceMatch(source=name, access={name: 1})


def test_input_data_match_defaults_to_none() -> None:
    assert Feature("feature_match_col").input_data_match is None


def test_features_matched_to_different_sources_are_not_equal() -> None:
    assert _matched(FeatureMatchReaderA, _source("alpha")) != _matched(FeatureMatchReaderA, _source("beta"))
    assert _matched(FeatureMatchReaderA, _source("alpha")) != _matched(FeatureMatchReaderB, _source("alpha"))
    assert _matched(FeatureMatchReaderA, _source("alpha")) != Feature("feature_match_col", options={"opt": 1})


def test_features_differing_only_in_a_secret_value_are_equal() -> None:
    one = _matched(FeatureMatchReaderA, {"user": "u", "password": "secret-one"})  # nosec B105
    two = _matched(FeatureMatchReaderA, {"user": "u", "password": "secret-two"})  # nosec B105
    assert one == two
    assert hash(one) == hash(two)


def test_hash_differs_between_sources() -> None:
    assert hash(_matched(FeatureMatchReaderA, _source("alpha"))) != hash(_matched(FeatureMatchReaderA, _source("beta")))


def test_similarity_hash_includes_the_full_pair() -> None:
    one = _matched(FeatureMatchReaderA, "secret-one")
    two = _matched(FeatureMatchReaderA, "secret-two")
    assert one == two
    assert one.similarity_hash() != two.similarity_hash()
    assert one.base_similarity_hash() != two.base_similarity_hash()


class IdentityCountingReader4412(ToySourceBase):
    calls = 0

    @classmethod
    def data_access_identity(cls, match: SourceMatch) -> str:
        cls.calls += 1
        return f"counted:{match.source}"


class IdentityRaisingReader4412(ToySourceBase):
    @classmethod
    def data_access_identity(cls, match: SourceMatch) -> str:
        raise RuntimeError("identity boom")


def test_hash_and_eq_never_call_data_access_identity_after_assignment() -> None:
    f = Feature("x4412")
    g = Feature("x4412")
    f.input_data_match = (IdentityCountingReader4412, "src")
    g.input_data_match = (IdentityCountingReader4412, "src")
    before = IdentityCountingReader4412.calls

    for _ in range(5):
        hash(f)
        assert f == g

    assert IdentityCountingReader4412.calls == before


def test_hashed_feature_stays_found_after_its_file_is_deleted(tmp_path: Path) -> None:
    path = tmp_path / "feature_hash_gone.csv"
    path.write_text("x\n1\n")
    f = Feature("x")
    f.input_data_match = (load_document_group("text_fg", "TextFG"), SourceMatch(source=str(path), access=str(path)))
    members = {f}
    assert f in members

    path.unlink()

    assert f in members


def test_raising_data_access_identity_does_not_break_hash() -> None:
    f = Feature("y4412")
    f.input_data_match = (IdentityRaisingReader4412, "src")

    assert isinstance(hash(f), int)


@pytest.mark.parametrize(
    ("kwargs", "pinned"),
    [
        ({}, False),
        ({"compute_framework": "PandasDataFrame"}, True),
        ({"options": {"compute_framework": "PandasDataFrame"}}, True),
    ],
    ids=["unpinned", "keyword_pin", "option_pin"],
)
def test_framework_pinned_follows_the_pin(kwargs: dict[str, Any], pinned: bool) -> None:
    feature = Feature("pin_flag_feature", **kwargs)

    assert feature.framework_pinned is pinned
    assert feature.chosen_compute_framework_reason is None


def test_the_chosen_reason_and_pin_flag_stay_out_of_equality_and_survive_copy() -> None:
    plain = Feature("reason_eq_feature")
    marked = Feature("reason_eq_feature")
    marked.framework_pinned = True
    marked.chosen_compute_framework_reason = "pinned"

    assert plain == marked
    assert hash(plain) == hash(marked)
    duplicate = copy.copy(marked)
    assert duplicate.framework_pinned is True
    assert duplicate.chosen_compute_framework_reason == "pinned"


def test_keep_index_defaults_to_false() -> None:
    assert Feature("ki_unit").keep_index is False
    assert Feature("ki_unit", keep_index=True).keep_index is True


def test_keep_index_excluded_from_equality_and_hash() -> None:
    kept = Feature("ki_unit", keep_index=True)
    plain = Feature("ki_unit")
    assert kept == plain
    assert hash(kept) == hash(plain)
    assert len({kept, plain}) == 1


def test_absorb_result_index_columns_unions_in_order() -> None:
    survivor = Feature("ki_unit")
    survivor.result_index_columns = ("a", "b")
    before: tuple[tuple[str, type], ...] = (("a", int), ("b", int))
    survivor.result_index_sources = before
    twin = Feature("ki_unit")
    twin.result_index_columns = ("c", "a")
    twin.result_index_sources = (("c", str), ("a", int), ("a", str))

    survivor.absorb_result_index_columns(twin)

    assert list(survivor.result_index_columns) == ["a", "b", "c"]
    assert survivor.result_index_sources == (("a", int), ("b", int), ("c", str), ("a", str))


def test_absorb_result_index_columns_from_empty_twin_keeps_survivor() -> None:
    survivor = Feature("ki_unit")
    survivor.result_index_columns = ("a",)
    survivor.result_index_sources = (("a", int),)
    twin = Feature("ki_unit")
    twin.result_index_columns = ()

    survivor.absorb_result_index_columns(twin)

    assert survivor.result_index_columns == ("a",)
    assert survivor.result_index_sources == (("a", int),)


class _PinNamedImpl:
    pass


@pytest.mark.parametrize(
    ("pin", "expected"),
    [
        (None, None),
        ("OpA", ("OpA",)),
        (_PinNamedImpl, (f"{_PinNamedImpl.__module__}:{_PinNamedImpl.__qualname__}",)),
        (["OpA", _PinNamedImpl], ("OpA", f"{_PinNamedImpl.__module__}:{_PinNamedImpl.__qualname__}")),
        (("OpA", "OpB"), ("OpA", "OpB")),
        ("pkg.mod:Outer.OpA", ("pkg.mod:Outer.OpA",)),
    ],
    ids=["none", "name", "class", "mixed_list", "tuple", "module_qualname"],
)
def test_implementation_pin_is_normalized_to_a_tuple_of_names(pin: Any, expected: tuple[str, ...] | None) -> None:
    feature = Feature("impl_pin_feature", implementation=pin)

    assert feature.implementation_pin == expected
    assert "implementation" not in feature.options.group
    assert "implementation" not in feature.options.context


@pytest.mark.parametrize("pin", [[], 5, [5], ["OpA", 5]], ids=["empty_list", "int", "int_list", "mixed"])
def test_a_malformed_implementation_pin_raises_naming_the_type(pin: Any) -> None:
    with pytest.raises((TypeError, ValueError)) as caught:
        Feature("impl_pin_bad_feature", implementation=pin)

    assert not isinstance(caught.value, AttributeError)
    if pin != []:
        assert "int" in str(caught.value)


def test_the_implementation_pin_is_part_of_equality_and_hash_and_survives_copy() -> None:
    plain = Feature("impl_pin_eq_feature")
    pinned = Feature("impl_pin_eq_feature", implementation="OpA")
    other = Feature("impl_pin_eq_feature", implementation="OpB")

    assert plain != pinned
    assert pinned != other
    assert pinned == Feature("impl_pin_eq_feature", implementation=["OpA"])
    assert hash(pinned) == hash(Feature("impl_pin_eq_feature", implementation=["OpA"]))
    assert len({plain, pinned, other}) == 3
    assert copy.copy(pinned).implementation_pin == ("OpA",)


def test_feature_connection_is_exposed_and_none_by_default() -> None:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    assert Feature("x", connection=conn).connection is conn
    assert Feature("x").connection is None
    conn.close()


def test_feature_connection_with_a_connection_handle_option_raises() -> None:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    with pytest.raises(
        ValueError,
        match=re.escape("Feature(connection=...) cannot be combined with a 'connection_handle' option; use one."),
    ):
        Feature("x", connection=conn, options={"connection_handle": "x"})
    conn.close()


def test_feature_deepcopy_keeps_the_same_connection_object() -> None:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    original = Feature("x", connection=conn)
    assert copy.deepcopy(original).connection is conn
    assert copy.deepcopy([original])[0].connection is conn
    conn.close()


def test_features_differing_only_in_connection_are_not_equal() -> None:
    import sqlite3

    first = sqlite3.connect(":memory:")
    second = sqlite3.connect(":memory:")
    assert Feature("x", connection=first) != Feature("x", connection=second)
    assert Feature("x", connection=first) != Feature("x")
    assert Feature("x", connection=first) == Feature("x", connection=first)
    assert len({Feature("x", connection=first), Feature("x", connection=second)}) == 2
    first.close()
    second.close()


class TestFeatureFreeze:
    @staticmethod
    def _frozen() -> Feature:
        feature = Feature(name="frozen_f", options={"a": 1})
        feature.freeze()
        return feature

    def test_freeze_freezes_options(self) -> None:
        feature = self._frozen()
        with pytest.raises(FrozenPlanError, match="newkey"):
            feature.options.set("newkey", 1)

    def test_hash_is_stored_and_not_recomputed_while_frozen(self, monkeypatch: pytest.MonkeyPatch) -> None:
        feature = self._frozen()
        expected = hash(feature)
        calls: list[bool] = []

        def counting(self: Feature, include: bool) -> int:
            calls.append(include)
            return 0

        monkeypatch.setattr(Feature, "_hash", counting)
        assert hash(feature) == expected
        assert hash(feature) == expected
        assert calls == []

    def test_attribute_write_raises_naming_attribute(self) -> None:
        feature = self._frozen()
        with pytest.raises(FrozenPlanError, match="compute_frameworks") as exc:
            feature.compute_frameworks = set()
        assert "before prepare" in str(exc.value)

    def test_compute_frameworks_set_rejects_in_place_writes(self) -> None:
        feature = Feature(name="frozen_cf", compute_framework="PandasDataFrame")
        feature.freeze()
        stored = hash(feature)
        with pytest.raises(FrozenPlanError):
            assert feature.compute_frameworks is not None
            feature.compute_frameworks.add(ComputeFramework)
        assert hash(feature) == stored

    def test_consumer_attributions_are_read_only_and_a_copy_gets_a_writable_list(self) -> None:
        feature = Feature(name="frozen_ca")
        feature.consumer_attributions.append(("consumer", frozenset({"x"})))
        feature.freeze()
        with pytest.raises((AttributeError, TypeError)):
            feature.consumer_attributions.append(("late", frozenset()))
        with pytest.raises(FrozenPlanError):
            feature.consumer_attributions = []
        for duplicate in (copy.copy, copy.deepcopy):
            dup = duplicate(feature)
            assert isinstance(dup.consumer_attributions, list)
            dup.consumer_attributions.append(("late", frozenset()))
        assert tuple(feature.consumer_attributions) == (("consumer", frozenset({"x"})),)

    def test_copy_is_writable_and_hash_follows_mutation(self) -> None:
        feature = self._frozen()
        for dup in (copy.copy(feature), copy.deepcopy(feature)):
            before = hash(dup)
            dup.options.set("added", 1)
            dup.compute_frameworks = set()
            assert hash(dup) != before
        assert "added" not in feature.options.group

    def test_pickle_round_trip_stays_frozen_with_correct_hash(self) -> None:
        feature = self._frozen()
        restored: Feature = pickle.loads(pickle.dumps(feature))  # nosec B301
        assert hash(restored) == hash(feature)
        assert restored == feature
        with pytest.raises(FrozenPlanError):
            restored.compute_frameworks = set()
        with pytest.raises(FrozenPlanError):
            restored.options.set("n", 1)
