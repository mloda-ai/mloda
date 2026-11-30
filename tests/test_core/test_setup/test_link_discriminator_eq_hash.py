"""
Tests that Link equality/hash incorporate the left/right discriminators.

Two links that differ only by their discriminators identify different join nodes
(e.g. the same FeatureGroup class reading two different CSV files) and must not
collapse into one another in a ``set``/``dict``.

See Also:
    - GitHub Issue #1235: Link equality/hash ignore discriminators
"""

import copy
import pickle  # nosec B403
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from mloda.core.abstract_plugins.components.plan_freeze import FrozenPlanError
from mloda.provider import FeatureGroup
from mloda.user import AsOfJoinConfig
from mloda.user import Feature
from mloda.user import FeatureName
from mloda.user import Index
from mloda.user import JoinSpec, JoinType, Link
from mloda.user import Options


# ============================================================================
# Mock Feature Group for Testing (mirrors test_link_on_methods.py pattern)
# ============================================================================
class DiscriminatorFG(FeatureGroup):
    """Mock feature group with a single index column 'id'."""

    def input_features(self, _options: Options, _feature_name: FeatureName) -> set[Any] | None:
        return None

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("id",))]


# ============================================================================
# eq / hash incorporate discriminators
# ============================================================================
class TestLinkDiscriminatorEqHash:
    def test_different_right_discriminator_not_equal(self) -> None:
        """Two links identical except for right_discriminator must NOT be equal."""
        link_b = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"r": "a.csv"},
            right_discriminator={"r": "b.csv"},
        )
        link_c = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"r": "a.csv"},
            right_discriminator={"r": "c.csv"},
        )
        assert link_b != link_c

    def test_different_left_discriminator_not_equal(self) -> None:
        """Two links identical except for left_discriminator must NOT be equal."""
        link_a = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"r": "a.csv"},
            right_discriminator={"r": "z.csv"},
        )
        link_b = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"r": "b.csv"},
            right_discriminator={"r": "z.csv"},
        )
        assert link_a != link_b

    def test_discriminator_differing_links_both_survive_in_set(self) -> None:
        """Links differing only by discriminator must both persist in a set."""
        link_b = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"r": "a.csv"},
            right_discriminator={"r": "b.csv"},
        )
        link_c = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"r": "a.csv"},
            right_discriminator={"r": "c.csv"},
        )
        assert len({link_b, link_c}) == 2

    def test_identical_discriminators_equal_with_equal_hash(self) -> None:
        """Two truly-identical links remain equal and hash equal (eq/hash contract)."""
        link_1 = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"r": "a.csv"},
            right_discriminator={"r": "b.csv"},
        )
        link_2 = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"r": "a.csv"},
            right_discriminator={"r": "b.csv"},
        )
        assert link_1 == link_2
        assert hash(link_1) == hash(link_2)
        assert len({link_1, link_2}) == 1

    def test_discriminator_hash_is_order_independent(self) -> None:
        """A multi-key discriminator hashes equal regardless of insertion order."""
        link_1 = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"reader": "a.csv", "region": "us"},
        )
        link_2 = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"region": "us", "reader": "a.csv"},
        )
        assert link_1 == link_2
        assert hash(link_1) == hash(link_2)

    def test_discriminator_vs_none_not_equal(self) -> None:
        """A link with a discriminator is not equal to one without it."""
        link_with = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"r": "a.csv"},
        )
        link_without = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
        )
        assert link_with != link_without
        assert len({link_with, link_without}) == 2

    def test_list_valued_discriminator_is_hashable(self) -> None:
        """A discriminator holding a list value (a valid Options value, e.g. file_paths) must not
        raise on hash(); Link.__hash__ has to normalize it instead of hashing it directly."""
        link_1 = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"file_paths": ["a.csv", "b.csv"]},
        )
        link_2 = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"file_paths": ["a.csv", "b.csv"]},
        )
        link_3 = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"file_paths": ["a.csv", "c.csv"]},
        )
        assert link_1 == link_2
        assert hash(link_1) == hash(link_2)
        assert link_1 != link_3
        assert len({link_1, link_2, link_3}) == 2

    def test_link_rejects_attribute_writes(self) -> None:
        link = Link.inner(JoinSpec(DiscriminatorFG, "id"), JoinSpec(DiscriminatorFG, "id"))
        with pytest.raises(FrozenInstanceError):
            link.jointype = JoinType.LEFT
        with pytest.raises(FrozenInstanceError):
            link.left_discriminator = {"r": "a.csv"}
        with pytest.raises(FrozenInstanceError):
            link.new_attribute = 1  # type: ignore[attr-defined]

    def test_discriminator_is_a_read_only_copy_detached_from_the_callers_dict(self) -> None:
        discriminator = {"r": "a.csv"}
        link = Link.inner(
            JoinSpec(DiscriminatorFG, "id"), JoinSpec(DiscriminatorFG, "id"), left_discriminator=discriminator
        )
        before = hash(link)
        discriminator["r"] = "b.csv"
        assert link.left_discriminator == {"r": "a.csv"}
        assert hash(link) == before
        assert link.left_discriminator is not discriminator
        with pytest.raises(FrozenPlanError):
            link.left_discriminator["r"] = "c.csv"

    def test_nested_discriminator_values_are_detached_from_the_callers(self) -> None:
        nested = ["a.csv"]
        link = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"file_paths": nested},
        )
        twin = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"file_paths": ["a.csv"]},
        )
        before = hash(link)
        nested.append("b.csv")
        assert hash(link) == before
        assert link == twin

    def test_deepcopy_keeps_discriminators_read_only(self) -> None:
        link = Link.inner(
            JoinSpec(DiscriminatorFG, "id"), JoinSpec(DiscriminatorFG, "id"), left_discriminator={"r": "a.csv"}
        )
        restored = copy.deepcopy(link)
        assert restored.left_discriminator is not None
        with pytest.raises(FrozenPlanError):
            restored.left_discriminator["r"] = "c.csv"

    @pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])  # nosec B301
    def test_copy_deepcopy_and_pickle_keep_equality_and_hash(self, duplicate: Any) -> None:
        link = Link.inner(
            JoinSpec(DiscriminatorFG, "id"),
            JoinSpec(DiscriminatorFG, "id"),
            left_discriminator={"file_paths": ["a.csv"]},
            right_discriminator={"r": "b.csv"},
        )
        restored = duplicate(link)
        assert restored == link
        assert hash(restored) == hash(link)
        assert restored.uuid == link.uuid
        with pytest.raises(FrozenInstanceError):
            restored.jointype = JoinType.LEFT


# ============================================================================
# Link.from_features and str(link)
# ============================================================================
def _specs() -> tuple[JoinSpec, JoinSpec]:
    return JoinSpec(DiscriminatorFG, "id"), JoinSpec(DiscriminatorFG, "id")


def _hand_written(left_disc: dict[str, Any], right_disc: dict[str, Any]) -> Link:
    left, right = _specs()
    return Link("inner", left, right, left_discriminator=left_disc, right_discriminator=right_disc)


class TestLinkFromFeatures:
    def test_equals_hand_written_link_with_same_hash(self) -> None:
        left, right = _specs()
        built = Link.from_features(
            "inner", left, right, Feature(name="a", options={"side": "l"}), Feature(name="b", options={"side": "r"})
        )
        expected = _hand_written({"side": "l"}, {"side": "r"})
        assert built == expected
        assert hash(built) == hash(expected)

    @pytest.mark.parametrize("jointype", ["asof", JoinType.ASOF])
    def test_asof_equals_hand_written_asof_with_same_hash(self, jointype: str | JoinType) -> None:
        left, right = _specs()
        config = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", direction="nearest", tolerance=5)
        built = Link.from_features(
            jointype,
            left,
            right,
            Feature(name="a", options={"side": "l"}),
            Feature(name="b", options={"side": "r"}),
            asof_config=config,
        )
        expected = Link.asof(
            left,
            right,
            left_time_column="lt",
            right_time_column="rt",
            direction="nearest",
            tolerance=5,
            left_discriminator={"side": "l"},
            right_discriminator={"side": "r"},
        )
        assert built == expected
        assert hash(built) == hash(expected)

    @pytest.mark.parametrize(
        "jointype, with_config",
        [("asof", False), (JoinType.ASOF, False), ("inner", True), (JoinType.INNER, True)],
    )
    def test_asof_config_mismatch_raises(self, jointype: str | JoinType, with_config: bool) -> None:
        left, right = _specs()
        config = AsOfJoinConfig(left_time_column="lt", right_time_column="rt") if with_config else None
        with pytest.raises(ValueError, match="asof_config"):
            Link.from_features(
                jointype,
                left,
                right,
                Feature(name="a", options={"side": "l"}),
                Feature(name="b", options={"side": "r"}),
                asof_config=config,
            )

    def test_jointype_enum_and_str_forms_agree(self) -> None:
        left, right = _specs()
        lf, rf = Feature(name="a", options={"side": "l"}), Feature(name="b", options={"side": "r"})
        assert Link.from_features(JoinType.INNER, left, right, lf, rf) == Link.from_features(
            "inner", left, right, lf, rf
        )

    def test_shared_equal_keys_are_dropped(self) -> None:
        left, right = _specs()
        built = Link.from_features(
            "inner",
            left,
            right,
            Feature(name="a", options={"shared": "x", "side": "l"}),
            Feature(name="b", options={"shared": "x", "side": "r"}),
        )
        assert built.left_discriminator == {"side": "l"}
        assert built.right_discriminator == {"side": "r"}

    @pytest.mark.parametrize(
        "left_opts, right_opts, expected_left, expected_right",
        [
            ({"side": "l", "extra": 1}, {"side": "r"}, {"side": "l", "extra": 1}, {"side": "r"}),
            ({"side": "l"}, {"side": "r", "extra": 1}, {"side": "l"}, {"side": "r", "extra": 1}),
            ({"files": ["a", "b"]}, {"files": ["a", "c"]}, {"files": ["a", "b"]}, {"files": ["a", "c"]}),
            ({"cfg": {"k": 1}}, {"cfg": {"k": 2}}, {"cfg": {"k": 1}}, {"cfg": {"k": 2}}),
        ],
        ids=["left_only_key", "right_only_key", "list_value", "dict_value"],
    )
    def test_differing_keys_land_on_their_side(
        self,
        left_opts: dict[str, Any],
        right_opts: dict[str, Any],
        expected_left: dict[str, Any],
        expected_right: dict[str, Any],
    ) -> None:
        left, right = _specs()
        built = Link.from_features(
            "inner", left, right, Feature(name="a", options=left_opts), Feature(name="b", options=right_opts)
        )
        assert built.left_discriminator == expected_left
        assert built.right_discriminator == expected_right

    def test_differing_context_key_is_ignored(self) -> None:
        left, right = _specs()
        lf = Feature(name="a", options=Options(group={"side": "l"}, context={"note": "x"}))
        rf = Feature(name="b", options=Options(group={"side": "r"}, context={"note": "y"}))
        built = Link.from_features("inner", left, right, lf, rf)
        assert built.left_discriminator == {"side": "l"}
        assert built.right_discriminator == {"side": "r"}

    def test_context_only_difference_raises(self) -> None:
        left, right = _specs()
        lf = Feature(name="a", options=Options(group={"side": "s"}, context={"note": "x"}))
        rf = Feature(name="b", options=Options(group={"side": "s"}, context={"note": "y"}))
        with pytest.raises(ValueError, match="context options are ignored"):
            Link.from_features("inner", left, right, lf, rf)

    def test_mutating_a_list_option_afterwards_does_not_change_the_link(self) -> None:
        left, right = _specs()
        files = ["a", "b"]
        link = Link.from_features(
            "inner",
            left,
            right,
            Feature(name="a", options={"files": files}),
            Feature(name="b", options={"files": ["c"]}),
        )
        before = hash(link)
        files.append("z")
        assert link.left_discriminator == {"files": ["a", "b"]}
        assert hash(link) == before

    @pytest.mark.parametrize(
        "left_opts, right_opts, side",
        [
            ({"side": "s"}, {"side": "s", "extra": 1}, "left"),
            ({"side": "s", "extra": 1}, {"side": "s"}, "right"),
        ],
        ids=["left_empty", "right_empty"],
    )
    def test_empty_side_raises_naming_it(
        self, left_opts: dict[str, Any], right_opts: dict[str, Any], side: str
    ) -> None:
        left, right = _specs()
        with pytest.raises(ValueError, match=side):
            Link.from_features(
                "inner", left, right, Feature(name="a", options=left_opts), Feature(name="b", options=right_opts)
            )


class _BrokenRepr:
    def __repr__(self) -> str:
        raise RuntimeError("no repr")


class TestLinkStr:
    def test_a_raising_value_repr_does_not_break_str(self) -> None:
        link = _hand_written({"table": _BrokenRepr()}, {"table": "items"})
        text = str(link)
        assert "left_discriminator=" in text
        assert "_BrokenRepr" in text

    def test_includes_discriminators(self) -> None:
        link = _hand_written({"table": "orders"}, {"table": "items"})
        text = str(link)
        assert "left_discriminator=" in text
        assert "right_discriminator=" in text
        assert "'orders'" in text
        assert "'items'" in text

    def test_without_discriminators_keeps_the_old_format(self) -> None:
        left, right = _specs()
        link = Link.inner(left, right)
        expected = (
            f"{link.jointype.value} {DiscriminatorFG.get_class_name()} {link.left_index} "
            f"{DiscriminatorFG.get_class_name()} {link.right_index} {link.uuid}"
        )
        assert str(link) == expected

    @pytest.mark.parametrize(
        "discriminator",
        [{"password": "hunter2"}, {"dsn": "postgresql://user:hunter2@host/db"}],  # nosec B105
        ids=["secret_key", "credential_value"],
    )
    def test_masks_secrets(self, discriminator: dict[str, Any]) -> None:
        link = _hand_written(discriminator, {"table": "items"})
        assert "hunter2" not in str(link)
