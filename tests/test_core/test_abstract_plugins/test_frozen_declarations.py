"""PROPERTY_MAPPING and PUBLIC_CREDENTIAL_KEYS freeze when a FeatureGroup registers.

The per-generation key caches read each group's declarations once, so a later edit would go unseen.
"""

from __future__ import annotations

import weakref
from types import MappingProxyType
from typing import Any, ClassVar, TypeVar

import pytest

from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.interfaces.service.request import caller_refused_option_keys
from mloda.provider import PropertySpec, property_spec
from tests.helpers.subclass_walks import collect_until_dead

ISSUES_URL = "github.com/mloda-ai/mloda/issues"

_G = TypeVar("_G", bound=type[FeatureGroup])


def _spec(text: str = "Frozen key.") -> PropertySpec:
    return PropertySpec(text, default=None)


def _assert_refusal(error: pytest.ExceptionInfo[TypeError], class_name: str, attribute: str) -> None:
    message = str(error.value)
    assert class_name in message
    assert attribute in message
    assert ISSUES_URL in message


class TestTheMappingIsReadOnlyAfterRegistration:
    @pytest.mark.parametrize("inherited", [False, True], ids=["own", "inherited"])
    @pytest.mark.parametrize("operation", ["set", "delete"])
    def test_a_late_caller_locked_key_edit_is_refused_so_the_cached_keys_stay_true(
        self, operation: str, inherited: bool
    ) -> None:
        class FrzEditParentFG(FeatureGroup):
            PROPERTY_MAPPING = {"frz_open": _spec()}

        group: type[FeatureGroup] = type("FrzEditChildFG", (FrzEditParentFG,), {}) if inherited else FrzEditParentFG
        assert "frz_locked_late" not in caller_refused_option_keys()
        mapping: Any = group.PROPERTY_MAPPING
        with pytest.raises(TypeError):
            if operation == "set":
                mapping["frz_locked_late"] = property_spec("Locked.", default=None, caller_settable=False)
            else:
                del mapping["frz_open"]

        assert set(mapping) == {"frz_open"}
        assert set(FrzEditParentFG.PROPERTY_MAPPING or {}) == {"frz_open"}
        assert "frz_locked_late" not in caller_refused_option_keys()

    def test_the_frozen_mapping_is_a_copy_of_the_body_dict(self) -> None:
        original = {"frz_a": _spec()}

        class FrzCopyFG(FeatureGroup):
            PROPERTY_MAPPING = original

        original["frz_b"] = _spec()
        del original["frz_a"]

        assert FrzCopyFG.PROPERTY_MAPPING is not None
        assert set(FrzCopyFG.PROPERTY_MAPPING) == {"frz_a"}


class TestReassigningADeclarationIsRefused:
    @pytest.mark.parametrize("operation", ["assign", "delete"])
    @pytest.mark.parametrize(
        ("attribute", "value", "replacement"),
        [
            ("PROPERTY_MAPPING", {"frz_a": _spec()}, {"frz_b": _spec()}),
            ("PUBLIC_CREDENTIAL_KEYS", ("frz_pub_a",), ("frz_pub_b",)),
        ],
    )
    def test_reassigning_or_deleting_a_declaration_raises_naming_class_attribute_and_issues(
        self, attribute: str, value: Any, replacement: Any, operation: str
    ) -> None:
        group = type("FrzDeclaredFG", (FeatureGroup,), {attribute: value})
        before = getattr(group, attribute)

        with pytest.raises(TypeError) as error:
            if operation == "assign":
                setattr(group, attribute, replacement)
            else:
                delattr(group, attribute)
        _assert_refusal(error, "FrzDeclaredFG", attribute)
        assert attribute in vars(group)
        assert getattr(group, attribute) == before

    def test_a_group_without_a_mapping_keeps_none_and_cannot_gain_one_later(self) -> None:
        class FrzNoMappingFG(FeatureGroup):
            pass

        class FrzExplicitNoneFG(FeatureGroup):
            PROPERTY_MAPPING = None

        with pytest.raises(TypeError) as error:
            FrzNoMappingFG.PROPERTY_MAPPING = {"frz_a": _spec()}
        _assert_refusal(error, "FrzNoMappingFG", "PROPERTY_MAPPING")
        assert FrzNoMappingFG.PROPERTY_MAPPING is None
        assert FrzExplicitNoneFG.PROPERTY_MAPPING is None

    def test_a_class_decorator_assigning_the_mapping_raises(self) -> None:
        def assign_mapping(cls: _G) -> _G:
            cls.PROPERTY_MAPPING = {"frz_decorated": _spec()}
            return cls

        with pytest.raises(TypeError) as error:

            @assign_mapping
            class FrzDecoratedFG(FeatureGroup):
                pass

        _assert_refusal(error, "FrzDecoratedFG", "PROPERTY_MAPPING")

    def test_a_hook_assigning_after_super_init_subclass_raises(self) -> None:
        class FrzLateHookBase(FeatureGroup):
            def __init_subclass__(cls, **kwargs: Any) -> None:
                super().__init_subclass__(**kwargs)
                cls.PROPERTY_MAPPING = {"frz_late_hook": _spec()}

        with pytest.raises(TypeError) as error:

            class FrzLateHookChildFG(FrzLateHookBase):
                pass

        _assert_refusal(error, "FrzLateHookChildFG", "PROPERTY_MAPPING")


class TestWhatStaysAllowed:
    def test_a_hook_assigning_before_super_init_subclass_sets_the_frozen_mapping(self) -> None:
        class FrzEarlyHookBase(FeatureGroup):
            def __init_subclass__(cls, **kwargs: Any) -> None:
                cls.PROPERTY_MAPPING = {"frz_early_hook": _spec()}
                super().__init_subclass__(**kwargs)

        class FrzEarlyHookChildFG(FrzEarlyHookBase):
            pass

        mapping: Any = FrzEarlyHookChildFG.PROPERTY_MAPPING
        assert set(mapping) == {"frz_early_hook"}
        with pytest.raises(TypeError):
            mapping["frz_more"] = _spec()

    def test_an_unrelated_class_attribute_stays_assignable(self) -> None:
        class FrzOtherAttrFG(FeatureGroup):
            FRZ_MARKER: ClassVar[int] = 0
            PROPERTY_MAPPING = {"frz_a": _spec()}

        FrzOtherAttrFG.FRZ_MARKER = 1
        assert FrzOtherAttrFG.FRZ_MARKER == 1


class TestInheritance:
    def test_a_subclass_cannot_reassign_the_inherited_mapping(self) -> None:
        class FrzInhParentFG(FeatureGroup):
            PROPERTY_MAPPING = {"frz_parent": _spec()}

        class FrzInhChildFG(FrzInhParentFG):
            pass

        with pytest.raises(TypeError):
            FrzInhChildFG.PROPERTY_MAPPING = {"frz_child": _spec()}
        assert set(FrzInhParentFG.PROPERTY_MAPPING or {}) == {"frz_parent"}

    def test_a_plain_mixin_mapping_is_copied_into_a_read_only_child_mapping(self) -> None:
        mixin_mapping = {"frz_mixin": _spec()}

        class FrzMixin:
            PROPERTY_MAPPING = mixin_mapping

        group: Any = type("FrzMixedFG", (FrzMixin, FeatureGroup), {})

        mapping: Any = group.PROPERTY_MAPPING
        assert mapping is not mixin_mapping
        with pytest.raises(TypeError):
            mapping["frz_more"] = _spec()
        mixin_mapping["frz_late"] = _spec()
        assert set(group.PROPERTY_MAPPING or {}) == {"frz_mixin"}
        assert set(FrzMixin.PROPERTY_MAPPING) == {"frz_mixin", "frz_late"}


class TestCredentialKeysAreStoredAsATuple:
    @pytest.mark.parametrize("declared", [["frz_k1", "frz_k2"], {"frz_k1", "frz_k2"}], ids=["list", "set"])
    def test_a_list_or_set_declaration_becomes_an_uneditable_tuple(self, declared: Any) -> None:
        group: Any = type("FrzCredKeysFG", (FeatureGroup,), {"PUBLIC_CREDENTIAL_KEYS": declared})

        keys = group.PUBLIC_CREDENTIAL_KEYS
        assert isinstance(keys, tuple)
        assert set(keys) == {"frz_k1", "frz_k2"}
        assert not hasattr(keys, "append")
        assert not hasattr(keys, "add")


class TestTheBaseClassIsFrozen:
    @pytest.mark.parametrize(
        ("attribute", "value"),
        [("PROPERTY_MAPPING", {"frz_base": _spec()}), ("PUBLIC_CREDENTIAL_KEYS", ("frz_base_pub",))],
    )
    def test_assigning_a_declaration_on_feature_group_itself_raises(
        self, attribute: str, value: Any, request: pytest.FixtureRequest
    ) -> None:
        original = FeatureGroup.__dict__[attribute]
        request.addfinalizer(lambda: type.__setattr__(FeatureGroup, attribute, original))

        with pytest.raises(TypeError):
            setattr(FeatureGroup, attribute, value)
        assert FeatureGroup.__dict__[attribute] is original


class TestInheritedDeclarationsArePinnedAtRegistration:
    def test_a_mixin_proxy_is_copied_so_its_backing_dict_cannot_change_the_child(self) -> None:
        backing = {"frz_proxied": _spec()}

        class FrzProxyMixin:
            PROPERTY_MAPPING = MappingProxyType(backing)

        group: Any = type("FrzProxiedFG", (FrzProxyMixin, FeatureGroup), {})
        backing["frz_late"] = _spec()

        assert set(group.PROPERTY_MAPPING) == {"frz_proxied"}

    def test_reassigning_a_mixin_credential_declaration_does_not_change_the_child(self) -> None:
        class FrzCredMixin:
            PUBLIC_CREDENTIAL_KEYS: Any = ("k",)

        group: Any = type("FrzCredMixedFG", (FrzCredMixin, FeatureGroup), {})
        FrzCredMixin.PUBLIC_CREDENTIAL_KEYS = ("other",)

        assert tuple(group.PUBLIC_CREDENTIAL_KEYS) == ("k",)
        assert "PUBLIC_CREDENTIAL_KEYS" in vars(group)


class TestReadsStillWork:
    def test_dict_copy_equality_and_spread_in_a_subclass_body(self) -> None:
        spec, extra = _spec(), _spec("Extra key.")

        class FrzReadParentFG(FeatureGroup):
            PROPERTY_MAPPING = {"frz_a": spec}

        assert FrzReadParentFG.PROPERTY_MAPPING is not None
        assert dict(FrzReadParentFG.PROPERTY_MAPPING) == {"frz_a": spec}
        assert FrzReadParentFG.PROPERTY_MAPPING == {"frz_a": spec}
        assert FrzReadParentFG.declared_option_keys() == {"frz_a"}

        class FrzReadInheritingFG(FrzReadParentFG):
            pass

        assert FrzReadInheritingFG.PROPERTY_MAPPING == {"frz_a": spec}

        class FrzReadChildFG(FrzReadParentFG):
            PROPERTY_MAPPING = {**(FrzReadParentFG.PROPERTY_MAPPING or {}), "frz_b": extra}

        assert FrzReadChildFG.PROPERTY_MAPPING == {"frz_a": spec, "frz_b": extra}


class TestRegistrationHoldsNoStrongReference:
    def test_a_frozen_group_is_collected_once_unreferenced(self) -> None:
        group = type("FrzCollectedFG", (FeatureGroup,), {"PROPERTY_MAPPING": {"frz_a": _spec()}})
        reference = weakref.ref(group)
        del group

        assert collect_until_dead(reference)
