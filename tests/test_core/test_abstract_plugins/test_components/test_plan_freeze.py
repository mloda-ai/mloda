"""plan_freeze primitives: FrozenPlanError, ReadOnlyDict, ReadOnlySet, ReadOnlyList."""

import copy
import dataclasses
import pickle  # nosec B403
from collections.abc import Callable
from typing import Any

import pytest

from mloda.core.abstract_plugins.components.plan_freeze import (
    FrozenPlanError,
    ReadOnlyDict,
    ReadOnlyList,
    ReadOnlySet,
    freeze_value,
)
from mloda.user import Options


def _ro() -> ReadOnlyDict:
    return ReadOnlyDict({"k": 1, "j": 2}, "options")


def test_frozen_plan_error_is_a_type_error() -> None:
    assert issubclass(FrozenPlanError, TypeError)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.__setitem__("k", 5),
        lambda d: d.__delitem__("k"),
        lambda d: d.update({"k": 5}),
        lambda d: d.pop("k"),
        lambda d: d.setdefault("k", 5),
        lambda d: d.__ior__({"k": 5}),
    ],
    ids=["setitem", "delitem", "update", "pop", "setdefault", "ior"],
)
def test_read_only_dict_mutators_raise_naming_the_key(mutate: Callable[[ReadOnlyDict], Any]) -> None:
    ro = _ro()
    with pytest.raises(FrozenPlanError, match="k"):
        mutate(ro)
    assert dict(ro) == {"k": 1, "j": 2}


def test_read_only_dict_popitem_and_clear_raise() -> None:
    ro = _ro()
    with pytest.raises(FrozenPlanError):
        ro.popitem()
    with pytest.raises(FrozenPlanError):
        ro.clear()
    assert dict(ro) == {"k": 1, "j": 2}


def test_read_only_dict_copies_are_plain_and_writable() -> None:
    ro = _ro()
    for plain in (dict(ro), {**ro}, ro.copy()):
        assert type(plain) is dict
        plain["new"] = 1
    assert "new" not in ro


def test_read_only_dict_equals_plain_dict() -> None:
    assert _ro() == {"k": 1, "j": 2}
    assert "__eq__" not in ReadOnlyDict.__dict__
    assert "__hash__" not in ReadOnlyDict.__dict__


def test_read_only_dict_pickle_keeps_type() -> None:
    restored = pickle.loads(pickle.dumps(_ro()))  # nosec B301
    assert type(restored) is ReadOnlyDict
    assert restored == {"k": 1, "j": 2}
    with pytest.raises(FrozenPlanError):
        restored["k"] = 2


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.add(9),
        lambda s: s.discard(1),
        lambda s: s.remove(1),
        lambda s: s.pop(),
        lambda s: s.clear(),
        lambda s: s.update({9}),
        lambda s: s.__ior__({9}),
        lambda s: s.__iand__({9}),
        lambda s: s.__isub__({1}),
        lambda s: s.__ixor__({1}),
    ],
    ids=["add", "discard", "remove", "pop", "clear", "update", "ior", "iand", "isub", "ixor"],
)
def test_read_only_set_mutators_raise(mutate: Callable[[ReadOnlySet], Any]) -> None:
    s = ReadOnlySet({1, 2})
    with pytest.raises(FrozenPlanError):
        mutate(s)
    assert set(s) == {1, 2}


@pytest.mark.parametrize(
    ("value", "mutate"),
    [
        ({"a": 1}, lambda x: x.update({"a": 9})),
        ({"a": 1}, lambda x: x.pop("a")),
        ({"a": 1}, lambda x: x.clear()),
        ({"a": 1}, lambda x: x.__ior__({"a": 9})),
        ({"a": 1}, lambda x: x.popitem()),
        ({1, 2}, lambda x: x.discard(1)),
        ({1, 2}, lambda x: x.update({9})),
        ({1, 2}, lambda x: x.__ior__({9})),
        ({1, 2}, lambda x: x.clear()),
    ],
    ids=[
        "dict_update",
        "dict_pop",
        "dict_clear",
        "dict_ior",
        "dict_popitem",
        "set_discard",
        "set_update",
        "set_ior",
        "set_clear",
    ],
)
def test_keyed_read_only_dict_and_set_mutators_name_the_option(value: Any, mutate: Callable[[Any], Any]) -> None:
    ro = freeze_value(value, "k", {})
    with pytest.raises(FrozenPlanError, match="Cannot modify the value of option 'k'"):
        mutate(ro)
    assert ro == value


def test_read_only_set_pickle_keeps_type_and_equals_plain_set() -> None:
    restored = pickle.loads(pickle.dumps(ReadOnlySet({1, 2})))  # nosec B301
    assert type(restored) is ReadOnlySet
    assert restored == {1, 2}
    with pytest.raises(FrozenPlanError):
        restored.add(3)


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy], ids=["copy", "deepcopy"])
def test_read_only_dict_copy_module_gives_a_writable_plain_dict(duplicate: Callable[[Any], Any]) -> None:
    ro = ReadOnlyDict({"k": [1], "j": 2}, "options")
    plain = duplicate(ro)
    assert type(plain) is dict
    assert plain == {"k": [1], "j": 2}
    plain["x"] = 1
    assert "x" not in ro


def test_read_only_dict_deepcopy_copies_values() -> None:
    ro = ReadOnlyDict({"k": [1]}, "options")
    plain = copy.deepcopy(ro)
    plain["k"].append(2)
    assert ro["k"] == [1]


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy], ids=["copy", "deepcopy"])
def test_read_only_set_copy_module_gives_a_writable_plain_set(duplicate: Callable[[Any], Any]) -> None:
    ro = ReadOnlySet({1, 2})
    plain = duplicate(ro)
    assert type(plain) is set
    assert plain == {1, 2}
    plain.add(3)
    assert 3 not in ro


def _ro_list() -> ReadOnlyList:
    frozen = freeze_value([3, 1, 2], "k", {})
    assert type(frozen) is ReadOnlyList
    return frozen


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x: x.__setitem__(0, 9),
        lambda x: x.__setitem__(slice(0, 2), [9]),
        lambda x: x.__delitem__(0),
        lambda x: x.__iadd__([9]),
        lambda x: x.__imul__(2),
        lambda x: x.append(9),
        lambda x: x.extend([9]),
        lambda x: x.insert(0, 9),
        lambda x: x.pop(),
        lambda x: x.remove(1),
        lambda x: x.clear(),
        lambda x: x.sort(),
        lambda x: x.reverse(),
    ],
    ids=[
        "setitem",
        "setitem_slice",
        "delitem",
        "iadd",
        "imul",
        "append",
        "extend",
        "insert",
        "pop",
        "remove",
        "clear",
        "sort",
        "reverse",
    ],
)
def test_read_only_list_mutators_raise(mutate: Callable[[ReadOnlyList], Any]) -> None:
    ro = _ro_list()
    with pytest.raises(FrozenPlanError, match="'k'"):
        mutate(ro)
    assert list(ro) == [3, 1, 2]


def test_read_only_list_equals_plain_list_and_gives_plain_copies() -> None:
    ro = _ro_list()
    assert ro == [3, 1, 2]
    for plain in (list(ro), ro[:], ro + [4], ro.copy()):
        assert type(plain) is list
        plain.append(9)
    assert ro == [3, 1, 2]


@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy], ids=["copy", "deepcopy"])
def test_read_only_list_copy_module_gives_a_writable_plain_list(duplicate: Callable[[Any], Any]) -> None:
    ro = freeze_value([[1], 2], "k", {})
    plain = duplicate(ro)
    assert type(plain) is list
    assert plain == [[1], 2]
    plain.append(3)
    assert len(ro) == 2
    if duplicate is copy.deepcopy:
        assert type(plain[0]) is list
        plain[0].append(2)
        assert list(ro[0]) == [1]


@pytest.mark.parametrize("value", [[3, 1, 2], {"a": 1}], ids=["list", "dict"])
def test_rebuilding_a_read_only_container_from_its_iterator_keeps_the_type(value: Any) -> None:
    ro = freeze_value(value, "k", {})
    rebuilt = type(ro)(ro.items() if isinstance(value, dict) else iter(ro))
    assert type(rebuilt) is type(ro)
    assert rebuilt == ro


def test_dataclasses_asdict_keeps_the_items_of_a_frozen_list() -> None:
    @dataclasses.dataclass
    class Holder:
        items: Any

    assert dataclasses.asdict(Holder(freeze_value([3, 1, 2], "k", {}))) == {"items": [3, 1, 2]}


def _cyclic_list() -> Any:
    cyclic: list[Any] = [1]
    cyclic.append(cyclic)
    return freeze_value(cyclic, "k", {})


def _cyclic_dict() -> Any:
    cyclic: dict[str, Any] = {"a": 1}
    cyclic["self"] = cyclic
    return freeze_value(cyclic, "k", {})


def _cyclic_set() -> Any:
    options = Options(group={"s": set()})
    options.group["s"].add(options)
    options.freeze()
    return options.group["s"]


def _loops_back(value: Any) -> bool:
    if isinstance(value, set):
        return any(isinstance(e, Options) and e.group["s"] is value for e in value)
    return bool(value[1 if isinstance(value, list) else "self"] is value)


@pytest.mark.parametrize("build", [_cyclic_list, _cyclic_dict, _cyclic_set], ids=["list", "dict", "set"])
def test_a_cyclic_read_only_container_pickles_with_the_cycle_kept(build: Callable[[], Any]) -> None:
    original = build()
    restored = pickle.loads(pickle.dumps(original))  # nosec B301
    assert type(restored) is type(original)
    assert _loops_back(restored)
    if not isinstance(restored, set):
        with pytest.raises(FrozenPlanError, match="'k'"):
            restored.clear()


@pytest.mark.parametrize("build", [_cyclic_list, _cyclic_dict, _cyclic_set], ids=["list", "dict", "set"])
def test_a_cyclic_read_only_container_deepcopies_with_the_cycle_kept(build: Callable[[], Any]) -> None:
    original = build()
    duplicate = copy.deepcopy(original)
    assert type(duplicate) in (list, dict, set)
    assert duplicate is not original
    assert _loops_back(duplicate)


def test_read_only_set_repr_is_the_plain_set_repr() -> None:
    assert repr(ReadOnlySet({1})) == "{1}"
    assert repr(ReadOnlySet()) == repr(set())
