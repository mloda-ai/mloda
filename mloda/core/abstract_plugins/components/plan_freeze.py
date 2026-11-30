"""Read-only containers and the error raised when a compiled plan is written to."""

from collections.abc import Iterable
from copy import deepcopy
from typing import Any, NoReturn


class _NoKey:
    def __reduce__(self) -> str:
        return "_NO_KEY"


_NO_KEY = _NoKey()

_ALTERNATIVES = (
    "Set it before prepare, or pass per-run values as run inputs "
    "(run(api_data=...), run(artifacts=...) read through the step view)."
)


class FrozenPlanError(TypeError):
    """Raised on a write into a plan that mloda.prepare() already compiled."""


def option_write_error(key: Any, label: str = "options") -> FrozenPlanError:
    return FrozenPlanError(
        f"Cannot write {label} key {key!r}: {label} are fixed once mloda.prepare() compiled the plan. {_ALTERNATIVES}"
    )


def nested_option_error(key: Any) -> FrozenPlanError:
    return FrozenPlanError(
        f"Cannot modify the value of option {key!r}: options are fixed once mloda.prepare() compiled the plan. "
        f"{_ALTERNATIVES}"
    )


def check_options_writable(options: Any, key: Any = "<options>") -> None:
    """Bound as Options._check_writable; a def of that name would taint every set() call in the match sweep."""
    if options.__dict__.get("_frozen"):
        raise option_write_error(key)


def attribute_write_error(owner: str, attribute: str) -> FrozenPlanError:
    return FrozenPlanError(
        f"Cannot set {attribute!r} on a frozen {owner}: the plan is fixed once mloda.prepare() compiled it. "
        f"{_ALTERNATIVES}"
    )


def _rebuild(cls: Any, label: str, key: Any) -> Any:
    """Unpickle step: an empty container, filled by __setstate__ so pickle memoizes it first."""
    obj = cls.__new__(cls)
    obj.label = label
    obj.key = key
    return obj


class ReadOnlyDict(dict[Any, Any]):
    """A dict that raises FrozenPlanError on every write; dict(), {**d} and copy() give plain dicts."""

    def __init__(self, data: Any = (), label: str = "options", key: Any = _NO_KEY) -> None:
        super().__init__(data)
        self.label = label
        self.key = key

    def _raise_if_nested(self) -> None:
        if self.key is not _NO_KEY:
            raise nested_option_error(self.key)

    def _blocked_key(self, key: Any, *_: Any) -> NoReturn:
        self._raise_if_nested()
        raise option_write_error(key, self.label)

    def _blocked_many(self, *args: Any, **kwargs: Any) -> NoReturn:
        self._raise_if_nested()
        raise option_write_error(sorted({*dict(*args), *kwargs}, key=str), self.label)

    def _blocked_all(self, *_: Any) -> NoReturn:
        self._raise_if_nested()
        raise option_write_error("<all>", self.label)

    __setitem__ = __delitem__ = pop = setdefault = _blocked_key
    update = __ior__ = _blocked_many
    popitem = clear = _blocked_all

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild, (ReadOnlyDict, self.label, self.key), dict(self))

    def __setstate__(self, state: dict[Any, Any]) -> None:
        dict.update(self, state)

    def __copy__(self) -> dict[Any, Any]:
        return dict(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[Any, Any]:
        out: dict[Any, Any] = {}
        memo[id(self)] = out
        out.update((deepcopy(k, memo), deepcopy(v, memo)) for k, v in self.items())
        return out


class ReadOnlyList(list[Any]):
    """A list that raises FrozenPlanError on every write; list(), x[:] and copy() give plain lists."""

    def __init__(self, iterable: Iterable[Any] = (), key: Any = _NO_KEY) -> None:
        super().__init__(iterable)
        self.label = "options"
        self.key = key

    def _blocked(self, *_: Any) -> NoReturn:
        raise nested_option_error(self.key)

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _blocked
    append = extend = insert = remove = clear = reverse = _blocked
    pop = sort = _blocked  # type: ignore[assignment]

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild, (ReadOnlyList, self.label, self.key), list(self))

    def __setstate__(self, state: list[Any]) -> None:
        list.extend(self, state)

    def __copy__(self) -> list[Any]:
        return list(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        out: list[Any] = []
        memo[id(self)] = out
        out.extend(deepcopy(v, memo) for v in self)
        return out


class ReadOnlySet(set[Any]):
    """A set that raises FrozenPlanError on every write; set(), copy() give plain sets."""

    def __init__(self, iterable: Iterable[Any] = (), label: str = "features", key: Any = _NO_KEY) -> None:
        super().__init__(iterable)
        self.label = label
        self.key = key

    def _blocked(self, *_: Any) -> NoReturn:
        if self.key is not _NO_KEY:
            raise nested_option_error(self.key)
        raise FrozenPlanError(
            f"Cannot modify the {self.label} set: the plan is fixed once mloda.prepare() compiled it. {_ALTERNATIVES}"
        )

    add = discard = remove = pop = clear = update = _blocked
    difference_update = intersection_update = symmetric_difference_update = _blocked
    __ior__ = __iand__ = __isub__ = __ixor__ = _blocked

    def __repr__(self) -> str:
        return repr(set(self))

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild, (ReadOnlySet, self.label, self.key), list(self))

    def __setstate__(self, state: list[Any]) -> None:
        set.update(self, state)

    def __copy__(self) -> set[Any]:
        return set(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> set[Any]:
        out: set[Any] = set()
        memo[id(self)] = out
        out.update(deepcopy(v, memo) for v in self)
        return out


def freeze_value(value: Any, key: Any, memo: dict[int, Any]) -> Any:
    """Read-only copy of plain list, dict, set (and tuples holding them); other objects are returned as is."""
    kind = type(value)
    if kind not in (list, dict, set, tuple):
        return value
    if id(value) in memo:
        return memo[id(value)]
    if kind is list:
        frozen_list = ReadOnlyList(key=key)
        memo[id(value)] = frozen_list
        list.extend(frozen_list, (freeze_value(v, key, memo) for v in value))
        return frozen_list
    if kind is dict:
        frozen_dict = ReadOnlyDict({}, "options", key)
        memo[id(value)] = frozen_dict
        dict.update(frozen_dict, ((k, freeze_value(v, key, memo)) for k, v in value.items()))
        return frozen_dict
    if kind is set:
        frozen_set = ReadOnlySet((freeze_value(v, key, memo) for v in value), "options", key)
        memo[id(value)] = frozen_set
        return frozen_set
    items = [freeze_value(v, key, memo) for v in value]
    if id(value) in memo:
        return memo[id(value)]
    result = value if all(a is b for a, b in zip(items, value)) else tuple(items)
    memo[id(value)] = result
    return result
