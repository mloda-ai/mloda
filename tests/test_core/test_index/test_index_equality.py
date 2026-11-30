from __future__ import annotations

import copy
import pickle  # nosec B403
from dataclasses import FrozenInstanceError

import pytest

from mloda.user import Index


class TestIndexEquality:
    """Unit tests for Index.__eq__ / __hash__ per Python's data model."""

    def test_eq_none_returns_false(self) -> None:
        """Comparing an Index against None must be False, not raise."""
        assert (Index(("a",)) == None) is False  # noqa: E711

    def test_membership_check_with_mixed_list(self) -> None:
        """`in` must fall through non-Index elements without raising."""
        assert Index(("a",)) in ["x", Index(("a",))]

    def test_dict_lookup_with_colliding_tuple_key_misses(self) -> None:
        """A plain tuple key must never match an Index, even on hash collision."""
        d = {("a",): 1}
        assert d.get(Index(("a",))) is None  # type: ignore[call-overload]

    def test_two_indexes_not_equal(self) -> None:
        """Real Index-to-Index comparison still works after the fix."""
        assert Index(("a",)) != Index(("b",))

    def test_rejects_attribute_writes(self) -> None:
        index = Index(("a",))
        with pytest.raises(FrozenInstanceError):
            index.index = ("b",)
        with pytest.raises(FrozenInstanceError):
            index.extra = 1  # type: ignore[attr-defined]

    @pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy, lambda x: pickle.loads(pickle.dumps(x))])  # nosec B301
    def test_copy_deepcopy_and_pickle_keep_equality(self, duplicate: object) -> None:
        index = Index(("a", "b"))
        restored = duplicate(index)  # type: ignore[operator]
        assert restored == index
        assert hash(restored) == hash(index)
