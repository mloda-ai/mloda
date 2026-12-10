import gc

from mloda.core.abstract_plugins.components.subclass_registry import SubclassRegistry


class _Base:
    pass


def test_generation_changes_when_member_added() -> None:
    registry: SubclassRegistry[type] = SubclassRegistry()
    before = registry.generation()

    class _Child(_Base):
        pass

    registry.add(_Child)
    after = registry.generation()

    assert after[0] == before[0] + 1
    assert after[1] == before[1] + 1


def test_members_returns_added_class() -> None:
    registry: SubclassRegistry[type] = SubclassRegistry()

    class _Child(_Base):
        pass

    registry.add(_Child)
    members = registry.members()

    assert _Child in members


def test_snapshot_invalidated_on_gc_start() -> None:
    registry: SubclassRegistry[type] = SubclassRegistry()

    class _Child(_Base):
        pass

    registry.add(_Child)
    first = registry.members()
    registry._on_gc("start", {})
    second = registry.members()

    assert first == second
    assert _Child in second


def test_gc_callback_registered() -> None:
    registry: SubclassRegistry[type] = SubclassRegistry()

    assert registry._on_gc in gc.callbacks
