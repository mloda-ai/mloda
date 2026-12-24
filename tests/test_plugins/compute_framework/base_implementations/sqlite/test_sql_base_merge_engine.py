import inspect

from mloda_plugins.compute_framework.base_implementations.sql.sql_base_merge_engine import SqlBaseMergeEngine


def test_join_logic_has_no_jointype_param() -> None:
    sig = inspect.signature(SqlBaseMergeEngine.join_logic)
    assert "jointype" not in sig.parameters, "jointype is an unused parameter and should be removed"
