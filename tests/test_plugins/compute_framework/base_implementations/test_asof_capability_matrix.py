"""Regression-lock for the per-backend as-of (point-in-time join) capability matrix.

Pins each real merge engine's ``nearest`` / ``exclude_exact`` / ``timedelta_*`` (per time-column kind) behavior.
Keep ``ASOF_CAPABILITY_MATRIX`` in sync with docs/docs/in_depth/join_data.md.
"""

from typing import Any

import pyarrow as pa
import pytest

from mloda._testing.compute_framework.merge_suite import ASOF_SCENARIOS, _norm, make_merge_link
from mloda._testing.framework_adapter import (
    DuckDBAdapter,
    FrameworkAdapter,
    PandasAdapter,
    PolarsAdapter,
    PolarsLazyAdapter,
    PyArrowAdapter,
    PythonDictAdapter,
    SqliteAdapter,
    to_arrow_table,
)
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
from mloda.user import Index


# Mirrors docs/docs/in_depth/join_data.md; update both together.
# True = the capability succeeds, False = the join raises ValueError (the documented error).
# The timedelta_* rows are the "timedelta_*" scenarios of AsofMergeEngineSuite (matched values asserted).
# spark is excluded (its tests run only in the spark tox env); it mirrors duckdb on nearest and exclude_exact
# and holds no duration time columns. sqlite cannot hold durations, so it has no timedelta_duration row.
ASOF_CAPABILITY_MATRIX: dict[str, dict[str, bool]] = {
    "pandas": {
        "nearest": True,
        "exclude_exact": True,
        "timedelta_naive": True,
        "timedelta_aware": True,
        "timedelta_date": True,
        "timedelta_duration": True,
    },
    "polars": {
        "nearest": True,
        "exclude_exact": True,
        "timedelta_naive": True,
        "timedelta_aware": True,
        "timedelta_date": True,
        "timedelta_duration": True,
    },
    "polars_lazy": {
        "nearest": True,
        "exclude_exact": True,
        "timedelta_naive": True,
        "timedelta_aware": True,
        "timedelta_date": True,
        "timedelta_duration": True,
    },
    "python_dict": {
        "nearest": True,
        "exclude_exact": True,
        "timedelta_naive": True,
        "timedelta_aware": True,
        "timedelta_date": True,
        "timedelta_duration": True,
    },
    "pyarrow": {
        "nearest": False,
        "exclude_exact": False,
        "timedelta_naive": True,
        "timedelta_aware": True,
        "timedelta_date": True,
        "timedelta_duration": False,
    },
    "duckdb": {
        "nearest": False,
        "exclude_exact": True,
        "timedelta_naive": True,
        "timedelta_aware": True,
        "timedelta_date": True,
        "timedelta_duration": True,
    },
    "sqlite": {
        "nearest": False,
        "exclude_exact": True,
        "timedelta_naive": True,
        "timedelta_aware": True,
        "timedelta_date": True,
    },
}

# Substring each rejecting backend's ValueError message must contain, so an unrelated
# ValueError cannot silently satisfy the test.
_RAISE_MATCH = {
    "nearest": "nearest",
    "exclude_exact": "allow_exact_matches",
    "timedelta_duration": "(?i)duration",
}

# Right value matched by a succeeding join.
_MATCHED_RV = {"nearest": 1.0, "exclude_exact": 2.0}

BACKEND_ADAPTERS: dict[str, type[FrameworkAdapter]] = {
    "pandas": PandasAdapter,
    "polars": PolarsAdapter,
    "polars_lazy": PolarsLazyAdapter,
    "python_dict": PythonDictAdapter,
    "pyarrow": PyArrowAdapter,
    "duckdb": DuckDBAdapter,
    "sqlite": SqliteAdapter,
}


def _config_for(capability: str) -> AsOfJoinConfig:
    if capability == "nearest":
        return AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="nearest")
    if capability == "exclude_exact":
        return AsOfJoinConfig(
            left_time_column="t", right_time_column="t", direction="backward", allow_exact_matches=False
        )
    return AsOfJoinConfig(left_time_column="t", right_time_column="t", **ASOF_SCENARIOS[capability]["cfg_kwargs"])


def _frames(adapter: FrameworkAdapter, capability: str) -> tuple[Any, Any]:
    if capability in ASOF_SCENARIOS:
        scenario = ASOF_SCENARIOS[capability]
        types = {col: pa.type_for_alias(alias) for col, alias in scenario.get("arrow_types", {}).items()}
        return (
            adapter.from_arrow(to_arrow_table(scenario["left"], types)),
            adapter.from_arrow(to_arrow_table(scenario["right"], types)),
        )
    # Numeric time column for nearest and exclude_exact.
    left = pa.Table.from_pylist([{"k": 1, "t": 10, "lv": 100}])
    right = pa.Table.from_pylist([{"k": 1, "t": 10, "rv": 1.0}, {"k": 1, "t": 8, "rv": 2.0}])
    return adapter.from_arrow(left), adapter.from_arrow(right)


def _params() -> list[Any]:
    params: list[Any] = []
    for backend, capabilities in ASOF_CAPABILITY_MATRIX.items():
        missing = not BACKEND_ADAPTERS[backend]().is_available()
        for capability in capabilities:
            params.append(
                pytest.param(
                    backend,
                    capability,
                    id=f"{backend}-{capability}",
                    marks=pytest.mark.skipif(missing, reason=f"Optional dependency for {backend} is not installed."),
                )
            )
    return params


@pytest.mark.parametrize("backend, capability", _params())
def test_asof_capability_matrix(backend: str, capability: str) -> None:
    """Each (backend, capability) must match the documented matrix against the real engine, through merge()."""
    expected = ASOF_CAPABILITY_MATRIX[backend][capability]

    adapter = BACKEND_ADAPTERS[backend]()
    with adapter:
        engine = adapter.compute_framework().merge_engine()(adapter.connection)

        left, right = _frames(adapter, capability)
        index = Index(("k",))
        link = make_merge_link(JoinType.ASOF, index, index, _config_for(capability))

        if expected:
            rows = adapter.rows(engine.merge(left, right, link))
            if capability in ASOF_SCENARIOS:
                rows.sort(key=lambda row: row["lv"])
                assert [_norm(row["rv"]) for row in rows] == ASOF_SCENARIOS[capability]["expected_rv"]
            else:
                assert [row["lv"] for row in rows] == [100]
                assert [_norm(row["rv"]) for row in rows] == [_MATCHED_RV[capability]]
        else:
            with pytest.raises(ValueError, match=_RAISE_MATCH[capability]):
                adapter.rows(engine.merge(left, right, link))
