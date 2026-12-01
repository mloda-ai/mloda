"""False-positive guards of the equi-join timezone check on pandas; the negative case is in MergeEngineSuite."""

import pytest

from mloda.user import Index
from mloda.user import JoinType
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_merge_engine import PandasMergeEngine
from mloda._testing.compute_framework.merge_suite import make_merge_link

import logging

logger = logging.getLogger(__name__)

try:
    import pandas as pd
except ImportError:
    logger.warning("Pandas is not installed. Some tests will be skipped.")
    pd = None


@pytest.mark.skipif(pd is None, reason="Pandas is not installed. Skipping this test.")
class TestPandasEquiJoinTimezoneContract:
    """Narrow cross-side timezone guard on the equi-join path."""

    def test_inner_equi_join_string_keys_still_legal(self) -> None:
        """Narrow-policy guard: a STRING-key equi-join must not be touched by the temporal
        timezone guard and must keep working exactly as before."""
        left = pd.DataFrame({"k": ["a", "b"], "lv": [1, 2]})
        right = pd.DataFrame({"k": ["a"], "rv": [7.0]})

        engine = PandasMergeEngine()
        link = make_merge_link(JoinType.INNER, Index(("k",)), Index(("k",)))
        result = engine.merge(left, right, link)

        rows = result.to_dict(orient="records")
        assert len(rows) == 1
        assert rows[0]["k"] == "a"
        assert rows[0]["rv"] == 7.0

    def test_inner_equi_join_integer_keys_still_legal(self) -> None:
        """Narrow-policy guard: an INTEGER-key equi-join must remain legal and unchanged."""
        left = pd.DataFrame({"k": [1, 2], "lv": [1, 2]})
        right = pd.DataFrame({"k": [1], "rv": [7.0]})

        engine = PandasMergeEngine()
        link = make_merge_link(JoinType.INNER, Index(("k",)), Index(("k",)))
        result = engine.merge(left, right, link)

        rows = result.to_dict(orient="records")
        assert len(rows) == 1
        assert rows[0]["k"] == 1
        assert rows[0]["rv"] == 7.0
