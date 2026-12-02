"""False-positive guards of the equi-join timezone check on pyarrow; the negative case is in MergeEngineSuite."""

import pytest

from mloda.user import Index
from mloda.user import JoinType
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_merge_engine import PyArrowMergeEngine
from mloda._testing.compute_framework.merge_suite import make_merge_link

import logging

logger = logging.getLogger(__name__)

try:
    import pyarrow as pa
except ImportError:
    logger.warning("PyArrow is not installed. Some tests will be skipped.")
    pa = None  # type: ignore[assignment, unused-ignore]


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestPyArrowEquiJoinTimezoneContract:
    """Narrow cross-side timezone guard on the equi-join path."""

    def test_inner_equi_join_string_keys_still_legal(self) -> None:
        """Narrow-policy guard: a STRING-key equi-join must not be touched by the temporal
        timezone guard and must keep working exactly as before."""
        left = pa.Table.from_pydict({"k": ["a", "b"], "lv": [1, 2]})
        right = pa.Table.from_pydict({"k": ["a"], "rv": ["A"]})

        engine = PyArrowMergeEngine()
        link = make_merge_link(JoinType.INNER, Index(("k",)), Index(("k",)))
        result = engine.merge(left, right, link)

        rows = result.to_pylist()
        assert len(rows) == 1
        assert rows[0]["k"] == "a"
        assert rows[0]["rv"] == "A"

    def test_inner_equi_join_integer_keys_still_legal(self) -> None:
        """Narrow-policy guard: an INTEGER-key equi-join must remain legal and unchanged."""
        left = pa.Table.from_pydict({"k": [1, 2], "lv": [1, 2]})
        right = pa.Table.from_pydict({"k": [1], "rv": ["A"]})

        engine = PyArrowMergeEngine()
        link = make_merge_link(JoinType.INNER, Index(("k",)), Index(("k",)))
        result = engine.merge(left, right, link)

        rows = result.to_pylist()
        assert len(rows) == 1
        assert rows[0]["k"] == 1
        assert rows[0]["rv"] == "A"
