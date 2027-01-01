"""
Tests for PandasMergeEngine.merge_asof (point-in-time / as-of join).

Consumes the shared AsofMergeEngineSuite.
"""

from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

import pyarrow as pa
import pytest

from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import FrameworkAdapter, PandasAdapter
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.provider import Cause, FeatureGroup
from mloda.user import FeatureName
from mloda.user import ParallelizationMode
from mloda.user import Index
from mloda.user import Options
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinSpec, Link, JoinType
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_merge_engine import PandasMergeEngine

import logging

logger = logging.getLogger(__name__)

try:
    import pandas as pd
except ImportError:
    logger.warning("Pandas is not installed. Some tests will be skipped.")
    pd = None


class _TimedeltaAsofFG(FeatureGroup):
    """Mock feature group with a single by-key index column 'k' for asof factory tests."""

    def input_features(self, _options: Options, _feature_name: FeatureName) -> set[Any] | None:
        return None

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("k",))]


class TestPandasAsofMergeEngine(AsofMergeEngineSuite):
    """Unit tests for PandasMergeEngine.merge_asof."""

    adapter_class = PandasAdapter
    switched_off = {"test_coerce_text_side_without_values_joins_a_typed_side": Cause.BACKEND}

    @pytest.mark.parametrize("text_side", ["left", "right"])
    @pytest.mark.parametrize("cells", [[None, None], []], ids=["all_null", "zero_rows"])
    @pytest.mark.parametrize("other_kind", ["date", "timestamp"])
    def test_coerce_text_side_without_values_joins_a_typed_side(
        self, adapter: FrameworkAdapter, merge_engine: Any, text_side: str, cells: list[None], other_kind: str
    ) -> None:
        if cells:
            pytest.skip("pandas merge_asof rejects null time keys")
        super().test_coerce_text_side_without_values_joins_a_typed_side(
            adapter, merge_engine, text_side, cells, other_kind
        )

    @pytest.mark.parametrize("arrow_backed", [False, True], ids=["object_date", "arrow_date32"])
    @pytest.mark.parametrize("right_time_column", ["rt", "t"])
    def test_date_columns_keep_values_and_dtype_after_join(self, arrow_backed: bool, right_time_column: str) -> None:
        """Left dates stay on their own rows (unsorted input), right dates keep dtype, unmatched is null."""
        left_dates = [date(2021, 1, 10), date(9999, 12, 31), date(2021, 1, 5), date(2020, 1, 1)]
        right_dates = [date(2021, 1, 4), date(2021, 1, 9)]
        left = pd.DataFrame({"k": [1, 1, 1, 1], "t": left_dates, "lv": [1, 2, 3, 4]})
        right = pd.DataFrame({"k": [1, 1], right_time_column: right_dates, "rv": [10, 20]})
        if arrow_backed:
            left["t"] = left["t"].astype(pd.ArrowDtype(pa.date32()))
            right[right_time_column] = right[right_time_column].astype(pd.ArrowDtype(pa.date32()))
        left_dtype, right_dtype = left["t"].dtype, right[right_time_column].dtype

        cfg = AsOfJoinConfig(left_time_column="t", right_time_column=right_time_column, direction="backward")
        result = PandasMergeEngine().merge(
            left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        )

        assert result["t"].dtype == left_dtype
        rows = {int(r["lv"]): r for _, r in result.iterrows()}
        assert {lv: rows[lv]["t"] for lv in rows} == dict(zip([1, 2, 3, 4], left_dates))
        assert [rows[lv]["rv"] for lv in (1, 2, 3)] == [20, 20, 10]
        if right_time_column == "t":
            return
        assert result["rt"].dtype == right_dtype
        assert [rows[lv]["rt"] for lv in (1, 2, 3)] == [date(2021, 1, 9), date(2021, 1, 9), date(2021, 1, 4)]
        unmatched = rows[4]["rt"]
        assert pd.isna(unmatched)
        if not arrow_backed:
            assert unmatched is None

    @pytest.mark.parametrize(
        ("side", "extra", "suffixed", "expected"),
        [
            ("left", "rt", "rt_y", [date(2021, 1, 9), date(2021, 1, 4)]),
            ("right", "t", "t_x", [date(2021, 1, 10), date(2021, 1, 5)]),
        ],
        ids=["left_extra_named_like_right_time", "right_extra_named_like_left_time"],
    )
    def test_date_join_suffixes_colliding_non_time_column_like_timestamps(
        self, side: str, extra: str, suffixed: str, expected: list[date]
    ) -> None:
        """A non-time column named like the other side's time column is suffixed, dates land in the suffixed column."""

        def build(as_timestamps: bool) -> Any:
            left = pd.DataFrame({"k": [1, 1], "t": [date(2021, 1, 10), date(2021, 1, 5)], "lv": [1, 2]})
            right = pd.DataFrame({"k": [1, 1], "rt": [date(2021, 1, 4), date(2021, 1, 9)], "rv": [10, 20]})
            (left if side == "left" else right)[extra] = [100, 200]
            if as_timestamps:
                left["t"], right["rt"] = pd.to_datetime(left["t"]), pd.to_datetime(right["rt"])
            cfg = AsOfJoinConfig(left_time_column="t", right_time_column="rt", direction="backward")
            return PandasMergeEngine().merge(
                left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
            )

        result, reference = build(False), build(True)

        assert list(result.columns) == list(reference.columns)
        by_lv = result.sort_values("lv")
        assert by_lv[suffixed].tolist() == expected
        assert by_lv[suffixed].dtype == object

    @pytest.mark.parametrize(
        ("left_time", "tolerance", "left_col", "right_col", "extra_right", "direction"),
        [
            ("int", 1.5, "lt", "rt", None, "backward"),
            ("arrow_date", None, "lt", "rt", None, "backward"),
            ("object_date", None, "lt", "rt", None, "backward"),
            ("int", None, "t", "t", None, "backward"),
            ("int", None, "lt", "rt", "lt", "backward"),
            ("int", None, "lt", "rt", None, "nearest"),
        ],
        ids=["int_number_tolerance", "arrow_date", "object_date", "same_name", "suffix_collision", "nearest"],
    )
    def test_zero_row_object_right_keeps_left_rows(
        self,
        left_time: str,
        tolerance: Any,
        left_col: str,
        right_col: str,
        extra_right: str | None,
        direction: Literal["backward", "forward", "nearest"],
    ) -> None:
        """A zero-row object right time column joins: left rows are kept with null right values, dates keep dtype."""
        left = pd.DataFrame({"k": [1, 1], left_col: [10, 20], "lv": [1, 2]})
        if left_time != "int":
            left[left_col] = pd.Series([date(2021, 1, 1), date(2021, 1, 2)])
        if left_time == "arrow_date":
            left[left_col] = left[left_col].astype(pd.ArrowDtype(pa.date32()))
        right = pd.DataFrame(
            {
                "k": pd.Series([], dtype="int64"),
                right_col: pd.Series([], dtype=object),
                "rv": pd.Series([], dtype="int64"),
            }
        )
        if extra_right:
            right[extra_right] = pd.Series([], dtype="int64")
        cfg = AsOfJoinConfig(
            left_time_column=left_col, right_time_column=right_col, tolerance=tolerance, direction=direction
        )

        result = PandasMergeEngine().merge(
            left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        )

        assert sorted(result["lv"].tolist()) == [1, 2]
        assert result["rv"].isna().all()
        if left_time != "int" and right_col != left_col:
            assert result[right_col].dtype == left[left_col].dtype

    def test_zero_row_object_left_gives_no_rows(self) -> None:
        """A zero-row object left time column against a populated right side yields zero rows."""
        left = pd.DataFrame(
            {"k": pd.Series([], dtype="int64"), "lt": pd.Series([], dtype=object), "lv": pd.Series([], dtype="int64")}
        )
        right = pd.DataFrame({"k": [1], "rt": [5], "rv": [7]})
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=1.5)

        result = PandasMergeEngine().merge(
            left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        )

        assert len(result) == 0

    @pytest.mark.parametrize(
        ("left_names", "right_names", "str_columns", "int_columns"),
        [
            (("k", "lv"), ("k", "rv"), ["k"], ["lv", "rv"]),
            (("k", "rk"), ("rk", "k"), ["k_x", "rk_y"], ["rk_x", "k_y"]),
        ],
        ids=["same_key_name", "crossed_key_names"],
    )
    def test_two_empty_sides_with_untyped_time_keep_the_by_key_dtypes(
        self,
        left_names: tuple[str, str],
        right_names: tuple[str, str],
        str_columns: list[str],
        int_columns: list[str],
    ) -> None:
        # Converting an empty Arrow string column gives a str column without chunks.
        keys = pa.table({"k": pa.array([], type=pa.string())}).to_pandas()["k"]

        def build(key: str, value: str) -> Any:
            return pd.DataFrame({key: keys, "t": pd.Series([], dtype=object), value: pd.Series([], dtype="int64")})

        left, right = build(*left_names), build(*right_names)
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")
        link = make_merge_link(JoinType.ASOF, Index((left_names[0],)), Index((right_names[0],)), cfg)

        result = PandasMergeEngine().merge(left, right, link)

        assert len(result) == 0
        assert sorted(result.columns) == sorted([*str_columns, *int_columns, "t"])
        assert [result[c].dtype for c in str_columns] == [keys.dtype] * len(str_columns)
        assert [result[c].dtype for c in int_columns] == ["int64"] * len(int_columns)
        assert result["t"].dtype == object

    @pytest.mark.parametrize(
        ("left_names", "right_names", "time_pair", "by", "time_outputs"),
        [
            (("k", "lt", "lv"), ("k", "rt", "rv"), ("lt", "rt"), "k", ["lt", "rt"]),
            (("k", "lt", "rt"), ("k", "rt", "lt"), ("lt", "rt"), "k", ["lt_x", "rt_y"]),
            (("t", "lv"), ("t", "rv"), ("t", "t"), "t", ["t"]),
        ],
        ids=["different_time_names", "suffixed_time_names", "time_is_by_key"],
    )
    def test_two_empty_dict_sides_give_object_time_columns(
        self,
        left_names: tuple[str, ...],
        right_names: tuple[str, ...],
        time_pair: tuple[str, str],
        by: str,
        time_outputs: list[str],
    ) -> None:
        framework = PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        left = framework.transform({name: [] for name in left_names}, [])
        right = framework.transform({name: [] for name in right_names}, [])
        cfg = AsOfJoinConfig(left_time_column=time_pair[0], right_time_column=time_pair[1])

        result = PandasMergeEngine().merge(left, right, make_merge_link(JoinType.ASOF, Index((by,)), Index((by,)), cfg))

        assert len(result) == 0
        assert {name: result[name].dtype for name in time_outputs} == dict.fromkeys(time_outputs, object)

    @pytest.mark.parametrize(
        ("left_dtypes", "right_dtypes", "time_pair"),
        [
            ({"t": "object", "lv": "object"}, {"t": "float64", "u": "object"}, ("t", "u")),
            ({"t": "float64", "u": "object"}, {"t": "object", "rv": "object"}, ("u", "t")),
        ],
        ids=["left_time_is_by_key", "right_time_is_by_key"],
    )
    def test_two_empty_sides_with_a_shared_by_key_as_one_time_column(
        self, left_dtypes: dict[str, str], right_dtypes: dict[str, str], time_pair: tuple[str, str]
    ) -> None:
        def build(dtypes: dict[str, str]) -> Any:
            return pd.DataFrame({name: pd.Series([], dtype=dtype) for name, dtype in dtypes.items()})

        cfg = AsOfJoinConfig(left_time_column=time_pair[0], right_time_column=time_pair[1])
        link = make_merge_link(JoinType.ASOF, Index(("t",)), Index(("t",)), cfg)

        result = PandasMergeEngine().merge(build(left_dtypes), build(right_dtypes), link)

        assert len(result) == 0
        assert sorted(result.columns) == sorted({*left_dtypes, *right_dtypes})
        assert {name: result[name].dtype for name in time_pair} == dict.fromkeys(time_pair, object)

    @pytest.mark.parametrize(
        ("left_by", "right_by", "key"),
        [(("t",), ("t",), "t"), (("k", "k"), ("a", "b"), "k")],
        ids=["time_is_by_key", "repeated_left_by_key"],
    )
    def test_two_empty_sides_keep_an_int_by_key_dtype(
        self, left_by: tuple[str, ...], right_by: tuple[str, ...], key: str
    ) -> None:
        def build(by: tuple[str, ...], value: str) -> Any:
            return pd.DataFrame({column: pd.Series([], dtype="int64") for column in (*by, "t", value)})

        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")
        link = make_merge_link(JoinType.ASOF, Index(left_by), Index(right_by), cfg)

        result = PandasMergeEngine().merge(build(left_by, "lv"), build(right_by, "rv"), link)

        assert len(result) == 0
        assert result[key].dtype == "int64"

    @pytest.mark.parametrize("empty_side", ["left", "right"])
    @pytest.mark.parametrize("keys", [[1, 2], ["a", "b"]], ids=["int_key", "str_key"])
    @pytest.mark.parametrize(
        "times",
        [
            [10, 20, 5],
            [datetime(2021, 1, 10), datetime(2021, 1, 20), datetime(2021, 1, 5)],
            [date(2021, 1, 10), date(2021, 1, 20), date(2021, 1, 5)],
        ],
        ids=["int_time", "datetime_time", "date_time"],
    )
    def test_native_empty_dict_side_joins(self, times: list[Any], keys: list[Any], empty_side: str) -> None:
        """A side transformed from a dict of empty lists joins an int, datetime or date time column."""
        framework = PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        value = "rv" if empty_side == "right" else "lv"
        empty = framework.transform({"k": [], "t": [], value: []}, [])
        if empty_side == "right":
            left = framework.transform({"k": keys, "t": times[:2], "lv": [1, 2]}, [])
            right = empty
        else:
            left = empty
            right = framework.transform({"k": keys[:1], "t": times[2:], "rv": [7]}, [])
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")

        result = PandasMergeEngine().merge(
            left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        )

        assert sorted(result.columns) == ["k", "lv", "rv", "t"]
        if empty_side == "left":
            assert len(result) == 0
            return
        assert result[["k", "t", "lv"]].to_dict("list") == {"k": keys, "t": times[:2], "lv": [1, 2]}
        assert result["rv"].isna().all()

    @pytest.mark.parametrize("time", [datetime(2025, 1, 1), 10, date(2025, 1, 1)], ids=["datetime", "int", "date"])
    def test_joined_empty_dict_sides_join_as_the_right_side(self, time: Any) -> None:
        """The result of two empty sides, as a right side, keeps the left row with null right values."""
        framework = PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")
        link = make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        empty = PandasMergeEngine().merge(
            framework.transform({"k": [], "t": [], "lv": []}, []),
            framework.transform({"k": [], "t": [], "rv": []}, []),
            link,
        )
        left = framework.transform({"k": [1], "t": [time], "x": [1]}, [])

        result = PandasMergeEngine().merge(left, empty, link)

        assert result[["k", "t", "x"]].to_dict("list") == {"k": [1], "t": [time], "x": [1]}
        assert result[["lv", "rv"]].isna().all().all()

    def test_all_null_object_time_column_with_rows_raises(self) -> None:
        """An all-null object time column with rows still raises, naming the column."""
        left = pd.DataFrame({"k": [1], "lt": pd.Series([None], dtype=object), "lv": [1]})
        right = pd.DataFrame({"k": [1], "rt": [5], "rv": [7]})
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")

        with pytest.raises(TimeValueError, match="'lt'"):
            PandasMergeEngine().merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    def test_object_column_of_another_kind_is_refused_naming_the_column(self) -> None:
        """An object column that is not dates (here aware datetimes) is refused; date columns join."""
        aware = pd.Series([datetime(2025, 6, 1, tzinfo=UTC)], dtype=object)
        left = pd.DataFrame({"k": [1], "t": aware, "lv": [1]})
        right = pd.DataFrame({"k": [1], "t": aware, "rv": [7]})

        engine = PandasMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")
        with pytest.raises(TimeValueError, match=r"'t'.*object column"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    def test_boolean_time_column_raises_value_error(self) -> None:
        """A boolean time column is not orderable for an as-of join. pandas would otherwise pass
        it via is_numeric_dtype; the guard must reject it consistently with the other engines and
        raise a clear ValueError naming the column."""
        left = pd.DataFrame({"k": [1], "t": [True], "lv": [1]})
        right = pd.DataFrame({"k": [1], "t": [False], "rv": [7]})

        engine = PandasMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")
        with pytest.raises(ValueError, match=r"'t'.*(datetime|numeric)"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    def test_config_and_factories_accept_timedelta_tolerance(self) -> None:
        """AsOfJoinConfig, Link.asof and Link.asof_on accept a timedelta tolerance and carry it
        through unchanged (type-widening characterization)."""
        td = timedelta(seconds=5)

        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", tolerance=td)
        assert cfg.tolerance == td

        link = Link.asof(
            JoinSpec(_TimedeltaAsofFG, "k"),
            JoinSpec(_TimedeltaAsofFG, "k"),
            left_time_column="t",
            right_time_column="t",
            tolerance=td,
        )
        assert link.asof_config is not None
        assert link.asof_config.tolerance == td

        link_on = Link.asof_on(
            _TimedeltaAsofFG,
            _TimedeltaAsofFG,
            left_time_column="t",
            right_time_column="t",
            tolerance=td,
        )
        assert link_on.asof_config is not None
        assert link_on.asof_config.tolerance == td

    def test_asof_tz_aware_left_naive_right_raises(self) -> None:
        """Cross-side timezone guard: joining a tz-AWARE left time column against a tz-NAIVE right
        time column must raise a clear ValueError mentioning timezone, BEFORE pandas' merge_asof
        surfaces its low-level 'incompatible merge keys' dtype error.
        """
        left = pd.DataFrame(
            {
                "k": [1, 1],
                "t": [
                    pd.Timestamp("2021-01-01 00:00:10", tz="UTC"),
                    pd.Timestamp("2021-01-01 00:00:20", tz="UTC"),
                ],
                "lv": [1, 2],
            }
        )
        right = pd.DataFrame({"k": [1], "t": [pd.Timestamp("2021-01-01 00:00:08")], "rv": [7.0]})

        engine = PandasMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        with pytest.raises(ValueError, match=r"(?i)time[ -]?zone"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
