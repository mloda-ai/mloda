"""Which makers and which inputs decide the label, the filter rule and the lineage of a column.

Plan steps are sorted by class name, so the class prefixes A and Z decide which maker comes first.
"""

import json
import re
from itertools import permutations
from pathlib import Path
from typing import Any, ClassVar

import pytest

from mloda.interfaces.service.catalog import Catalog
from mloda.interfaces.service.config import Settings, SourceConfig
from mloda.interfaces.service.errors import is_error
from mloda.interfaces.service.planner import Planner
from mloda.interfaces.service.runner import Runner
from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import Domain, Feature, FeatureName, JoinSpec, Link, Options, PlanStep, PluginCollector
from mloda_plugins.feature_group.experimental.data_quality.missing_value.base import MissingValueFeatureGroup
from mloda_plugins.feature_group.input_data.file_formats.csv_fg import CsvFG
from tests.helpers.plugin_stubs import StubFeatureGroup

DEFAULT = "default_domain"
SCORE = "mcp10_score"
REPORT_A = "mcp10_report_a"
REPORT_B = "mcp10_report_b"
SUMMARY = "mcp10_summary"
RAW_REPORT = "mcp10_raw_report"
CLEAN_VISITS = "mcp10_clean_visits"
PAY_KEY = "mcp10_pay_key"
OWN_PAY = "mcp10_own_pay"
PAY_REPORT = "mcp10_pay_report"
BADGE_REPORT = "mcp10_badge_report"
CSV_REPORT = "mcp10_csv_report"
PARTS = "mcp10_parts"
PUBLIC_PARTS = "mcp10_public_parts"
PART_ZERO = f"{PARTS}~0"
PART_MEAN = f"{PARTS}~mean"
PART_PCA = f"{PART_ZERO}__pca"
READ_ZERO = "mcp10_read_zero"
READ_MEAN = "mcp10_read_mean"
READ_WHOLE = "mcp10_read_whole"
# The undeclared parts a__b and c~d only come back with their base.
RETURNED_PARTS = ("0", "1", "mean", "a__b", "c~d")
VISITS_FILLED = "visits__mean_imputed"
SALARY_FILLED = "salary__mean_imputed"
SALARIES = [90001, 120002, 70003]
HR_CSV = "visits,clicks,salary,badge\n1,10,90001,7\n2,20,120002,8\n3,30,70003,9\n"
RAW_SCORE_CSV = f"{SCORE},salary,visits\n120002,90001,1\n"
# Whole words only, so the random audit id of a run never matches.
SALARY_VALUE = re.compile(rf"\b({'|'.join(map(str, SALARIES))})\b")
CLASSIFICATION = {"visits": "public", "clicks": "public", "salary": "personal", "mcp10_team": "public"}
DEFAULT_INTERNAL = {"default_classification": "internal"}
BADGE_INTERNAL = {"classification": {**CLASSIFICATION, "badge": "internal"}}
Makers = tuple[type[FeatureGroup], ...]


class _CopyMcp10(StubFeatureGroup):
    """Makes its one matched name as a copy of the last of READS, given as (name, domain) pairs."""

    READS: ClassVar[tuple[tuple[str, str], ...]] = ()

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name, domain=domain) for name, domain in self.READS}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        (made,) = cls.MATCHED_NAMES
        return {**data, made: list(data[cls.READS[-1][0]])}


class AVisitScoreMcp10(_CopyMcp10):
    """Public maker for report a, sorted before the personal one."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({SCORE}), "a", (("visits", DEFAULT),)


class ZVisitScoreMcp10(_CopyMcp10):
    """Public maker for report a, sorted after the personal one."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({SCORE}), "a", (("visits", DEFAULT),)


class ABadgeScoreMcp10(_CopyMcp10):
    """Badge maker for report a, sorted before the personal one."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({SCORE}), "a", (("badge", DEFAULT),)


class ZBadgeScoreMcp10(_CopyMcp10):
    """Badge maker for report a, sorted after the personal one."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({SCORE}), "a", (("badge", DEFAULT),)


class PayScoreMcp10(_CopyMcp10):
    """Personal maker for report b."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({SCORE}), "b", (("salary", DEFAULT),)


class ClickScoreMcp10(_CopyMcp10):
    """Public maker for report b."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({SCORE}), "b", (("clicks", DEFAULT),)


class BadgePayScoreMcp10(_CopyMcp10):
    """Maker for report b with two inputs."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({SCORE}), "b", (("badge", DEFAULT), ("salary", DEFAULT))


class PayChainMcp10(_CopyMcp10):
    """Makes the score again, for report b, from the score of domain a and salary."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({SCORE}), "b", ((SCORE, "a"), ("salary", DEFAULT))


class ClickChainMcp10(_CopyMcp10):
    """Makes the score again, for report b, from the score of domain a and clicks."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({SCORE}), "b", ((SCORE, "a"), ("clicks", DEFAULT))


class RootScoreMcp10(DataCreatorFeatureGroup):
    """Maker for report b without inputs."""

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("b")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {SCORE}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {SCORE: [4, 5, 6]}


class ReportAMcp10(_CopyMcp10):
    """Reads the score of domain a."""

    MATCHED_NAMES, READS = frozenset({REPORT_A}), ((SCORE, "a"),)


class ReportBMcp10(_CopyMcp10):
    """Reads the score of domain b."""

    MATCHED_NAMES, READS = frozenset({REPORT_B}), ((SCORE, "b"),)


class SummaryMcp10(_CopyMcp10):
    """Reads report b."""

    MATCHED_NAMES, READS = frozenset({SUMMARY}), ((REPORT_B, DEFAULT),)


class RawReportMcp10(_CopyMcp10):
    """Reads the CSV column that has the name of the score."""

    MATCHED_NAMES, READS = frozenset({RAW_REPORT}), ((SCORE, DEFAULT),)


class MixedMcp10(StubFeatureGroup):
    """Makes each name as a copy of the first of its own inputs; a name without inputs it loads itself."""

    INPUTS: ClassVar[dict[str, tuple[str, ...]]] = {
        CLEAN_VISITS: ("visits",),
        "mcp10_badged_visits": ("visits", "badge"),
        PAY_KEY: ("salary",),
        OWN_PAY: (),
    }
    MATCHED_NAMES = frozenset(INPUTS)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name) for name in self.INPUTS[str(feature_name)]} or None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        made = {name: cls.INPUTS[name] for name in cls.MATCHED_NAMES.intersection(features.get_all_names())}
        return {**data, **{name: list(data[reads[0]]) if reads else SALARIES for name, reads in made.items()}}


class TeamMcp10(DataCreatorFeatureGroup):
    """Right side of every join; its key holds all salaries and badges, so each join keeps every row."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"mcp10_team", "mcp10_team_key"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"mcp10_team": [1, 2, 3, 1, 2, 3], "mcp10_team_key": [*SALARIES, 7, 8, 9]}


class JoinedMcp10(StubFeatureGroup):
    """Copies a column of its left side, given as (group, column, key), and joins the team on that key."""

    LEFT: ClassVar[dict[str, tuple[type[FeatureGroup], str, str]]] = {
        PAY_REPORT: (MixedMcp10, CLEAN_VISITS, PAY_KEY),
        BADGE_REPORT: (MixedMcp10, "mcp10_badged_visits", "badge"),
        CSV_REPORT: (CsvFG, "visits", "badge"),
    }
    MATCHED_NAMES = frozenset(LEFT)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        group, column, key = self.LEFT[str(feature_name)]
        link = Link("inner", JoinSpec(group, key), JoinSpec(TeamMcp10, "mcp10_team_key"))
        return {Feature(column, link=link), Feature("mcp10_team")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        (made,) = features.get_all_names()
        return {**data, made: list(data[cls.LEFT[made][1]])}


def _filled(name: str, source: Any) -> dict[str, Any]:
    """Requests ``name`` as a mean imputation of ``source``, a copy when ``source`` has no gaps."""
    return {"name": name, "options": {"imputation_method": "mean", "in_features": source}}


FILLED_Y = _filled("mcp10_y", _filled("mcp10_x", "clicks"))
FILLED_Z = _filled("mcp10_z", _filled("mcp10_x", "salary"))
CLASS_ORDERS = [
    pytest.param((AVisitScoreMcp10, PayScoreMcp10), id="public-first"),
    pytest.param((PayScoreMcp10, ZVisitScoreMcp10), id="personal-first"),
]
REQUESTS = [
    pytest.param([REPORT_B], id="b"),
    pytest.param([REPORT_A, REPORT_B], id="a-b"),
    pytest.param([REPORT_B, REPORT_A], id="b-a"),
]


class PartsMcp10(StubFeatureGroup):
    """Makes output parts of its one name from salary, for domain a."""

    MATCHED_NAMES, DOMAIN_NAME = frozenset({PARTS}), "a"
    OUTPUT_PARTS = ("0", "1", "mean")
    SOURCE: ClassVar[str] = "salary"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(self.SOURCE, domain=DEFAULT)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        (base,) = cls.MATCHED_NAMES
        return {**data, **{f"{base}~{part}": list(data[cls.SOURCE]) for part in RETURNED_PARTS}}


class PublicPartsMcp10(PartsMcp10):
    """Makes output parts of its one name from visits."""

    MATCHED_NAMES, SOURCE = frozenset({PUBLIC_PARTS}), "visits"


class WholePartMcp10(_CopyMcp10):
    """Plans a part name of mcp10_parts as a whole name, from visits, for domain b."""

    MATCHED_NAMES, DOMAIN_NAME, READS = frozenset({PART_ZERO}), "b", (("visits", DEFAULT),)


class JointZeroMcp10(_CopyMcp10):
    """Chains on two inputs, the numeric part of domain a and clicks."""

    MATCHED_NAMES = frozenset({f"{PART_ZERO}&clicks__mcp10_joint"})
    READS = ((PART_ZERO, "a"), ("clicks", DEFAULT))


class ReadZeroMcp10(_CopyMcp10):
    """Reads the numeric part of domain a."""

    MATCHED_NAMES, READS = frozenset({READ_ZERO}), ((PART_ZERO, "a"),)


class ReadMeanMcp10(_CopyMcp10):
    """Reads the named part of domain a."""

    MATCHED_NAMES, READS = frozenset({READ_MEAN}), ((PART_MEAN, "a"),)


class ReadWholeMcp10(_CopyMcp10):
    """Reads the whole name of domain b."""

    MATCHED_NAMES, READS = frozenset({READ_WHOLE}), ((PART_ZERO, "b"),)


READERS = {ReportAMcp10, ReportBMcp10, SummaryMcp10, RawReportMcp10, MixedMcp10, TeamMcp10, JoinedMcp10}
READERS |= {ReadZeroMcp10, ReadMeanMcp10, ReadWholeMcp10}


def _planner(tmp_path: Path, *makers: type[FeatureGroup], csv: str = HR_CSV, **settings: Any) -> Planner:
    """Plans over hr.csv; ``makers`` are the groups that make the score."""
    path = tmp_path / "hr.csv"
    path.write_text(csv)
    values: dict[str, Any] = {
        "mode": "execute",
        "sources": {"hr": SourceConfig(alias="hr", files=(str(path),))},
        "classification": CLASSIFICATION,
        **settings,
    }
    built = Settings(**values)
    collector = PluginCollector.enabled_feature_groups({CsvFG, MissingValueFeatureGroup, *READERS, *makers})
    return Planner(built, Catalog.build(built, collector), plugin_collector=collector)


def _step(made: tuple[str, ...], reads: tuple[str, ...]) -> PlanStep:
    """A compute step in which every name reads all of ``reads``."""
    edges = dict.fromkeys(made, reads)
    return PlanStep("compute", made, None, None, None, None, input_feature_names=reads, input_feature_edges=edges)


def _filter(name: str, **scope: str) -> dict[str, Any]:
    return {"feature": name, "op": "range", "min": 80000, "max": 200000, **scope}


def _explain(planner: Planner, features: list[Any], **request: Any) -> dict[str, Any]:
    result: dict[str, Any] = planner.explain({"features": features, **request})
    assert not is_error(result), result
    return result


def _assert_labels(planner: Planner, labels: dict[str, str], features: list[Any] | None = None, **request: Any) -> None:
    """Explain and the run give every column its label and show the values of exactly the allowed ones."""
    explained = _explain(planner, features or list(labels), **request)
    result = Runner(planner).run(explained["plan_id"])
    assert not is_error(result), result
    columns = [column for table in result["tables"] for column in table["columns"]]
    rows = [row for table in result["tables"] for row in table["preview"]["rows"]]
    shown = [name for name, label in labels.items() if label in planner.settings.preview_allows]
    withheld = [name for name in labels if name not in shown]

    assert {
        "explain": explained["egress"],
        "run": {column["name"]: (column["classification"], column["in_preview"]) for column in columns},
    } == {
        "explain": {
            "preview_columns": shown,
            "withheld": [{"column": name, "reason": f"classification: {labels[name]}"} for name in withheld],
        },
        "run": {name: (label, name in shown) for name, label in labels.items()},
    }
    assert all(rows)
    assert {name for row in rows for name in row} == set(shown)
    if withheld:
        assert not SALARY_VALUE.search(json.dumps(result))


def _assert_filter_refused(planner: Planner, features: list[str], name: str, **scope: str) -> None:
    result = planner.explain({"features": features, "filters": [_filter(name, **scope)]})
    assert is_error(result), f"accepted with egress {result['egress']}"
    assert result["error"]["code"] == "policy_denied"
    assert [(detail["path"], detail["problem"]) for detail in result["error"]["details"]] == [
        ("/filters/0", "filter_on_withheld_column")
    ]


class TestLabel:
    @pytest.mark.parametrize("features", REQUESTS)
    @pytest.mark.parametrize("makers", CLASS_ORDERS)
    def test_a_report_on_the_personal_maker_is_withheld(
        self, tmp_path: Path, makers: Makers, features: list[str]
    ) -> None:
        _assert_labels(_planner(tmp_path, *makers), dict.fromkeys(features, "personal"))

    def test_an_in_place_chain_takes_the_label_of_its_later_maker(self, tmp_path: Path) -> None:
        _assert_labels(_planner(tmp_path, AVisitScoreMcp10, PayChainMcp10), {REPORT_B: "personal"})

    def test_a_reader_of_the_report_is_withheld(self, tmp_path: Path) -> None:
        planner = _planner(tmp_path, AVisitScoreMcp10, PayScoreMcp10)

        _assert_labels(planner, {REPORT_A: "personal", SUMMARY: "personal"})

    @pytest.mark.parametrize(
        ("maker", "report", "settings", "label"),
        [
            pytest.param(PayScoreMcp10, REPORT_B, DEFAULT_INTERNAL, "personal", id="maker-is-stricter"),
            pytest.param(AVisitScoreMcp10, REPORT_A, {}, "unclassified", id="column-is-stricter"),
        ],
    )
    def test_a_csv_column_and_the_other_maker_of_its_name_both_count(
        self, tmp_path: Path, maker: type[FeatureGroup], report: str, settings: dict[str, Any], label: str
    ) -> None:
        planner = _planner(tmp_path, maker, csv=RAW_SCORE_CSV, **settings)

        _assert_labels(planner, {RAW_REPORT: label, report: label})

    @pytest.mark.parametrize("features", [[FILLED_Y, FILLED_Z], [FILLED_Z, FILLED_Y]], ids=["y-z", "z-y"])
    def test_an_inner_name_the_caller_chose_twice_is_withheld(self, tmp_path: Path, features: list[Any]) -> None:
        planner = _planner(tmp_path, allow_options=("imputation_method",))

        _assert_labels(planner, {feature["name"]: "personal" for feature in features}, features)

    @pytest.mark.parametrize("reverse", [False, True], ids=["base-first", "name-first"])
    def test_a_caller_name_that_looks_like_a_chain_on_parts_is_withheld(self, tmp_path: Path, reverse: bool) -> None:
        # The configured feature takes the very name of a part that only comes back with its base.
        name = f"{PARTS}~a__b"
        features: list[Any] = [PARTS, _filled(name, "visits")]
        names = [PARTS, name]
        if reverse:
            features, names = features[::-1], names[::-1]
        planner = _planner(tmp_path, PartsMcp10, allow_options=("imputation_method",), **DEFAULT_INTERNAL)
        explained = _explain(planner, features)
        result = Runner(planner).run(explained["plan_id"])
        assert not is_error(result), result
        columns = [column for table in result["tables"] for column in table["columns"]]

        assert name in [column["name"] for column in columns]
        assert {
            "explain": explained["egress"],
            "run": [(column["name"], column["classification"], column["in_preview"]) for column in columns],
        } == {
            "explain": {
                "preview_columns": [],
                "withheld": [{"column": asked, "reason": "classification: personal"} for asked in names],
            },
            "run": [(column["name"], "personal", False) for column in columns],
        }
        assert not SALARY_VALUE.search(json.dumps(result))

    @pytest.mark.parametrize(("settings", "label"), [({}, "unclassified"), (DEFAULT_INTERNAL, "internal")])
    def test_a_maker_without_inputs_counts_as_unlabelled(
        self, tmp_path: Path, settings: dict[str, Any], label: str
    ) -> None:
        planner = _planner(tmp_path, AVisitScoreMcp10, RootScoreMcp10, **settings)

        _assert_labels(planner, {REPORT_A: label, REPORT_B: label})

    @pytest.mark.parametrize(
        ("allowed", "labels"),
        [
            pytest.param("unclassified", {}, id="badge-unlabelled"),
            pytest.param("team", {"badge": "team"}, id="badge-team"),
        ],
    )
    @pytest.mark.parametrize(
        ("makers", "features"),
        [
            pytest.param((BadgePayScoreMcp10,), [REPORT_B], id="one-maker"),
            pytest.param((ABadgeScoreMcp10, PayScoreMcp10), [REPORT_A, REPORT_B], id="badge-first"),
            pytest.param((PayScoreMcp10, ZBadgeScoreMcp10), [REPORT_A, REPORT_B], id="personal-first"),
        ],
    )
    def test_an_allowed_label_never_hides_a_withheld_one(
        self, tmp_path: Path, makers: Makers, features: list[str], allowed: str, labels: dict[str, str]
    ) -> None:
        allows = ("public", "internal", allowed)
        planner = _planner(tmp_path, *makers, preview_allows=allows, classification={**CLASSIFICATION, **labels})

        _assert_labels(planner, dict.fromkeys(features, "personal"))

    def test_withheld_labels_of_one_rank_give_the_greatest_name(self, tmp_path: Path) -> None:
        # Two makers of the score; every column they read is labelled with its own name.
        reads = [("alpha", "gamma"), ("beta", "zeta", "delta")]
        planner = _planner(tmp_path, classification={name: name for names in reads for name in names})

        assert planner.classifications([SCORE], [_step((SCORE,), names) for names in reads]) == {SCORE: "zeta"}

    def test_a_long_chain_expands_each_name_once(self, tmp_path: Path) -> None:
        # A visited set per path doubles the work at every level: 60 levels would run into the test timeout.
        levels = [*((f"mcp10_x{level}", f"mcp10_y{level}") for level in range(60)), ("salary", "salary")]
        steps = [_step(made, (source,)) for made, sources in zip(levels, levels[1:]) for source in sources]

        assert _planner(tmp_path).classifications(["mcp10_x0"], steps) == {"mcp10_x0": "personal"}

    @pytest.mark.parametrize(
        ("makers", "features"),
        [
            pytest.param((AVisitScoreMcp10, ClickScoreMcp10), [REPORT_A, REPORT_B], id="two-makers"),
            pytest.param((AVisitScoreMcp10, ClickChainMcp10), [REPORT_B], id="in-place-chain"),
        ],
    )
    def test_public_makers_stay_previewed(self, tmp_path: Path, makers: Makers, features: list[str]) -> None:
        _assert_labels(_planner(tmp_path, *makers), dict.fromkeys(features, "public"))

    @pytest.mark.parametrize("label", ["internal", "confidential"])
    def test_an_explicit_label_on_the_shared_name_wins(self, tmp_path: Path, label: str) -> None:
        planner = _planner(tmp_path, AVisitScoreMcp10, PayScoreMcp10, classification={**CLASSIFICATION, SCORE: label})

        _assert_labels(planner, {REPORT_A: label, REPORT_B: label})

    def test_every_part_of_a_personal_base_is_withheld(self, tmp_path: Path) -> None:
        planner = _planner(tmp_path, PartsMcp10, **DEFAULT_INTERNAL)
        explained = _explain(planner, [PARTS])
        result = Runner(planner).run(explained["plan_id"])
        assert not is_error(result), result
        columns = [column for table in result["tables"] for column in table["columns"]]

        assert {
            "explain": explained["egress"],
            "run": {column["name"]: (column["classification"], column["in_preview"]) for column in columns},
        } == {
            "explain": {
                "preview_columns": [],
                "withheld": [{"column": PARTS, "reason": "classification: personal"}],
            },
            "run": {f"{PARTS}~{part}": ("personal", False) for part in RETURNED_PARTS},
        }
        assert [row for table in result["tables"] for row in table["preview"]["rows"]] == []
        assert not SALARY_VALUE.search(json.dumps(result))

    @pytest.mark.parametrize("name", [PART_ZERO, PART_MEAN, READ_ZERO, READ_MEAN])
    def test_a_part_of_a_personal_base_and_its_reader_are_withheld(self, tmp_path: Path, name: str) -> None:
        _assert_labels(_planner(tmp_path, PartsMcp10, **DEFAULT_INTERNAL), {name: "personal"})

    @pytest.mark.parametrize("part", ["0", "mean"])
    def test_a_part_of_a_public_base_is_previewed(self, tmp_path: Path, part: str) -> None:
        _assert_labels(_planner(tmp_path, PublicPartsMcp10), {f"{PUBLIC_PARTS}~{part}": "public"})

    @pytest.mark.parametrize(
        ("labels", "label"),
        [
            pytest.param({PARTS: "confidential"}, "confidential", id="on-the-base"),
            pytest.param({PARTS: "confidential", PART_ZERO: "public"}, "public", id="on-the-part"),
        ],
    )
    def test_the_nearest_explicit_label_applies_to_a_part(
        self, tmp_path: Path, labels: dict[str, str], label: str
    ) -> None:
        classification = {**CLASSIFICATION, **labels}
        planner = _planner(tmp_path, PartsMcp10, classification=classification, **DEFAULT_INTERNAL)

        _assert_labels(planner, {PART_ZERO: label})

    def test_a_part_below_a_labelled_part_does_not_take_the_outer_base(self, tmp_path: Path) -> None:
        planner = _planner(tmp_path, classification={**CLASSIFICATION, PART_ZERO: "public"})
        steps = [_step((PARTS,), ("salary",)), _step((PART_PCA,), (PART_ZERO,))]

        assert planner.classifications([f"{PART_PCA}~0"], steps) == {f"{PART_PCA}~0": "public"}

    def test_an_unplanned_base_with_an_explicit_label_covers_a_whole_name(self, tmp_path: Path) -> None:
        planner = _planner(tmp_path, WholePartMcp10, classification={**CLASSIFICATION, PARTS: "personal"})

        _assert_labels(planner, {PART_ZERO: "personal"})

    def test_a_reader_of_a_part_keeps_the_base_label_next_to_a_whole_name(self, tmp_path: Path) -> None:
        planner = _planner(tmp_path, PartsMcp10, WholePartMcp10, **DEFAULT_INTERNAL)

        _assert_labels(planner, {READ_ZERO: "personal", READ_WHOLE: "personal"})

    @pytest.mark.parametrize(
        ("makers", "name"),
        [
            pytest.param((PartsMcp10,), f"{PART_ZERO}__mean_imputed", id="one-input"),
            pytest.param((PartsMcp10, JointZeroMcp10), f"{PART_ZERO}&clicks__mcp10_joint", id="two-inputs"),
        ],
    )
    def test_a_chain_on_a_labelled_part_does_not_take_the_base_label(
        self, tmp_path: Path, makers: Makers, name: str
    ) -> None:
        classification = {**CLASSIFICATION, PART_ZERO: "internal"}
        planner = _planner(tmp_path, *makers, classification=classification)

        _assert_labels(planner, {name: "internal"})


class TestLabelWithoutRecordedInputs:
    """The plan has no inputs for a name that mloda adds for a filter or a join, or that the group loads itself."""

    @pytest.mark.parametrize("name", [SALARY_FILLED, f"{SALARY_FILLED}__mean_imputed"], ids=["itself", "its-reader"])
    def test_a_name_added_for_a_filter_is_untraced(self, tmp_path: Path, name: str) -> None:
        labels = {VISITS_FILLED: "public", name: "untraced", "salary": "personal"}

        _assert_labels(_planner(tmp_path, trusted_caller=True), labels, filters=[_filter(SALARY_FILLED)])

    @pytest.mark.parametrize("names", permutations([PAY_REPORT, PAY_KEY, "salary"]), ids="-".join)
    def test_a_join_key_made_from_salary_is_withheld_in_every_order(
        self, tmp_path: Path, names: tuple[str, ...]
    ) -> None:
        # The join adds the key before the request resolves it, unless the request names the key first.
        key = "personal" if names.index(PAY_KEY) < names.index(PAY_REPORT) else "untraced"
        labels = {PAY_REPORT: "public", PAY_KEY: key, "salary": "personal"}

        _assert_labels(_planner(tmp_path), {name: labels[name] for name in names})

    @pytest.mark.parametrize(
        ("settings", "label"),
        [
            pytest.param({}, "untraced", id="no-default"),
            pytest.param(DEFAULT_INTERNAL, "untraced", id="default-internal"),
            pytest.param(
                {"preview_allows": ("public", "internal", "unclassified")}, "untraced", id="unclassified-allowed"
            ),
            pytest.param({"classification": {**CLASSIFICATION, OWN_PAY: "internal"}}, "internal", id="labelled"),
        ],
    )
    def test_a_name_loaded_next_to_a_derived_one_is_untraced_unless_labelled(
        self, tmp_path: Path, settings: dict[str, Any], label: str
    ) -> None:
        _assert_labels(_planner(tmp_path, **settings), {CLEAN_VISITS: "public", OWN_PAY: label})

    @pytest.mark.parametrize("settings", [DEFAULT_INTERNAL, BADGE_INTERNAL], ids=["default", "labelled"])
    def test_a_join_key_that_both_sides_load_keeps_its_label(self, tmp_path: Path, settings: dict[str, Any]) -> None:
        _assert_labels(_planner(tmp_path, **settings), {CSV_REPORT: "public", "badge": "internal"})

    @pytest.mark.parametrize("settings", [DEFAULT_INTERNAL, BADGE_INTERNAL], ids=["default", "labelled"])
    def test_a_kept_index_column_keeps_its_label(self, tmp_path: Path, settings: dict[str, Any]) -> None:
        kept = {"name": VISITS_FILLED, "index": ["badge"], "keep_index": True}

        _assert_labels(_planner(tmp_path, **settings), {VISITS_FILLED: "public", "badge": "internal"}, [kept])

    @pytest.mark.parametrize(("settings", "label"), [(DEFAULT_INTERNAL, "untraced"), (BADGE_INTERNAL, "internal")])
    def test_a_join_key_a_group_only_hands_on_is_untraced_until_labelled(
        self, tmp_path: Path, settings: dict[str, Any], label: str
    ) -> None:
        # The group reads the key for its own column too, so the report on that column follows the key.
        _assert_labels(_planner(tmp_path, **settings), {BADGE_REPORT: label, "badge": label})


class TestFilter:
    @pytest.mark.parametrize("features", REQUESTS)
    def test_a_filter_on_a_name_with_a_personal_maker_is_refused(self, tmp_path: Path, features: list[str]) -> None:
        _assert_filter_refused(_planner(tmp_path, AVisitScoreMcp10, PayScoreMcp10), features, SCORE)

    @pytest.mark.parametrize("group", [AVisitScoreMcp10, PayChainMcp10])
    def test_a_filter_on_the_name_of_an_in_place_chain_is_refused(
        self, tmp_path: Path, group: type[FeatureGroup]
    ) -> None:
        planner = _planner(tmp_path, AVisitScoreMcp10, PayChainMcp10)

        _assert_filter_refused(planner, [REPORT_B], SCORE, feature_group=group.__name__)

    def test_an_unscoped_filter_on_an_in_place_chain_is_a_collision(self, tmp_path: Path) -> None:
        planner = _planner(tmp_path, AVisitScoreMcp10, PayChainMcp10)

        result = planner.explain({"features": [REPORT_B], "filters": [_filter(SCORE)]})

        assert is_error(result), f"accepted with egress {result['egress']}"
        assert result["error"]["code"] == "validation_failed"
        (detail,) = result["error"]["details"]
        assert (detail["path"], detail["problem"]) == ("/filters/0/feature", "column_collision")
        assert detail["feature_groups"] == ["AVisitScoreMcp10", "PayChainMcp10"]

    @pytest.mark.parametrize(
        ("features", "name"),
        [
            pytest.param([VISITS_FILLED, SALARY_FILLED, "salary"], SALARY_FILLED, id="visits-first"),
            pytest.param([SALARY_FILLED, VISITS_FILLED, "salary"], SALARY_FILLED, id="salary-first"),
            pytest.param([VISITS_FILLED, "salary"], SALARY_FILLED, id="only-filtered"),
            pytest.param([PAY_REPORT, "salary"], PAY_KEY, id="join-key"),
        ],
    )
    def test_a_filter_on_a_name_made_from_salary_is_refused(
        self, tmp_path: Path, features: list[str], name: str
    ) -> None:
        _assert_filter_refused(_planner(tmp_path), features, name)

    @pytest.mark.parametrize("name", [PART_ZERO, PART_MEAN])
    def test_a_filter_on_a_part_of_a_personal_base_is_refused(self, tmp_path: Path, name: str) -> None:
        _assert_filter_refused(_planner(tmp_path, PartsMcp10, **DEFAULT_INTERNAL), [PARTS], name)

    @pytest.mark.parametrize("part", ["0", "mean"])
    def test_a_filter_on_a_part_of_a_public_base_is_accepted(self, tmp_path: Path, part: str) -> None:
        planner = _planner(tmp_path, PublicPartsMcp10)

        explained = _explain(planner, [PUBLIC_PARTS], filters=[_filter(f"{PUBLIC_PARTS}~{part}")])

        assert explained["egress"]["withheld"] == []

    @pytest.mark.parametrize(
        ("maker", "labels"),
        [
            pytest.param(ClickScoreMcp10, {}, id="public-makers"),
            pytest.param(PayScoreMcp10, {SCORE: "internal"}, id="explicit-label"),
        ],
    )
    def test_a_filter_on_a_previewed_name_is_accepted(
        self, tmp_path: Path, maker: type[FeatureGroup], labels: dict[str, str]
    ) -> None:
        planner = _planner(tmp_path, AVisitScoreMcp10, maker, classification={**CLASSIFICATION, **labels})

        assert _explain(planner, [REPORT_A, REPORT_B], filters=[_filter(SCORE)])["egress"]["withheld"] == []


class TestLineage:
    @pytest.mark.parametrize("features", REQUESTS[1:])
    @pytest.mark.parametrize("makers", CLASS_ORDERS)
    def test_lineage_is_the_union_over_all_makers(self, tmp_path: Path, makers: Makers, features: list[str]) -> None:
        lineage = _explain(_planner(tmp_path, *makers), features)["lineage"]

        assert lineage == dict.fromkeys(features, ["hr.salary", "hr.visits"])

    def test_lineage_leaves_out_makers_the_plan_does_not_use(self, tmp_path: Path) -> None:
        lineage = _explain(_planner(tmp_path, AVisitScoreMcp10, PayScoreMcp10), [REPORT_B])["lineage"]

        assert lineage == {REPORT_B: ["hr.salary"]}

    @pytest.mark.parametrize("name", [PART_ZERO, READ_ZERO])
    def test_lineage_of_a_part_and_its_reader_follows_the_base(self, tmp_path: Path, name: str) -> None:
        lineage = _explain(_planner(tmp_path, PartsMcp10), [name])["lineage"]

        assert lineage == {name: ["hr.salary"]}

    def test_lineage_of_a_part_reader_keeps_the_base_next_to_a_whole_name(self, tmp_path: Path) -> None:
        planner = _planner(tmp_path, PartsMcp10, WholePartMcp10)

        lineage = _explain(planner, [READ_ZERO, READ_WHOLE])["lineage"]

        assert lineage == dict.fromkeys([READ_ZERO, READ_WHOLE], ["hr.salary", "hr.visits"])

    def test_lineage_of_an_in_place_chain_covers_both_makers(self, tmp_path: Path) -> None:
        lineage = _explain(_planner(tmp_path, AVisitScoreMcp10, PayChainMcp10), [REPORT_B])["lineage"]

        assert lineage == {REPORT_B: ["hr.salary", "hr.visits"]}

    def test_lineage_lists_a_raw_column_and_the_other_maker_of_its_name(self, tmp_path: Path) -> None:
        planner = _planner(tmp_path, PayScoreMcp10, csv=RAW_SCORE_CSV)

        lineage = _explain(planner, [RAW_REPORT, REPORT_B])["lineage"]

        assert lineage == dict.fromkeys([RAW_REPORT, REPORT_B], [f"hr.{SCORE}", "hr.salary"])

    @pytest.mark.parametrize(
        ("lineage", "filters"),
        [
            pytest.param(
                {VISITS_FILLED: ["hr.visits"], SALARY_FILLED: [], "salary": ["hr.salary"]},
                [_filter(SALARY_FILLED)],
                id="added-for-a-filter",
            ),
            pytest.param({CLEAN_VISITS: ["hr.visits"], OWN_PAY: []}, [], id="loaded-by-the-group"),
            pytest.param({BADGE_REPORT: ["hr.badge", "hr.visits"], "badge": ["hr.badge"]}, [], id="handed-on-key"),
        ],
    )
    def test_lineage_never_lists_the_inputs_of_a_neighbour(
        self, tmp_path: Path, lineage: dict[str, list[str]], filters: list[Any]
    ) -> None:
        planner = _planner(tmp_path, trusted_caller=True)

        assert _explain(planner, list(lineage), filters=filters)["lineage"] == lineage
