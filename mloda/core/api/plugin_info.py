from dataclasses import dataclass, field
from collections.abc import Mapping
from typing import TYPE_CHECKING

from mloda.core.abstract_plugins.components.divergence import Divergence
from mloda.core.abstract_plugins.components.input_data.claim_route import ClaimRoute

if TYPE_CHECKING:
    from mloda.core.abstract_plugins.feature_group import FeatureGroup
    from mloda.core.prepare.resolution_types import Elimination


@dataclass
class FeatureGroupInfo:
    name: str
    description: str
    version: str
    module: str
    compute_frameworks: list[str]
    supported_feature_names: set[str]
    prefix: str
    # Subtype discriminator option key of the family (SUBTYPES.key), None for shape B and undeclared families.
    subtype_key: str | None = None
    # Sorted subtype universe: declared subtype values plus parametric family names.
    subtypes: list[str] = field(default_factory=list)
    # Sorted parametric subtype family names (e.g. "ntile" covering "ntile_2").
    parametric_subtypes: list[str] = field(default_factory=list)
    # Sorted supported subtypes per framework from compute_framework_definition(); empty for abstract classes.
    subtype_support: dict[str, list[str]] = field(default_factory=dict)
    # Message when the capability declaration is invalid, None for a legitimately empty matrix.
    subtype_error: str | None = None
    # ClaimRoutes of a SourceFeatureGroup; empty for every other group.
    claim_routes: list[ClaimRoute] = field(default_factory=list)
    # Sorted, deduplicated suffixes a file or document group owns by default; empty for every other group.
    suffixes: tuple[str, ...] = ()
    # CONTRACT_VERSION of the group, None when it declares none.
    contract_version: int | None = None
    # Stamped records of the group and of each serving implementation, group first.
    divergences: list[Divergence] = field(default_factory=list)
    # Sorted VARIANTS of the group.
    variants: list[str] = field(default_factory=list)


@dataclass
class ComputeFrameworkInfo:
    name: str
    description: str
    module: str
    is_available: bool
    expected_data_framework: str
    has_merge_engine: bool
    has_filter_engine: bool
    # Stamped records the framework itself declares.
    divergences: list[Divergence] = field(default_factory=list)


@dataclass
class ExtenderInfo:
    name: str
    description: str
    module: str
    wraps: list[str]


@dataclass
class ResolvedFeature:
    feature_name: str
    feature_group: type["FeatureGroup"] | None
    candidates: list[type["FeatureGroup"]]
    error: str | None
    # Frameworks supporting the feature, evaluated under the options passed to resolve_feature (empty by default).
    supported_compute_frameworks: list[str] = field(default_factory=list)
    # Frameworks rejecting the feature, evaluated under the options passed to resolve_feature (empty by default).
    unsupported_compute_frameworks: list[str] = field(default_factory=list)
    # Resolved subtype of the feature under the passed options, None when none resolves.
    subtype: str | None = None
    # Family name only when the subtype is a parametric instance (e.g. "ntile" for "ntile_2"), else None.
    subtype_family: str | None = None
    # Resolution ended on a credential handle refusal; error then holds its text, naming handles and keys only.
    credential_refusal: bool = False
    # Class name of an exception that escaped the evaluation; a contained matcher raise leaves it None.
    raised: str | None = None
    # Why each eliminated candidate lost (reasons credential-scrubbed); empty when matching never ran
    # or an exception other than FeatureResolutionError escaped.
    eliminations: Mapping[type["FeatureGroup"], "Elimination"] = field(default_factory=dict)
