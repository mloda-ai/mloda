"""Run results that carry the resolved plan of the run that produced them."""

from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import TYPE_CHECKING, Any
from uuid import UUID

from mloda.core.abstract_plugins.components.domain import Domain
from mloda.core.abstract_plugins.components.failed_rows import FailedRows
from mloda.core.abstract_plugins.components.run_outcome import RunOutcome
from mloda.core.abstract_plugins.components.step_duration import StepDuration
from mloda.core.abstract_plugins.components.validators.options_validator import redact_conflict_value
from mloda.core.abstract_plugins.components.handle_option_names import CONNECTION_HANDLE_OPTION
from mloda.core.abstract_plugins.components.hashable_dict import _deep_equal
from mloda.core.abstract_plugins.components.property_spec import PropertySpec
from mloda.core.abstract_plugins.components.utils import safe_field
from mloda.core.abstract_plugins.components.credential_handle import (
    credential_handle_keys,
    handle_option_keys,
)
from mloda.core.api.plan_info import PlanStep, _key_id, match_digests, snapshot_group, split_digest
from mloda.core.prepare.identify_feature_group import matches_feature_group_scope

if TYPE_CHECKING:
    from mloda.core.abstract_plugins.components.feature import Feature


class _RunOutcomeFields:
    """Read-only per-run outcome properties over ``_run_outcome()``."""

    def _run_outcome(self) -> RunOutcome:
        raise NotImplementedError

    @property
    def failed_rows(self) -> tuple[FailedRows, ...]:
        """Rows feature groups reported as valueless in this run; empty when none."""
        return self._run_outcome().failed_rows

    @property
    def step_durations(self) -> tuple[StepDuration, ...]:
        """calculate_feature seconds per completed feature group step, in completion order."""
        return self._run_outcome().step_durations

    @property
    def artifacts(self) -> dict[str, Any]:
        """Artifacts saved by this run; pass them to a later ``run(artifacts=...)``."""
        return self._run_outcome().artifacts


class RunResult(_RunOutcomeFields, list[Any]):
    """The results list of a ``run_all`` or ``run()`` call, plus the resolved plan of the run that produced it.

    Slicing and concatenation return a plain ``list`` without ``plan`` (standard list-subclass behavior).
    The list is in plan order (twins in request order), one element per step that produced requested output;
    ``frames()`` pairs each frame with its ``PlanStep`` by step identity, regardless of order.
    """

    def __init__(
        self,
        results: list[Any],
        plan: list[PlanStep],
        result_items: list[tuple[UUID, Any]] | None = None,
        *,
        run_id: str | None = None,
        plan_id: str | None = None,
        connection_handles: dict[int, str] | None = None,
        failed_rows: tuple[FailedRows, ...] = (),
        artifacts: dict[str, Any] | None = None,
        step_durations: tuple[StepDuration, ...] = (),
        outcome: RunOutcome | None = None,
    ) -> None:
        super().__init__(results)
        if outcome is not None and (failed_rows or artifacts is not None or step_durations):
            raise TypeError("Pass either outcome or failed_rows, artifacts and step_durations, not both.")
        self._outcome = (
            outcome
            if outcome is not None
            else RunOutcome({} if artifacts is None else artifacts, failed_rows, step_durations)
        )
        self._connection_handles = connection_handles or {}
        self._plan = plan
        self._result_items = tuple(result_items or ())
        self._run_id = run_id
        self._plan_id = plan_id

    def _run_outcome(self) -> RunOutcome:
        return self._outcome

    @property
    def run_id(self) -> str | None:
        """Id of the run that produced these results, the run's ``HookContext.run_id``."""
        return self._run_id

    @property
    def plan_id(self) -> str | None:
        """Id of the prepared session, ``HookContext.plan_id``."""
        return self._plan_id

    @property
    def plan(self) -> list[PlanStep]:
        """Resolved execution plan of the run that produced these results."""
        return self._plan

    def frames(self) -> list[tuple[PlanStep, Any]]:
        """Pair each frame with the compute PlanStep that produced it, by ``step_uuid``, regardless of order."""
        steps = {step.step_uuid: step for step in self._plan}
        return [(steps[step_uuid], frame) for step_uuid, frame in self._result_items]

    def frame_for(self, feature: "Feature | str") -> Any:
        """Return the frame whose step requested ``feature`` (a Feature also matches options and pins); else ValueError."""
        name = feature if isinstance(feature, str) else str(feature.name)
        group: dict[Any, Any] | None = None
        if not isinstance(feature, str):
            group = snapshot_group(feature.options.group, handle_option_keys())
            if feature.connection is not None:
                group[CONNECTION_HANDLE_OPTION] = self._connection_handles.get(id(feature.connection))
        frames = self.frames()
        pairs = [(step, frame) for step, frame in frames if name in step.requested_feature_names]
        if not isinstance(feature, str):
            kept = {
                id(step) for step in steps_for_feature(feature, [step for step, _ in pairs], self._connection_handles)
            }
            pairs = [(step, frame) for step, frame in pairs if id(step) in kept]
        if len(pairs) == 1:
            return pairs[0][1]
        if not pairs:
            available = sorted({n for step, _ in frames for n in step.requested_feature_names})
            validated: frozenset[tuple[str, str]] = frozenset().union(*map(_validated, self._plan))
            detail = f" with group options {_redacted(group, validated)}" if group is not None else ""
            if not isinstance(feature, str):
                if feature.domain is not None:
                    detail += f" in domain '{feature.domain.name}'"
                scope = feature.feature_group_scope
                if scope is not None:
                    detail += f" of feature group {scope if isinstance(scope, str) else scope.get_class_name()}"
            hint = ""
            if name not in available:
                computed = sorted({str(step.feature_group_name) for step in self._plan if name in step.feature_names})
                if computed:
                    hint = f"; '{name}' was computed by {', '.join(computed)} but not requested; request it to get its frame"
            raise ValueError(f"No frame requested feature '{name}'{detail}. Requested features: {available}{hint}")
        domains = [_domain_of(step) for step, _ in pairs]
        matches = [
            f"(group options {_redacted(_group_of(step), _validated(step))}, "
            f"domain {None if domain is None else domain.name}, "
            f"feature group {step.feature_group_name}, "
            f"compute framework {step.compute_framework_name})"
            for (step, _), domain in zip(pairs, domains)
        ]
        keys = {k for step, _ in pairs for k in step._split_context}
        differing = sorted(k for k in keys if len({step._split_context.get(k) for step, _ in pairs}) > 1)
        split = f"They differ in split context key(s) {differing}. " if differing else ""
        raise ValueError(
            f"Feature name '{name}' is ambiguous, {len(pairs)} frames match: {'; '.join(matches)}. "
            f"{split}Pass a Feature with the domain, feature_group, compute_framework or options of the one you want."
        )


def _domain_of(step: PlanStep) -> Domain | None:
    """The domain of the step's feature group, None when it has no readable one."""
    group = step.feature_group
    if group is None:
        return None
    domain = safe_field(lambda: group.get_domain(), None)
    return domain if isinstance(domain, Domain) else None


def _is_exactly(group: type | None, scope: str | type) -> bool:
    """Whether the group is the scope itself, not a subclass of it."""
    return group is not None and (group.__name__ == scope if isinstance(scope, str) else group is scope)


def _asked_context(feature: "Feature", step: PlanStep) -> Mapping[str, Any]:
    """The request's context as engine intake fills it for the step's group (declared defaults, name-bound values)."""
    group = step.feature_group
    if group is None:
        return feature.options.context
    return group.options_with_defaults(feature.options, group.name_bindings(feature.name)).context


def _none_alike(step: PlanStep, key: str) -> bool:
    """Whether the step's group reads an explicit None of key as no value (a PropertySpec not allowing None)."""
    spec = (getattr(step.feature_group, "PROPERTY_MAPPING", None) or {}).get(key)
    return isinstance(spec, PropertySpec) and not spec.allow_explicit_none


def _agrees(step: PlanStep, key: str, asked: Mapping[str, Any], raw: Mapping[str, Any], alike: bool = False) -> bool:
    """Whether the ask agrees with the step's split value for key; a filled-in value never binds a no-value step."""
    held = step._split_context[key]
    alike = alike and _none_alike(step, key)
    if alike and held == split_digest(None):
        held = None
    if held is None:
        return key not in asked or key not in raw or (alike and asked[key] is None)
    return key in asked and held == split_digest(asked[key])


def steps_for_feature(feature: "Feature", steps: list[PlanStep], connection_handles: dict[int, str]) -> list[PlanStep]:
    """The steps among ``steps`` (named by the feature) that match what the feature asks for."""

    def wanted(step: PlanStep) -> dict[Any, Any]:
        keys = frozenset() if step.feature_group is None else frozenset(credential_handle_keys(step.feature_group))
        snapshot = snapshot_group(feature.options.group, keys)
        if feature.connection is not None:
            snapshot = {**snapshot, CONNECTION_HANDLE_OPTION: connection_handles.get(id(feature.connection))}
        return snapshot

    digests = match_digests(feature.options.group)
    pinned = feature.compute_frameworks
    scope = feature.feature_group_scope
    matched = [
        step
        for step in steps
        if all(k in _group_of(step) and _deep_equal(_group_of(step)[k], v) for k, v in wanted(step).items())
        and (not pinned or step.compute_framework in pinned)
        and (feature.domain is None or _domain_of(step) == feature.domain)
        and (
            scope is None or (step.feature_group is not None and matches_feature_group_scope(step.feature_group, scope))
        )
    ]
    if len(matched) > 1:
        narrowed = [step for step in matched if all(step._match_digests.get(k) == d for k, d in digests.items())]
        if narrowed:
            matched = narrowed
        elif all(step._match_key_id == _key_id() for step in matched):
            matched = []
    if len(matched) > 1:
        asked = {id(step): _asked_context(feature, step) for step in matched}

        def agreeing(alike: bool) -> list[PlanStep]:
            return [
                step
                for step in matched
                if all(_agrees(step, k, asked[id(step)], feature.options.context, alike) for k in step._split_context)
            ]

        matched = agreeing(False) or agreeing(True) or matched
    if scope is not None and len(matched) > 1:
        exact = [step for step in matched if _is_exactly(step.feature_group, scope)]
        # A subclass that replaced the scope may have answered the request for it, so that stays ambiguous.
        replaced = any(_is_exactly(parent, scope) for step in matched for parent in step.specialized_from)
        if exact and not replaced and len({_domain_of(step) for step in matched}) == 1:
            matched = exact
    fewest = min((len(_group_of(step)) for step in matched), default=0)
    return [step for step in matched if len(_group_of(step)) == fewest]


def request_indices(
    features: Sequence["Feature"],
    steps: Sequence[PlanStep],
    connection_handles: dict[int, str],
    *,
    strict: bool = False,
) -> dict[UUID, tuple[int, ...]]:
    """Per compute step uuid, the sorted indices of the requested features it answers; strict never falls back to names."""
    compute = [step for step in steps if step.step_kind == "compute"]
    found: dict[UUID, set[int]] = {}
    for index, feature in enumerate(features):
        asked = (
            {f"{feature.name}~{part}" for part in feature.requested_parts}
            if feature.parts_only
            else {str(feature.name)}
        )
        named = [step for step in compute if asked & set(step.requested_feature_names)]
        matched = steps_for_feature(feature, named, connection_handles) if strict or len(named) > 1 else named
        for step in matched if strict else matched or named:
            if step.step_uuid is None:
                continue
            found.setdefault(step.step_uuid, set()).add(index)
    return {uuid: tuple(sorted(indices)) for uuid, indices in found.items()}


def _group_of(step: PlanStep) -> Any:
    return {} if step.feature_set_options is None else step.feature_set_options.group


def _validated(step: PlanStep) -> frozenset[tuple[str, str]]:
    return frozenset() if step.feature_set_options is None else step.feature_set_options.registered_handle_options


def _redacted(group: Any, validated: frozenset[tuple[str, str]]) -> dict[Any, Any]:
    return {
        k: v if isinstance(v, str) and (k, v) in validated else redact_conflict_value(k, v) for k, v in group.items()
    }


@dataclass
class _StreamOutcome:
    """Mutable cell holding the run outcome, filled when the stream's runner context exits."""

    value: RunOutcome = field(default_factory=RunOutcome)


class ResultStream(_RunOutcomeFields, Generator[Any, None, None]):
    """A ``stream_all`` or ``stream_run()`` stream exposing the resolved plan; outcome fields stay empty until it ends."""

    def __init__(
        self,
        stream: Generator[tuple[UUID, Any], None, None],
        plan: list[PlanStep],
        *,
        run_id: str | None = None,
        plan_id: str | None = None,
        outcome: _StreamOutcome | None = None,
    ) -> None:
        self._stream = stream
        self._plan = plan
        self._run_id = run_id
        self._plan_id = plan_id
        self._outcome_cell = _StreamOutcome() if outcome is None else outcome

    def _run_outcome(self) -> RunOutcome:
        return self._outcome_cell.value

    @property
    def run_id(self) -> str | None:
        """Id of the run, the run's ``HookContext.run_id``, available before any element is consumed."""
        return self._run_id

    @property
    def plan_id(self) -> str | None:
        """Id of the prepared session, ``HookContext.plan_id``, available before any element is consumed."""
        return self._plan_id

    @property
    def plan(self) -> list[PlanStep]:
        """Resolved execution plan, available before any element is consumed."""
        return self._plan

    def frames(self) -> Generator[tuple[PlanStep, Any], None, None]:
        """Yield frames paired with the compute PlanStep that produced each, by ``step_uuid``; consumes this stream."""
        steps = {step.step_uuid: step for step in self._plan}
        for step_uuid, frame in self._stream:
            yield steps[step_uuid], frame

    def send(self, value: None, /) -> Any:
        return self._stream.send(value)[1]

    def throw(
        self,
        typ: type[BaseException] | BaseException,
        val: BaseException | object = None,
        tb: TracebackType | None = None,
        /,
    ) -> Any:
        if isinstance(typ, BaseException):
            return self._stream.throw(typ)[1]
        if val is None and tb is None:
            return self._stream.throw(typ)[1]
        return self._stream.throw(typ, val, tb)[1]
