"""Tests for HookContext, the delivery seam handed to Extender implementations.

Pins construction, the ambient current()/activate() scope (including nested
restore), row_count's __len__ gating, and instrument's timing/status bookkeeping.
"""

import contextvars
import copy
import dataclasses
import json
import pickle  # nosec B403
import threading
from collections.abc import Callable
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import pytest

from mloda.core.abstract_plugins.components.credential_access import (
    CredentialReadRefused,
    credentials_scope,
    read_credential,
)
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourceFeatureGroup
from mloda.core.abstract_plugins.function_extender import ExtenderHook
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.hook_context import HookContext, _HookContextTemplates, instrument, template_run_state
from mloda.user import Feature


class _NoLenDouble:
    """Stand-in for a lazy frame (e.g. polars LazyFrame) that deliberately lacks __len__."""


def _make_context(**overrides: Any) -> HookContext:
    required: dict[str, Any] = {
        "hook": ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
        "feature_group_class": "tests.something.FakeFeatureGroup",
        "feature_group_version": "v1",
        "plugin_version": None,
        "feature_names": ("my_feature",),
        "input_features": None,
        "compute_framework_name": "FakeFramework",
    }
    required.update(overrides)
    return HookContext(**required)


class TestHookContextConstruction:
    """HookContext construction and defaults."""

    def test_constructs_with_explicit_fields(self) -> None:
        context = _make_context()

        assert context.hook == ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE
        assert context.feature_group_class == "tests.something.FakeFeatureGroup"
        assert context.feature_group_version == "v1"
        assert context.plugin_version is None
        assert context.feature_names == ("my_feature",)
        assert context.input_features is None
        assert context.compute_framework_name == "FakeFramework"

    def test_defaulted_fields_are_none(self) -> None:
        context = _make_context()

        assert context.rows_in is None
        assert context.rows_out is None
        assert context.duration_seconds is None
        assert context.status is None
        assert context.run_id is None
        assert context.plan_id is None
        assert context.data_access_identity is None
        assert context.tenant_id is None
        assert context.project_id is None
        assert context.principal is None


class TestHookContextDeclaredAttributesAndReaderClassFields:
    """HookContext carries the owner's declared attributes and, for INPUT_DATA_LOAD, the reader class."""

    def test_both_default_to_none(self) -> None:
        context = _make_context()

        assert context.declared_attributes is None
        assert context.reader_class is None

    def test_both_can_be_set_via_constructor(self) -> None:
        context = _make_context(declared_attributes={"unit": "m", "scale": 2}, reader_class=SourceFeatureGroup)

        assert context.declared_attributes == {"unit": "m", "scale": 2}
        assert context.reader_class is SourceFeatureGroup

    def test_declared_attributes_is_copied_and_mutation_does_not_leak_into_original(self) -> None:
        declared = {"unit": "m"}

        context = _make_context(declared_attributes=declared)

        assert context.declared_attributes == declared
        assert context.declared_attributes is not declared
        assert context.declared_attributes is not None
        with pytest.raises(TypeError):
            context.declared_attributes["mutated"] = "yes"
        assert "mutated" not in declared
        assert "mutated" not in context.declared_attributes

    def test_declared_attributes_is_read_only_but_still_a_dict(self) -> None:
        context = _make_context(declared_attributes={"unit": "m"})
        attrs = context.declared_attributes

        assert isinstance(attrs, dict)
        assert attrs is not None
        mutators: dict[str, Any] = {
            "setitem": lambda d: d.__setitem__("x", "y"),
            "update": lambda d: d.update({"x": "y"}),
            "pop": lambda d: d.pop("unit"),
            "clear": lambda d: d.clear(),
        }
        for name, mutate in mutators.items():
            with pytest.raises(TypeError):
                mutate(attrs)
            assert attrs == {"unit": "m"}, name

    def test_declared_attributes_copy_is_taken_at_construction(self) -> None:
        declared = {"unit": "m"}

        context = _make_context(declared_attributes=declared)
        declared["late"] = "yes"

        assert context.declared_attributes == {"unit": "m"}


class TestHookContextCarrierField:
    """HookContext carries an opaque W3C trace-context carrier dict end to end."""

    def test_carrier_defaults_to_none(self) -> None:
        context = _make_context()

        assert context.carrier is None

    def test_carrier_can_be_set_via_constructor(self) -> None:
        carrier = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}

        context = _make_context(carrier=carrier)

        assert context.carrier == carrier

    def test_carrier_is_copied_on_ingest_and_in_place_mutation_raises(self) -> None:
        carrier = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}

        context = _make_context(carrier=carrier)

        assert context.carrier == carrier
        assert context.carrier is not carrier

        carrier["late"] = "yes"
        assert context.carrier is not None
        assert "late" not in context.carrier

        mutators: dict[str, Any] = {
            "setitem": lambda c: c.__setitem__("x", "y"),
            "update": lambda c: c.update({"x": "y"}),
            "pop": lambda c: c.pop("traceparent"),
            "popitem": lambda c: c.popitem(),
            "clear": lambda c: c.clear(),
            "setdefault": lambda c: c.setdefault("x", "y"),
            "delitem": lambda c: c.__delitem__("traceparent"),
            "ior": lambda c: c.__ior__({"x": "y"}),
            "reinit": lambda c: c.__init__({"x": "y"}),
        }
        for name, mutate in mutators.items():
            with pytest.raises(TypeError):
                mutate(context.carrier)
            assert context.carrier == {"traceparent": carrier["traceparent"]}, name

    def test_carrier_is_still_a_dict(self) -> None:
        context = _make_context(carrier={"a": "b"})

        assert isinstance(context.carrier, dict)

    def test_carrier_serializes_and_copies_to_a_plain_equal_dict(self) -> None:
        carrier = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
        context = _make_context(carrier=carrier)
        assert context.carrier is not None

        assert json.loads(json.dumps(context.carrier)) == carrier
        as_dict = dataclasses.asdict(context)["carrier"]
        assert as_dict == carrier
        assert type(as_dict) is dict
        for copied in (
            copy.deepcopy(context.carrier),
            copy.copy(context.carrier),
            pickle.loads(pickle.dumps(context.carrier)),  # nosec B301
        ):
            assert copied == carrier
            assert type(copied) is dict
        assert copy.deepcopy(context).carrier == carrier
        assert pickle.loads(pickle.dumps(context)).carrier == carrier  # nosec B301


class TestHookContextIsFrozenExceptOutcomeFields:
    """After construction every field is read-only except the engine and instrument outcome fields."""

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("run_id", "forged"),
            ("plan_id", "forged"),
            ("structure_hash", "forged"),
            ("content_hash", "forged"),
            ("tenant_id", "forged"),
            ("principal", "forged"),
            ("carrier", {"forged": "yes"}),
            ("result_attributes", {"forged": "yes"}),
            ("data_access_identity", "forged"),
            ("feature_names", ("forged",)),
            ("feature_group_class", "pkg.Forged"),
            ("specialized_from", ("pkg.Forged",)),
            ("failed_rows", ("forged",)),
            ("credentials_read", ("forged",)),
            ("step_uuid", uuid4()),
        ],
    )
    def test_assigning_a_frozen_field_raises(self, field: str, value: Any) -> None:
        context = _make_context(
            run_id="real",
            plan_id="real-plan",
            structure_hash="real-hash",
            tenant_id="t",
            principal="p",
            carrier={"a": "b"},
            result_attributes={"a": "b"},
            step_uuid=uuid4(),
        )
        before = getattr(context, field)

        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(context, field, value)

        assert getattr(context, field) == before

    @pytest.mark.parametrize(
        "field",
        [
            "run_id",
            "plan_id",
            "structure_hash",
            "tenant_id",
            "principal",
            "carrier",
            "result_attributes",
            "data_access_identity",
            "feature_names",
            "feature_group_class",
            "failed_rows",
            "credentials_read",
            "step_uuid",
        ],
    )
    def test_deleting_a_frozen_field_raises_and_keeps_the_value(self, field: str) -> None:
        context = _make_context(
            run_id="real",
            plan_id="real-plan",
            structure_hash="real-hash",
            tenant_id="t",
            principal="p",
            carrier={"a": "b"},
            result_attributes={"a": "b"},
            data_access_identity="d",
            step_uuid=uuid4(),
        )
        before = getattr(context, field)

        with pytest.raises(dataclasses.FrozenInstanceError):
            delattr(context, field)

        assert getattr(context, field) == before

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("rows_out", 7),
            ("output_schema", (("a", "int64"),)),
            ("duration_seconds", 0.5),
            ("status", "success"),
        ],
    )
    def test_writable_allowlist_stays_writable(self, field: str, value: Any) -> None:
        context = _make_context()

        setattr(context, field, value)

        assert getattr(context, field) == value

    def test_replace_still_works_and_the_copy_is_frozen_too(self) -> None:
        context = _make_context(run_id="real")

        copy_ = dataclasses.replace(context, run_id="other")

        assert copy_.run_id == "other"
        assert context.run_id == "real"
        with pytest.raises(dataclasses.FrozenInstanceError):
            copy_.run_id = "forged"
        copy_.status = "success"


class TestHookContextInputFeatureEdgesField:
    """HookContext carries the per-output-feature declared input names, None when unknown."""

    def test_input_feature_edges_defaults_to_none(self) -> None:
        context = _make_context()

        assert context.input_feature_edges is None

    def test_input_feature_edges_can_be_set_via_constructor(self) -> None:
        context = _make_context(input_feature_edges={"a": ("src_a",)})

        assert context.input_feature_edges == {"a": ("src_a",)}

    def test_input_feature_edges_is_copied_not_aliased_and_mutation_does_not_leak_into_original(self) -> None:
        edges = {"a": ("src_a",)}

        context = _make_context(input_feature_edges=edges)

        assert context.input_feature_edges == edges
        assert context.input_feature_edges is not edges

        assert context.input_feature_edges is not None
        with pytest.raises(TypeError):
            context.input_feature_edges["mutated"] = ("yes",)

        assert "mutated" not in edges
        assert "mutated" not in context.input_feature_edges

    def test_input_feature_edges_is_read_only_but_still_a_dict(self) -> None:
        context = _make_context(input_feature_edges={"a": ("src_a",)})
        edges = context.input_feature_edges

        assert isinstance(edges, dict)
        assert edges is not None
        mutators: dict[str, Any] = {
            "setitem": lambda d: d.__setitem__("x", ("y",)),
            "update": lambda d: d.update({"x": ("y",)}),
            "pop": lambda d: d.pop("a"),
            "clear": lambda d: d.clear(),
        }
        for name, mutate in mutators.items():
            with pytest.raises(TypeError):
                mutate(edges)
            assert edges == {"a": ("src_a",)}, name


class TestHookContextStepUuidField:
    """HookContext carries the uuid of the compute step it ran in, None when not in one."""

    def test_step_uuid_can_be_set_via_constructor(self) -> None:
        step_uuid = uuid4()

        context = _make_context(step_uuid=step_uuid)

        assert context.step_uuid is not None
        assert context.step_uuid == step_uuid


class TestHookContextWorkerIndexField:
    """HookContext carries the worker index of the multiprocessing worker it ran in."""

    def test_worker_index_defaults_to_none(self) -> None:
        context = _make_context()

        assert context.worker_index is None

    def test_worker_index_can_be_set_via_constructor(self) -> None:
        context = _make_context(worker_index=3)

        assert context.worker_index == 3


class TestHookContextDataAccessAndJoinAndPlanFields:
    """Optional fields for the FEATURE_GROUP_MATCHED/INPUT_DATA_LOAD/JOIN hooks."""

    def test_new_fields_default_to_none(self) -> None:
        context = _make_context()

        assert context.data_access_format is None
        assert context.data_access_dataset_version is None
        assert context.join_type is None
        assert context.join_keys is None
        assert context.join_left_feature_group is None
        assert context.join_right_feature_group is None
        assert context.plan_feature_count is None
        assert context.plan_node_count is None
        assert context.plan_depth is None
        assert context.structure_hash is None
        assert context.content_hash is None

    def test_new_fields_can_be_set_via_constructor(self) -> None:
        context = _make_context(
            data_access_format="parquet",
            data_access_dataset_version="2024-01-01",
            join_type="inner",
            join_keys=("id", "date"),
            join_left_feature_group="pkg.mod.Left",
            join_right_feature_group="pkg.mod.Right",
            plan_feature_count=5,
            plan_node_count=12,
            plan_depth=3,
            structure_hash="abc",
            content_hash="def",
        )

        assert context.data_access_format == "parquet"
        assert context.data_access_dataset_version == "2024-01-01"
        assert context.join_type == "inner"
        assert context.join_keys == ("id", "date")
        assert context.join_left_feature_group == "pkg.mod.Left"
        assert context.join_right_feature_group == "pkg.mod.Right"
        assert context.plan_feature_count == 5
        assert context.plan_node_count == 12
        assert context.plan_depth == 3
        assert context.structure_hash == "abc"
        assert context.content_hash == "def"


class TestHookContextCurrentScope:
    """HookContext.current() reflects the active activate() scope, with proper nested restore."""

    def test_current_returns_none_when_no_scope_active(self) -> None:
        assert HookContext.current() is None

    def test_current_returns_active_context_inside_activate(self) -> None:
        context = _make_context()

        with context.activate() as ctx:
            assert ctx.result_attributes is None
            assert HookContext.current() is context

        assert ctx.result_attributes is None
        assert ctx is context

    def test_current_returns_none_after_activate_exits(self) -> None:
        context = _make_context()

        with context.activate():
            pass

        assert HookContext.current() is None

    def test_nested_activate_restores_outer_context_not_none(self) -> None:
        outer = _make_context()
        inner = _make_context(feature_names=("inner_feature",))

        with outer.activate():
            assert HookContext.current() is outer
            with inner.activate():
                assert HookContext.current() is inner
            assert HookContext.current() is outer, "Exiting the inner scope must restore the outer context"

        assert HookContext.current() is None


class TestHookContextOutputSchemaField:
    """HookContext carries a best-effort output schema: (column_name, dtype_or_none) pairs."""

    def test_defaults_to_none(self) -> None:
        context = _make_context()

        assert context.output_schema is None

    def test_settable_via_constructor(self) -> None:
        context = _make_context(output_schema=(("a", "int64"), ("b", None)))

        assert context.output_schema == (("a", "int64"), ("b", None))


class TestOutputSchemaPublicExport:
    """OutputSchema is re-exported as a public type alias from mloda.steward and mloda.provider."""

    def test_output_schema_is_the_same_object_as_the_core_alias(self) -> None:
        from mloda.core.abstract_plugins.hook_context import OutputSchema as CoreOutputSchema
        from mloda.steward import OutputSchema

        assert OutputSchema is CoreOutputSchema

    def test_output_schema_listed_in_steward_all(self) -> None:
        import mloda.steward as steward

        assert "OutputSchema" in steward.__all__

    def test_provider_output_schema_is_the_same_object_as_the_core_alias(self) -> None:
        from mloda.core.abstract_plugins.hook_context import OutputSchema as CoreOutputSchema
        from mloda.provider import OutputSchema

        assert OutputSchema is CoreOutputSchema

    def test_output_schema_listed_in_provider_all(self) -> None:
        import mloda.provider as provider

        assert "OutputSchema" in provider.__all__


class TestHookContextProviderExport:
    """HookContext and instrument are re-exported from mloda.provider as the same objects."""

    def test_provider_hook_context_is_the_same_object(self) -> None:
        from mloda.provider import HookContext as ProviderHookContext

        assert ProviderHookContext is HookContext

    def test_hook_context_listed_in_provider_all(self) -> None:
        import mloda.provider as provider

        assert "HookContext" in provider.__all__

    def test_provider_instrument_is_the_same_object_and_listed(self) -> None:
        import mloda.provider as provider
        from mloda.provider import instrument as provider_instrument

        assert provider_instrument is instrument
        assert "instrument" in provider.__all__


class _HugeInt(int):
    def __int__(self) -> int:
        return 2**70


class _NanFloat(float):
    def __float__(self) -> float:
        return float("nan")


class TestHookContextResultAttributes:
    """result_attributes are published during calculate_feature and read after the call."""

    def test_defaults_to_none(self) -> None:
        assert _make_context().result_attributes is None

    def test_publish_sets_and_merges_later_key_wins(self) -> None:
        context = _make_context()

        with context.activate():
            HookContext.publish_result_attributes({"a": 1, "b": "x"})
            HookContext.publish_result_attributes({"b": "y", "c": True})

        assert context.result_attributes == {"a": 1, "b": "y", "c": True}

    def test_result_is_read_only_dict(self) -> None:
        context = _make_context()
        with context.activate():
            HookContext.publish_result_attributes({"a": 1})

        attrs = context.result_attributes
        assert isinstance(attrs, dict)
        with pytest.raises(TypeError):
            attrs["x"] = 1
        assert attrs == {"a": 1}

    def test_publish_without_active_context_is_noop(self) -> None:
        assert HookContext.current() is None

        HookContext.publish_result_attributes({"a": 1})

    def test_non_str_key_raises_type_error_even_without_context(self) -> None:
        with pytest.raises(TypeError, match="result_attributes keys must be str"):
            HookContext.publish_result_attributes({1: "x"})

    def test_non_mapping_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="result_attributes"):
            HookContext.publish_result_attributes([("a", 1)])  # type: ignore[arg-type]

    def test_non_scalar_values_are_dropped(self) -> None:
        context = _make_context()

        with context.activate():
            HookContext.publish_result_attributes(
                {
                    "s": "x",
                    "i": 1,
                    "f": 0.5,
                    "b": False,
                    "l": [1],
                    "d": {"k": 1},
                    "n": None,
                    "by": b"x",
                    "nan": float("nan"),
                    "inf": float("inf"),
                    "ninf": float("-inf"),
                    "big": 2**63,
                    "small": -(2**63) - 1,
                    "max": 2**63 - 1,
                    "min": -(2**63),
                    "huge_int": _HugeInt(1),
                    "nan_float": _NanFloat(1.0),
                }
            )

        assert context.result_attributes == {
            "s": "x",
            "i": 1,
            "f": 0.5,
            "b": False,
            "max": 2**63 - 1,
            "min": -(2**63),
        }

    def test_instrument_resets_result_attributes_per_call(self) -> None:
        context = _make_context()
        seen: list[Any] = []

        def raw() -> str:
            seen.append(context.result_attributes)
            if len(seen) == 1:
                HookContext.publish_result_attributes({"a": 1})
            return "ok"

        wrapped = instrument(context, raw)
        with context.activate():
            wrapped()
            assert context.result_attributes == {"a": 1}
            wrapped()

        assert seen == [None, None]
        assert context.result_attributes is None

    def test_failed_rows_defaults_to_empty_tuple(self) -> None:
        assert _make_context().failed_rows == ()

    def test_instrument_resets_failed_rows_per_call(self) -> None:
        context = _make_context()
        seen: list[Any] = []

        def raw() -> str:
            seen.append(context.failed_rows)
            return "ok"

        wrapped = instrument(context, raw)
        with context.activate():
            wrapped()
            wrapped()

        assert seen == [(), ()]
        assert context.failed_rows == ()

    def test_credentials_read_defaults_to_empty_tuple(self) -> None:
        assert _make_context().credentials_read == ()

    def test_instrument_records_reads_sorted_and_deduplicated(self) -> None:
        context = _make_context()

        def raw() -> str:
            read_credential("b")
            read_credential("a")
            read_credential("b")
            return "ok"

        with credentials_scope({"a": {"k": "SECRET-A"}, "b": {"k": "SECRET-B"}}):
            instrument(context, raw)()

        assert context.credentials_read == ("a", "b")
        assert "SECRET" not in repr(context)

    def test_instrument_refused_read_leaves_empty(self) -> None:
        context = _make_context()

        def raw() -> None:
            with pytest.raises(CredentialReadRefused):
                read_credential("undeclared")

        with credentials_scope({"a": {"k": "v"}}):
            instrument(context, raw)()

        assert context.credentials_read == ()

    def test_instrument_resets_credentials_read_per_call(self) -> None:
        context = _make_context()
        seen: list[tuple[str, ...]] = []

        def raw() -> None:
            seen.append(context.credentials_read)
            if len(seen) == 1:
                read_credential("a")

        wrapped = instrument(context, raw)
        with credentials_scope({"a": {"k": "v"}}):
            wrapped()
            after_first: tuple[str, ...] = context.credentials_read
            wrapped()

        final: tuple[str, ...] = context.credentials_read
        assert after_first == ("a",)
        assert seen == [(), ()]
        assert final == ()

    def test_nested_instrument_sees_only_its_own_reads(self) -> None:
        outer = _make_context()
        inner = _make_context()

        def inner_raw() -> None:
            read_credential("b")

        def outer_raw() -> None:
            read_credential("a")
            instrument(inner, inner_raw)()

        with credentials_scope({"a": {"k": "v"}, "b": {"k": "v"}}):
            instrument(outer, outer_raw)()

        assert inner.credentials_read == ("b",)
        assert outer.credentials_read == ("a", "b")

    def test_concurrent_sibling_calls_in_copied_contexts_keep_their_reads_apart(self) -> None:
        context_a = _make_context()
        context_b = _make_context()
        barrier = threading.Barrier(2, timeout=5)

        def reader(handle: str) -> Callable[[], None]:
            def raw() -> None:
                read_credential(handle)
                barrier.wait()

            return raw

        with credentials_scope({"a": {"k": "v"}, "b": {"k": "v"}}):
            run_a = contextvars.copy_context()
            run_b = contextvars.copy_context()
            thread_a = threading.Thread(target=run_a.run, args=(instrument(context_a, reader("a")),))
            thread_b = threading.Thread(target=run_b.run, args=(instrument(context_b, reader("b")),))
            thread_a.start()
            thread_b.start()
            thread_a.join(timeout=10)
            thread_b.join(timeout=10)

        assert context_a.credentials_read == ("a",)
        assert context_b.credentials_read == ("b",)

    def test_instrument_error_path_publishes_reads_before_raising(self) -> None:
        context = _make_context()

        def raw() -> None:
            read_credential("a")
            raise RuntimeError("boom")

        with credentials_scope({"a": {"k": "v"}}):
            with pytest.raises(RuntimeError):
                instrument(context, raw)()

        assert context.credentials_read == ("a",)

    def test_instrument_outside_any_grant_leaves_empty(self) -> None:
        context = _make_context()

        instrument(context, lambda: "ok")()

        assert context.credentials_read == ()


class TestHookContextRowCount:
    """HookContext.row_count is __len__-gated, never calls len() on unsized objects."""

    def test_returns_length_for_sized_objects(self) -> None:
        assert HookContext.row_count([1, 2, 3]) == 3
        assert HookContext.row_count("abcde") == 5

    def test_returns_none_without_calling_len_on_object_without_len(self) -> None:
        assert HookContext.row_count(object()) is None

        lazy_frame_double = _NoLenDouble()
        assert not hasattr(lazy_frame_double, "__len__")
        assert HookContext.row_count(lazy_frame_double) is None


class TestHookContextRowCountNonColumnarDicts:
    """A dict's first column must be row-shaped (list/tuple-like); scalar, nested-dict, or bytes values return None."""

    def test_scalar_string_first_value_returns_none(self) -> None:
        assert HookContext.row_count({"name": "hello"}) is None

    def test_nested_dict_first_value_returns_none(self) -> None:
        assert HookContext.row_count({"a": {"x": [1, 2, 3]}}) is None

    def test_bytes_first_value_returns_none(self) -> None:
        assert HookContext.row_count({"a": b"bytes"}) is None

    def test_list_first_value_still_counts(self) -> None:
        assert HookContext.row_count({"a": [1, 2, 3]}) == 3

    def test_tuple_first_value_still_counts(self) -> None:
        assert HookContext.row_count({"a": (1, 2)}) == 2

    def test_empty_dict_returns_zero(self) -> None:
        assert HookContext.row_count({}) == 0


class TestInstrument:
    """instrument wraps a callable, updating context.status/duration_seconds/rows_out."""

    def test_wrapper_returns_same_value_as_direct_call(self) -> None:
        context = _make_context()

        def raw(x: int, y: int) -> int:
            return x + y

        wrapped = instrument(context, raw)
        assert wrapped(2, 3) == raw(2, 3) == 5

    def test_sets_status_success_after_successful_call(self) -> None:
        context = _make_context()

        def raw() -> str:
            return "ok"

        wrapped = instrument(context, raw)
        wrapped()

        assert context.status == "success"

    def test_sets_duration_seconds_on_success(self) -> None:
        context = _make_context()

        def raw() -> str:
            return "ok"

        wrapped = instrument(context, raw)
        wrapped()

        assert context.duration_seconds is not None
        assert context.duration_seconds >= 0

    def test_sets_rows_out_for_list_result(self) -> None:
        context = _make_context()

        def raw() -> list[int]:
            return [1, 2, 3, 4]

        wrapped = instrument(context, raw)
        result = wrapped()

        assert context.rows_out == HookContext.row_count(result) == 4

    def test_forwards_args_and_kwargs_unchanged(self) -> None:
        received: dict[str, Any] = {}

        def raw(a: int, b: int, *, c: str) -> str:
            received["args"] = (a, b)
            received["kwargs"] = {"c": c}
            return c

        context = _make_context()
        wrapped = instrument(context, raw)
        result = wrapped(1, 2, c="three")

        assert received["args"] == (1, 2)
        assert received["kwargs"] == {"c": "three"}
        assert result == "three"

    def test_propagates_exception_and_sets_status_error(self) -> None:
        context = _make_context()

        def raw() -> None:
            raise ValueError("boom")

        wrapped = instrument(context, raw)

        with pytest.raises(ValueError, match="boom"):
            wrapped()

        assert context.status == "error"
        assert context.duration_seconds is not None

    def test_calls_wrapped_function_exactly_once_on_success(self) -> None:
        call_count = {"n": 0}
        context = _make_context()

        def raw() -> str:
            call_count["n"] += 1
            return "ok"

        wrapped = instrument(context, raw)
        wrapped()

        assert call_count["n"] == 1

    def test_calls_wrapped_function_exactly_once_on_error(self) -> None:
        call_count = {"n": 0}
        context = _make_context()

        def raw() -> None:
            call_count["n"] += 1
            raise RuntimeError("boom")

        wrapped = instrument(context, raw)

        with pytest.raises(RuntimeError, match="boom"):
            wrapped()

        assert call_count["n"] == 1


class TestInstrumentOutputSchema:
    """instrument's optional output_schema kwarg mirrors rows_out's reset/degrade semantics."""

    def test_default_leaves_output_schema_none_after_success(self) -> None:
        context = _make_context()

        def raw() -> list[int]:
            return [1, 2, 3]

        wrapped = instrument(context, raw)
        wrapped()

        assert context.output_schema is None

    def test_callable_result_sets_output_schema(self) -> None:
        context = _make_context()

        def raw() -> list[int]:
            return [1, 2, 3]

        wrapped = instrument(context, raw, output_schema=lambda result: (("a", "int64"),))
        wrapped()

        assert context.output_schema == (("a", "int64"),)

    def test_callable_receives_wrapped_function_return_value(self) -> None:
        context = _make_context()
        received: dict[str, Any] = {}

        def raw() -> list[int]:
            return [1, 2, 3]

        def capture_schema(result: Any) -> Any:
            received["result"] = result
            return None

        wrapped = instrument(context, raw, output_schema=capture_schema)
        result = wrapped()

        assert received["result"] is result

    def test_raising_output_schema_callable_degrades_to_none_without_propagating(self) -> None:
        context = _make_context()

        def raw() -> list[int]:
            return [1, 2, 3]

        def raising_schema(result: Any) -> Any:
            raise RuntimeError("boom")

        wrapped = instrument(context, raw, output_schema=raising_schema)
        result = wrapped()

        assert result == [1, 2, 3]
        assert context.output_schema is None

    def test_reset_at_call_start_and_stays_none_after_raise(self) -> None:
        context = _make_context(output_schema=(("stale", "int"),))
        recorded: dict[str, Any] = {}

        def raw() -> None:
            recorded["output_schema_during_call"] = context.output_schema
            raise ValueError("boom")

        wrapped = instrument(context, raw, output_schema=lambda result: (("a", "int64"),))

        with pytest.raises(ValueError, match="boom"):
            wrapped()

        assert recorded["output_schema_during_call"] is None
        assert context.output_schema is None


class TestInstrumentStatusStaysNoneUntilCallFinishes:
    """instrument must not pre-set status to 'error'; status stays None while func is running."""

    def test_status_is_none_during_the_call_then_success_after(self) -> None:
        context = _make_context()
        recorded: dict[str, Any] = {}

        def raw() -> list[int]:
            recorded["status_during_call"] = context.status
            return [1]

        wrapped = instrument(context, raw)
        wrapped()

        assert recorded["status_during_call"] is None
        assert context.status == "success"

    def test_status_is_error_after_the_call_raises(self) -> None:
        context = _make_context()

        def raw() -> None:
            raise ValueError("boom")

        wrapped = instrument(context, raw)

        with pytest.raises(ValueError, match="boom"):
            wrapped()

        assert context.status == "error"


class _SelfCarryingFeatureGroup:
    """FeatureGroup-like class exposing calculate_feature as a bound classmethod."""

    @classmethod
    def calculate_feature(cls, data: Any) -> Any:
        return data


class TestInstrumentPreservesSelf:
    """instrument's wrapper must copy __self__ from the wrapped callable when present."""

    def test_wrapper_carries_self_from_bound_classmethod(self) -> None:
        context = _make_context()
        bound = _SelfCarryingFeatureGroup.calculate_feature

        wrapped = instrument(context, bound)

        assert hasattr(wrapped, "__self__")
        assert wrapped.__self__ is bound.__self__  # type: ignore[attr-defined]

    def test_wrapper_has_no_self_for_plain_function_without_one(self) -> None:
        context = _make_context()

        def plain(x: int) -> int:
            return x

        wrapped = instrument(context, plain)

        assert not hasattr(wrapped, "__self__")


_EMPTY_TUPLE_DEFAULTS = {
    "feature_names",
    "specialized_from",
    "failed_rows",
    "credential_handles",
    "credentials_read",
    "divergences",
    "allowed_variants",
}


class TestHookContextKeywordDefaults:
    """Only hook, feature_group_class, feature_group_version, compute_framework_name stay required."""

    def test_short_form_constructs_with_identity_fields_only(self) -> None:
        context = HookContext(
            hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            feature_group_class="tests.something.FakeFeatureGroup",
            feature_group_version="v1",
            compute_framework_name="FakeFramework",
        )

        assert context.plugin_version is None
        assert context.feature_names == ()
        assert context.input_features is None

    @pytest.mark.parametrize(
        "dropped_field",
        ["hook", "feature_group_class", "feature_group_version", "compute_framework_name"],
    )
    def test_identity_field_stays_required(self, dropped_field: str) -> None:
        kwargs: dict[str, Any] = {
            "hook": ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            "feature_group_class": "tests.something.FakeFeatureGroup",
            "feature_group_version": "v1",
            "compute_framework_name": "FakeFramework",
        }
        del kwargs[dropped_field]

        with pytest.raises(TypeError, match=dropped_field):
            HookContext(**kwargs)

    def test_exactly_four_fields_have_no_default(self) -> None:
        required_field_names = {
            field.name
            for field in dataclasses.fields(HookContext)
            if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
        }

        assert required_field_names == {
            "hook",
            "feature_group_class",
            "feature_group_version",
            "compute_framework_name",
        }

    def test_every_other_field_defaults_to_none(self) -> None:
        identity_fields = {"hook", "feature_group_class", "feature_group_version", "compute_framework_name"}

        for field in dataclasses.fields(HookContext):
            if field.name in identity_fields or field.name in _EMPTY_TUPLE_DEFAULTS:
                continue
            assert field.default is None, f"{field.name} should default to None"

        for name in _EMPTY_TUPLE_DEFAULTS:
            tuple_field = next(field for field in dataclasses.fields(HookContext) if field.name == name)
            assert tuple_field.default == (), f"{name} should default to ()"


class TestHookContextSpecializedFromField:
    """HookContext carries the replaced parents' module.qualname, () when nothing was replaced."""

    def test_defaults_to_empty_tuple(self) -> None:
        assert _make_context().specialized_from == ()

    def test_can_be_set_via_constructor(self) -> None:
        context = _make_context(specialized_from=("pkg.mod.Parent",))

        assert context.specialized_from == ("pkg.mod.Parent",)


_TEMPLATE_BASELINE: tuple[Any, ...] = (None, None, None, None)
_TEMPLATE_KEY = (ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, "group", "framework", None)


def _filled_templates() -> Any:
    templates = _HookContextTemplates(_TEMPLATE_BASELINE)
    templates.put(_TEMPLATE_KEY, MappingProxyType({"feature_group_class": "x"}))
    assert templates.get(_TEMPLATE_KEY) is not None
    return templates


def _frozen_feature_set() -> FeatureSet:
    features = FeatureSet([Feature("col")])
    features.freeze()
    return features


def _frozen_templates(features: FeatureSet) -> _HookContextTemplates:
    return _HookContextTemplates(template_run_state(features))


class TestHookContextTemplatesMatchBaseline:
    """matches_baseline holds for a for_run view of the frozen set and fails once one run slot is rebound."""

    _SLOTS = ("run_parameters", "artifact_to_load", "artifact_to_save", "artifact_value")

    def test_a_for_run_view_matches_the_baseline(self) -> None:
        features = _frozen_feature_set()

        assert _frozen_templates(features).matches_baseline(features.for_run(None))

    @pytest.mark.parametrize("slot", _SLOTS)
    def test_rebinding_one_slot_breaks_the_match(self, slot: str) -> None:
        features = _frozen_feature_set()
        view = features.for_run(None)
        setattr(view, slot, object())

        assert not _frozen_templates(features).matches_baseline(view)


class TestHookContextTemplatesCarryNoEntriesAcrossCopies:
    """The template cache container comes back empty from pickle, copy and deepcopy."""

    @pytest.mark.parametrize(
        "clone",
        [
            lambda t: pickle.loads(pickle.dumps(t)),  # nosec B301
            copy.copy,
            copy.deepcopy,
        ],
        ids=["pickle", "copy", "deepcopy"],
    )
    def test_container_with_entries_comes_back_empty(self, clone: Callable[[Any], Any]) -> None:
        cloned = clone(_filled_templates())

        assert type(cloned) is type(_filled_templates())
        assert cloned.get(_TEMPLATE_KEY) is None

    @pytest.mark.parametrize(
        "clone",
        [
            lambda f: pickle.loads(pickle.dumps(f)),  # nosec B301
            copy.deepcopy,
        ],
        ids=["pickle", "deepcopy"],
    )
    def test_frozen_feature_set_container_comes_back_empty(self, clone: Callable[[Any], Any]) -> None:
        container = _frozen_templates(_frozen_feature_set())
        container.put(_TEMPLATE_KEY, MappingProxyType({"feature_group_class": "x"}))

        cloned_container = clone(container)

        assert type(cloned_container) is type(container)
        assert cloned_container is not container
        assert cloned_container.get(_TEMPLATE_KEY) is None
        assert container.get(_TEMPLATE_KEY) is not None
