import sqlite3
from typing import Any
from unittest.mock import patch, Mock
import pytest

from mloda.provider import ComputeFramework, FeatureGroup, FeatureSet, DataCreatorFeatureGroup, property_spec
from mloda.user import Features
from mloda.user import DataAccessCollection, Feature, FeatureName, Options, ParallelizationMode, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_framework import SqliteFramework
from mloda.user import mlodaAPI
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from mloda.core.api.request import SetupConfigurationError
from mloda.core.core.engine import Engine
from mloda.core.runtime.run import ExecutionOrchestrator
from mloda.user import Index
from mloda.user import Link, JoinSpec
from tests.test_core.test_setup.test_graph_builder import BaseTestGraphFeatureGroup3
from tests.test_core.test_setup.test_link_resolver import BaseLinkTestFeatureGroup1
from mloda.core.abstract_plugins.components.utils import get_all_subclasses


def _same_pairs(actual: Any, expected: list[tuple[Any, Any]]) -> bool:
    return len(actual) == len(expected) and all(a is x and b is y for (a, b), (x, y) in zip(actual, expected))


class TestmlodaAPI:
    @pytest.fixture
    def features(self) -> list[str]:
        return ["some_feature"]

    def init_with_no_params(self, features: list[str | Feature]) -> mlodaAPI:
        api_request = mlodaAPI(features)

        assert isinstance(api_request.features, Features)
        assert isinstance(api_request.compute_framework, set)
        assert api_request.links is None
        return api_request

    def test_init_with_all_params(self) -> None:
        features = [Feature("BaseTestGraphFeatureGroup3")]

        compute_fws = sorted(fw.get_class_name() for fw in get_all_subclasses(ComputeFramework))
        links = {
            Link.inner(
                JoinSpec(BaseLinkTestFeatureGroup1, Index(tuple(["Index1"]))),
                JoinSpec(BaseTestGraphFeatureGroup3, Index(tuple(["Index1"]))),
            )
        }

        api_request = mlodaAPI(features, compute_fws, links)
        assert isinstance(api_request.features, Features)
        assert len(api_request.compute_framework) == len(get_all_subclasses(ComputeFramework))
        assert api_request.links is not None
        assert len(api_request.links) == 1

    def test_setup_engine(self, features: list[str | Feature]) -> None:
        with patch("mloda.core.core.engine.Engine.create_setup_execution_plan"):
            mloda_api = self.init_with_no_params(features)
            assert isinstance(mloda_api.engine, Engine)

    def test_copy_features_default_behavior(self) -> None:
        """Test that by default, features are deep copied and mutations don't affect original."""
        with patch("mloda.core.core.engine.Engine.create_setup_execution_plan"):
            original_features: list[Feature | str] = [Feature("test_feature")]
            original_feature = original_features[0]
            assert isinstance(original_feature, Feature)

            # Create mlodaAPI with default copy_features=True
            api_request = mlodaAPI(original_features)

            # Verify the feature in the mlodaAPI is a different object (was deep copied)
            api_feature = list(api_request.features)[0]
            assert api_feature is not original_feature
            assert api_feature.name == original_feature.name

    def test_copy_features_false_shallow_copies_and_shares_option_values(self) -> None:
        """copy_features=False shallow-copies each Feature; option values stay shared by reference."""
        with patch("mloda.core.core.engine.Engine.create_setup_execution_plan"):
            shared_value = object()  # not deep-copied: the reason the flag exists
            original_features: list[Feature | str] = [Feature("test_feature", options={"k": shared_value})]
            original_feature = original_features[0]
            assert isinstance(original_feature, Feature)

            api_request = mlodaAPI(original_features, copy_features=False)

            # The plan gets a shallow copy (never the caller's object); option values stay shared by reference.
            api_feature = list(api_request.features)[0]
            assert api_feature is not original_feature
            assert api_feature.name == original_feature.name
            assert api_feature.options.get("k") is shared_value

    def test_copy_features_false_accepts_a_generator_of_features(self) -> None:
        with patch("mloda.core.core.engine.Engine.create_setup_execution_plan") as plan_mock:
            originals = [Feature(f"gen_{i}") for i in range(2)]
            api_request = mlodaAPI((o for o in originals), copy_features=False)  # type: ignore[arg-type]
            assert [str(f.name) for f in api_request.features] == ["gen_0", "gen_1"]
            plan_objects = list(api_request.features)
            assert _same_pairs(plan_mock.call_args.args[1], list(zip(originals, plan_objects)))

    def test_copy_features_false_features_object_does_not_share_bookkeeping(self) -> None:
        original = Features([Feature("bk_feature")])
        copied = mlodaAPI._shallow_copy_features(original)
        assert copied.parent_uuids is not original.parent_uuids
        assert copied.requested is not original.requested

    @pytest.mark.parametrize("shape", ["list", "mixed", "features"])
    @pytest.mark.parametrize("copy_features", [True, False])
    def test_api_seeds_only_aliases_for_the_callers_objects(self, copy_features: bool, shape: str) -> None:
        original = Feature("seed_map_feature", options={"k": "v"})
        plan_object = original.copy_for_plan()
        request: Any = {
            "list": [original],
            "mixed": ["mixed_str_feature", original],
            "features": Features([original]),
        }[shape]
        planned: Any = {
            "list": [plan_object],
            "mixed": ["mixed_str_feature", plan_object],
            "features": Features([plan_object]),
        }[shape]
        aliases = mlodaAPI._request_aliases(request, planned, copy_features)
        assert _same_pairs(aliases, [] if copy_features else [(original, plan_object)])

    @pytest.mark.parametrize("copy_features", [True, False])
    def test_engine_maps_plan_objects_and_caller_aliases_to_the_plan_object(self, copy_features: bool) -> None:
        original = Feature("engine_seed_feature", options={"k": "v"})
        seen: list[dict[int, Feature]] = []

        class _Stop(Exception):
            pass

        def spy(engine: Engine, features: Features, *args: Any, **kwargs: Any) -> None:
            seen.append(dict(engine._requested))
            raise _Stop

        with patch.object(Engine, "setup_features_recursion", spy):
            with pytest.raises(_Stop):
                mlodaAPI([original], copy_features=copy_features)

        mapping = seen[0]
        (plan_object,) = {id(p): p for p in mapping.values()}.values()
        assert plan_object is not original
        assert mapping[id(plan_object)] is plan_object
        assert (id(original) in mapping) is (not copy_features)
        if not copy_features:
            assert mapping[id(original)] is plan_object


class TestBareStringRejected:
    def test_api_rejects_bare_string(self) -> None:
        with pytest.raises(SetupConfigurationError):
            mlodaAPI.prepare("abc")
        with pytest.raises(SetupConfigurationError):
            mlodaAPI.run_all("abc")

    def test_bare_string_is_rejected_with_copy_features_false_like_with_true(self) -> None:
        with pytest.raises(SetupConfigurationError, match="wrap a single name in a list") as expected:
            mlodaAPI.prepare("abc", copy_features=True)
        with pytest.raises(SetupConfigurationError, match="wrap a single name in a list") as actual:
            mlodaAPI.prepare("abc", copy_features=False)
        assert str(actual.value) == str(expected.value)


class _ReadOnlyArgsError(Exception):
    """Redacting this fails: args is a property without a setter."""

    @property
    def args(self) -> tuple[Any, ...]:  # type: ignore[override]
        return ("a-registered-secret-value",)


class TestCredentialRedactionExit:
    def test_the_scope_resets_even_when_redacting_the_exception_raises(self) -> None:
        import contextvars

        from mloda.core.abstract_plugins.components.credential_scrub import current_registered_secrets
        from mloda.core.api.request import _CredentialRedaction

        def body() -> frozenset[str]:
            with pytest.raises(Exception):
                with _CredentialRedaction(frozenset({"a-registered-secret-value"})):
                    raise _ReadOnlyArgsError()
            return current_registered_secrets()

        assert contextvars.copy_context().run(body) == frozenset()


class TestSetupEngineRunnerReturnsRunner:
    def test_setup_engine_runner_returns_execution_orchestrator(self) -> None:
        """_setup_engine_runner should return an ExecutionOrchestrator instance (not None)."""
        with patch("mloda.core.core.engine.Engine.create_setup_execution_plan"):
            api = mlodaAPI(["some_feature"])

        mock_orchestrator = Mock(spec=ExecutionOrchestrator)
        with patch.object(api.engine, "compute", return_value=mock_orchestrator):
            result = api._setup_engine_runner()

        assert isinstance(result, ExecutionOrchestrator), (
            "_setup_engine_runner must return the ExecutionOrchestrator, not None"
        )


class TestBatchRunReturnsRunner:
    def test_batch_run_returns_execution_orchestrator(self) -> None:
        """_batch_run should return an ExecutionOrchestrator instance (not None)."""
        with patch("mloda.core.core.engine.Engine.create_setup_execution_plan"):
            api = mlodaAPI(["some_feature"])

        mock_orchestrator = Mock(spec=ExecutionOrchestrator)
        with (
            patch.object(api, "_setup_engine_runner", return_value=mock_orchestrator),
            patch.object(api, "_run_engine_computation"),
        ):
            result = api._batch_run()

        assert isinstance(result, ExecutionOrchestrator), "_batch_run must return the ExecutionOrchestrator, not None"


class TestShutdownRunnerManagerDeleted:
    def test_mloda_api_has_no_shutdown_runner_manager_method(self) -> None:
        """mlodaAPI should not have a _shutdown_runner_manager method."""
        assert not hasattr(mlodaAPI, "_shutdown_runner_manager"), (
            "_shutdown_runner_manager should be deleted to avoid double shutdown"
        )


_CONN_SEEN: list[tuple[Any, str | None]] = []


class ConnSugarRoot(DataCreatorFeatureGroup):
    """Sqlite root that records each feature's connection object and bound connection_handle."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"conn_sugar_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {SqliteFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        for feature in features.features:
            _CONN_SEEN.append((feature.connection, feature.options.get("connection_handle")))
        return {"conn_sugar_col": [1, 2]}


def _run_conn_sugar(features: list[Feature], **kwargs: Any) -> dict[int, str | None]:
    _CONN_SEEN.clear()
    result = mloda.run_all(
        features,
        compute_frameworks=[SqliteFramework],
        plugin_collector=PluginCollector.enabled_feature_groups({ConnSugarRoot}),
        parallelization_modes={ParallelizationMode.SYNC},
        **kwargs,
    )
    assert result[0].column("conn_sugar_col").to_pylist() == [1, 2]
    return {id(conn): handle for conn, handle in _CONN_SEEN}


class TestFeatureConnectionIntake:
    @pytest.fixture
    def conns(self) -> Any:
        first = sqlite3.connect(":memory:")
        second = sqlite3.connect(":memory:")
        yield first, second
        first.close()
        second.close()

    def test_features_differing_only_in_connection_each_bind_their_own_in_request_order(self, conns: Any) -> None:
        first, second = conns
        seen = _run_conn_sugar(
            [Feature("conn_sugar_col", connection=first), Feature("conn_sugar_col", connection=second)]
        )
        assert seen == {id(first): "_feature_connection_0", id(second): "_feature_connection_1"}

    def test_features_sharing_one_options_instance_bind_their_own_and_leave_it_untouched(self, conns: Any) -> None:
        first, second = conns
        shared = Options({"k": "v"})
        seen = _run_conn_sugar(
            [
                Feature("conn_sugar_col", options=shared, connection=first),
                Feature("conn_sugar_col", options=shared, connection=second),
            ]
        )
        assert seen == {id(first): "_feature_connection_0", id(second): "_feature_connection_1"}
        assert shared.get("connection_handle") is None

    def test_a_user_named_connection_keeps_its_handle_and_the_users_collection_is_unchanged(self, conns: Any) -> None:
        first, second = conns
        dac = DataAccessCollection(connections={"mine": first})
        seen = _run_conn_sugar(
            [Feature("conn_sugar_col", connection=first), Feature("conn_sugar_col", connection=second)],
            data_access_collection=dac,
        )
        assert seen == {id(first): "mine", id(second): "_feature_connection_1"}
        assert dac.connections == {"mine": first}
        assert dac._auto_handles == set()

    def test_copy_features_true_leaves_the_users_feature_without_a_handle(self, conns: Any) -> None:
        first, _ = conns
        feature = Feature("conn_sugar_col", connection=first)
        seen = _run_conn_sugar([feature])
        assert seen == {id(first): "_feature_connection_0"}
        assert feature.options.get("connection_handle") is None

    def test_copy_features_false_rederives_the_handle_on_every_run(self, conns: Any) -> None:
        first, _ = conns
        feature = Feature("conn_sugar_col", connection=first)
        assert _run_conn_sugar([feature], copy_features=False) == {id(first): "_feature_connection_0"}
        dac = DataAccessCollection(connections={"mine": first})
        assert _run_conn_sugar([feature], copy_features=False, data_access_collection=dac) == {id(first): "mine"}

    def test_names_follow_request_order_not_the_set_order_of_a_user_collection_and_repeat_across_runs(
        self, conns: Any
    ) -> None:
        first, second = conns
        extra = sqlite3.connect(":memory:")
        try:
            features = [Feature("conn_sugar_col", connection=first), Feature("conn_sugar_col", connection=second)]
            expected = {id(first): "_feature_connection_0", id(second): "_feature_connection_1"}
            for _ in range(2):
                dac = DataAccessCollection({second, extra, first})
                assert _run_conn_sugar(features, data_access_collection=dac) == expected
        finally:
            extra.close()


class ConnValueRoot(DataCreatorFeatureGroup):
    """Sqlite root whose value is the connection's user_version, so each connection yields its own frame."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"conn_value_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {SqliteFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        connection = next(iter(features.features)).connection
        return {"conn_value_col": [connection.execute("PRAGMA user_version").fetchone()[0]]}


class TestFrameForConnectionFeature:
    def test_frame_for_a_connection_feature_returns_its_own_frame_with_copy_features(self) -> None:
        first = sqlite3.connect(":memory:")
        second = sqlite3.connect(":memory:")
        try:
            first.execute("PRAGMA user_version = 11")
            second.execute("PRAGMA user_version = 22")
            f1 = Feature("conn_value_col", connection=first)
            f2 = Feature("conn_value_col", connection=second)
            result = mloda.run_all(
                [f1, f2],
                compute_frameworks=[SqliteFramework],
                plugin_collector=PluginCollector.enabled_feature_groups({ConnValueRoot}),
                parallelization_modes={ParallelizationMode.SYNC},
            )
            assert result.frame_for(f1).column("conn_value_col").to_pylist() == [11]
            assert result.frame_for(f2).column("conn_value_col").to_pylist() == [22]
        finally:
            first.close()
            second.close()


_CONN_FRAMEWORK_NAMES = ["sqlite", "duckdb"]
_CONN_ROOT_CALLS: list[str] = []
_TAG_SQL = "SELECT v FROM tag"
_CONN_DIRECTIVES = (
    "forward_group_false",
    "forward_group_false_pinned",
    "forward_group_exclude",
    "forward_to_inputs_false",
    "forward_group_allowlist",
    "forward_group_allowlist_with_key",
    "explicit_handle",
)


def _framework(name: str) -> type[ComputeFramework]:
    if name == "sqlite":
        return SqliteFramework
    pytest.importorskip("duckdb")
    from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_framework import DuckDBFramework

    return DuckDBFramework


def _new_conn(framework: str, tag: int) -> Any:
    if framework == "sqlite":
        conn = sqlite3.connect(":memory:")
    else:
        conn = pytest.importorskip("duckdb").connect()
    conn.execute("CREATE TABLE tag (v INTEGER)")
    conn.execute("INSERT INTO tag VALUES (?)", [tag])
    return conn


def _conn_input(directive: str, options: Options, key: str, framework: str) -> Feature:
    if directive == "forward_group_false":
        return Feature("conn_root", forward_group=False)
    if directive == "forward_group_false_pinned":
        return Feature("conn_root", compute_framework=_framework(framework).get_class_name(), forward_group=False)
    if directive == "forward_group_exclude":
        return Feature("conn_root", forward_group_exclude={key})
    if directive == "forward_to_inputs_false":
        return Feature("conn_root")
    if directive == "forward_group_allowlist":
        return Feature("conn_root", forward_group=frozenset({"other"}))
    if directive == "forward_group_allowlist_with_key":
        return Feature("conn_root", forward_group=frozenset({key}))
    return Feature("conn_root", Options(group={key: options.get(key)}), forward_group=False)


def _conn_root(framework_name: str) -> type[FeatureGroup]:

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        _CONN_ROOT_CALLS.append("conn_root")
        return {"conn_root": [1, 2]}

    return type(
        f"ConnRoot{framework_name}",
        (DataCreatorFeatureGroup,),
        {
            "feature_names_supported": classmethod(lambda cls: {"conn_root"}),
            "compute_framework_rule": classmethod(lambda cls: {_framework(framework_name)}),
            "calculate_feature": classmethod(calculate_feature),
        },
    )


def _conn_consumer_class(framework_name: str, replaces: bool, directive: str, key: str) -> type[FeatureGroup]:

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        tag = data.connection.execute(_TAG_SQL).fetchall()[0][0]
        if replaces:
            return {"conn_app": [tag, tag]}
        return data.append_columns({"conn_app": [tag, tag]})

    def input_features(self: Any, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {_conn_input(directive, options, key, framework_name)}

    members: dict[str, Any] = {
        "feature_names_supported": classmethod(lambda cls: {"conn_app"}),
        "compute_framework_rule": classmethod(lambda cls: {_framework(framework_name)}),
        "replaces_rows": classmethod(lambda cls: replaces),
        "calculate_feature": classmethod(calculate_feature),
        "input_features": input_features,
    }
    if directive == "forward_to_inputs_false":
        members["PROPERTY_MAPPING"] = {
            key: property_spec("consumer-local handle", context=False, forward_to_inputs=False, default=None)
        }
    kind = "Replace" if replaces else "Append"
    return type(f"ConnApp{framework_name}{kind}{directive}{key}", (FeatureGroup,), members)


_CONN_ROOTS = {name: _conn_root(name) for name in _CONN_FRAMEWORK_NAMES}
_CONN_SELECTORS = ("connection_handle", "data_access_handle")
_CONN_CONSUMERS = {
    (name, replaces, directive, selector): _conn_consumer_class(name, replaces, directive, selector)
    for selector in _CONN_SELECTORS
    for name in _CONN_FRAMEWORK_NAMES
    for replaces in (False, True)
    for directive in _CONN_DIRECTIVES
}
_DIRECTIVE_TEXT = {
    "forward_group_false": "forward_group=False",
    "forward_group_false_pinned": "forward_group=False",
    "forward_group_exclude": "forward_group_exclude",
    "forward_to_inputs_false": "forward_to_inputs=False",
    "forward_group_allowlist": "a forward_group allowlist without it",
}
_CONN_KINDS = pytest.mark.parametrize("replaces", [False, True], ids=["append", "replace"])
_CONN_FW = pytest.mark.parametrize("framework", _CONN_FRAMEWORK_NAMES)
_CONN_SEL = pytest.mark.parametrize("selector", _CONN_SELECTORS)


def _conn_twins(selector: str, first: Any, second: Any, name: str = "conn_app") -> tuple[list[Feature], dict[str, Any]]:
    if selector == "connection_handle":
        return [Feature(name, connection=first), Feature(name, connection=second)], {}
    features = [
        Feature(name, Options(group={"data_access_handle": "h1"})),
        Feature(name, Options(group={"data_access_handle": "h2"})),
    ]
    return features, {"data_access_collection": DataAccessCollection(connections={"h1": first, "h2": second})}


def _conn_arguments(
    framework: str, replaces: bool, directive: str, selector: str = "connection_handle"
) -> dict[str, Any]:
    groups = {_CONN_ROOTS[framework], _CONN_CONSUMERS[(framework, replaces, directive, selector)]}
    return {
        "compute_frameworks": [_framework(framework)],
        "plugin_collector": PluginCollector.enabled_feature_groups(groups),
        "parallelization_modes": {ParallelizationMode.SYNC},
    }


class _ChainBase:
    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {SqliteFramework}


class ChainRoot(_ChainBase, DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chain_a"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        _CONN_ROOT_CALLS.append("chain_a")
        return {"chain_a": [1, 2]}


class ChainMiddle(_ChainBase, FeatureGroup):
    handle_on_input = False

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chain_b"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if self.handle_on_input:
            return {Feature("chain_a", Options(group={"connection_handle": "h1"}), forward_group=False)}
        return {Feature("chain_a")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        tag = data.connection.execute(_TAG_SQL).fetchall()[0][0]
        return data.append_columns({"chain_b": [tag, tag]})


class ChainMiddleWithHandle(ChainMiddle):
    handle_on_input = True


class ChainConsumer(_ChainBase, FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chain_c"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("chain_b", forward_group=False)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_columns({"chain_c": [7, 7]})


class ListHandleRoot(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"list_root"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [{"list_root": 1}, {"list_root": 2}]


class ListHandleConsumer(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"list_app"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("list_root", forward_group=False)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"list_app": [value * 10 for value in data["list_root"]]}


class TestForwardingDirectivesAndConnectionHandle:
    @pytest.fixture(autouse=True)
    def _reset(self) -> None:
        _CONN_ROOT_CALLS.clear()

    @pytest.fixture
    def new_conn(self) -> Any:
        opened: list[Any] = []

        def make(framework: str, tag: int) -> Any:
            opened.append(_new_conn(framework, tag))
            return opened[-1]

        yield make
        for conn in opened:
            conn.close()

    @_CONN_FW
    @_CONN_KINDS
    @_CONN_SEL
    @pytest.mark.parametrize("directive", list(_DIRECTIVE_TEXT))
    def test_twins_on_two_connections_are_refused_at_plan_time_naming_the_directive(
        self, new_conn: Any, framework: str, replaces: bool, directive: str, selector: str
    ) -> None:
        first, second = new_conn(framework, 11), new_conn(framework, 22)
        features, extra = _conn_twins(selector, first, second)
        consumer = _CONN_CONSUMERS[(framework, replaces, directive, selector)]

        with pytest.raises(ValueError) as raised:
            mloda.prepare(features, **_conn_arguments(framework, replaces, directive, selector), **extra)

        message = str(raised.value)
        assert "conn_root" in message
        assert consumer.__name__ in message
        assert _DIRECTIVE_TEXT[directive] in message
        assert f"has no '{selector}'" in message
        assert f"Set '{selector}' on the input" in message
        assert _CONN_ROOT_CALLS == []

    @_CONN_FW
    @_CONN_KINDS
    @_CONN_SEL
    @pytest.mark.parametrize("directive", ["explicit_handle", "forward_group_allowlist_with_key"])
    def test_twins_work_when_the_input_carries_the_handle(
        self, new_conn: Any, framework: str, replaces: bool, directive: str, selector: str
    ) -> None:
        first, second = new_conn(framework, 11), new_conn(framework, 22)
        (f1, f2), extra = _conn_twins(selector, first, second)

        result = mloda.run_all([f1, f2], **_conn_arguments(framework, replaces, directive, selector), **extra)

        assert len(result) == 2
        assert result.frame_for(f1).column("conn_app").to_pylist() == [11, 11]
        assert result.frame_for(f2).column("conn_app").to_pylist() == [22, 22]

    @_CONN_FW
    @_CONN_KINDS
    @pytest.mark.parametrize("directive", ["forward_group_false", "forward_group_false_pinned"])
    def test_one_request_on_one_connection_with_forward_group_false_still_works(
        self, new_conn: Any, framework: str, replaces: bool, directive: str
    ) -> None:
        feature = Feature("conn_app", connection=new_conn(framework, 11))

        result = mloda.run_all([feature], **_conn_arguments(framework, replaces, directive))

        assert result.frame_for(feature).column("conn_app").to_pylist() == [11, 11]

    def test_a_non_root_input_kept_off_the_handle_adopts_the_handle_its_own_input_sets(self, new_conn: Any) -> None:
        h1, h2 = new_conn("sqlite", 11), new_conn("sqlite", 22)

        result = mloda.run_all(
            [Feature("chain_c", Options(group={"connection_handle": "h1"}))],
            compute_frameworks=[SqliteFramework],
            plugin_collector=PluginCollector.enabled_feature_groups({ChainRoot, ChainMiddleWithHandle, ChainConsumer}),
            parallelization_modes={ParallelizationMode.SYNC},
            data_access_collection=DataAccessCollection(connections={"h1": h1, "h2": h2}),
        )

        assert result[0].column("chain_c").to_pylist() == [7, 7]

    @_CONN_SEL
    def test_a_chain_is_refused_at_its_root_naming_the_root_input_and_the_directive(
        self, new_conn: Any, selector: str
    ) -> None:
        first, second = new_conn("sqlite", 11), new_conn("sqlite", 22)
        features, extra = _conn_twins(selector, first, second, "chain_c")

        with pytest.raises(ValueError) as raised:
            mloda.prepare(
                features,
                compute_frameworks=[SqliteFramework],
                plugin_collector=PluginCollector.enabled_feature_groups({ChainRoot, ChainMiddle, ChainConsumer}),
                parallelization_modes={ParallelizationMode.SYNC},
                **extra,
            )

        message = str(raised.value)
        assert "chain_a" in message
        assert ChainConsumer.__name__ in message
        assert "forward_group=False" in message
        assert f"has no '{selector}'" in message
        assert f"Set '{selector}' on the input" in message
        assert _CONN_ROOT_CALLS == []

    def test_a_non_string_handle_on_a_connectionless_framework_does_not_crash_the_run(self, new_conn: Any) -> None:
        feature = Feature("list_app", Options(group={"data_access_handle": ["h1", "h2"]}))

        result = mloda.run_all(
            [feature],
            compute_frameworks=[PythonDictFramework],
            plugin_collector=PluginCollector.enabled_feature_groups({ListHandleRoot, ListHandleConsumer}),
            parallelization_modes={ParallelizationMode.SYNC},
            data_access_collection=DataAccessCollection(connections={"h1": new_conn("sqlite", 11)}),
        )

        assert result[0] == {"list_app": [10, 20]}
