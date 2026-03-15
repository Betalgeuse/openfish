import importlib.util
import sys
import types
from pathlib import Path


def _load_graphiti_runtime_module():
    backend_dir = Path(__file__).resolve().parents[1]
    app_dir = backend_dir / 'app'
    module_name = 'app.utils.graphiti_runtime'

    sys.modules.pop(module_name, None)
    sys.modules['app'] = types.ModuleType('app')
    sys.modules['app'].__path__ = [str(app_dir)]
    sys.modules['app.utils'] = types.ModuleType('app.utils')
    sys.modules['app.utils'].__path__ = [str(app_dir / 'utils')]

    spec = importlib.util.spec_from_file_location(module_name, app_dir / 'utils' / 'graphiti_runtime.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


graphiti_runtime = _load_graphiti_runtime_module()
GraphitiConnectionSettings = graphiti_runtime.GraphitiConnectionSettings
close_graphiti_client = graphiti_runtime.close_graphiti_client
create_graphiti_client = graphiti_runtime.create_graphiti_client
get_graphiti_connection_settings = graphiti_runtime.get_graphiti_connection_settings
run_graphiti_async = graphiti_runtime.run_graphiti_async


class DummyConfig:
    NEO4J_URI = 'bolt://example.test:7687'
    NEO4J_USER = 'graph-user'
    NEO4J_PASSWORD = 'secret'


class EmptyConfig:
    NEO4J_URI = None
    NEO4J_USER = None
    NEO4J_PASSWORD = None


class FakeGraphiti:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.closed = False

    async def close(self):
        self.closed = True
        return 'closed'


class FakeGraphitiModule(types.SimpleNamespace):
    pass


def test_get_graphiti_connection_settings_prefers_config_values(monkeypatch):
    monkeypatch.setenv('NEO4J_URI', 'bolt://env.test:7687')
    settings = get_graphiti_connection_settings(DummyConfig)

    assert settings == GraphitiConnectionSettings(
        uri='bolt://example.test:7687',
        user='graph-user',
        password='secret',
    )


def test_get_graphiti_connection_settings_falls_back_to_env(monkeypatch):
    monkeypatch.setenv('NEO4J_URI', 'bolt://env.test:7687')
    monkeypatch.setenv('NEO4J_USER', 'env-user')
    monkeypatch.setenv('NEO4J_PASSWORD', 'env-secret')

    settings = get_graphiti_connection_settings(EmptyConfig)

    assert settings == GraphitiConnectionSettings(
        uri='bolt://env.test:7687',
        user='env-user',
        password='env-secret',
    )


def test_run_graphiti_async_executes_async_work():
    async def sample():
        return 'ok'

    assert run_graphiti_async(sample) == 'ok'


def test_create_and_close_graphiti_client_use_lazy_import(monkeypatch):
    fake_module = FakeGraphitiModule(Graphiti=FakeGraphiti)
    monkeypatch.setitem(sys.modules, 'graphiti_core', fake_module)

    client = create_graphiti_client(DummyConfig, store_raw_episode_content=False)

    assert isinstance(client, FakeGraphiti)
    assert client.kwargs == {
        'uri': 'bolt://example.test:7687',
        'user': 'graph-user',
        'password': 'secret',
        'store_raw_episode_content': False,
    }

    close_graphiti_client(client)
    assert client.closed is True


def test_create_graphiti_client_respects_explicit_connection_overrides(monkeypatch):
    fake_module = FakeGraphitiModule(Graphiti=FakeGraphiti)
    monkeypatch.setitem(sys.modules, 'graphiti_core', fake_module)

    client = create_graphiti_client(
        DummyConfig,
        uri='bolt://override.test:7687',
        user='override-user',
        password='override-secret',
    )

    assert client.kwargs == {
        'uri': 'bolt://override.test:7687',
        'user': 'override-user',
        'password': 'override-secret',
    }


def test_create_graphiti_client_allows_graph_driver_without_injecting_neo4j_credentials(monkeypatch):
    fake_module = FakeGraphitiModule(Graphiti=FakeGraphiti)
    fake_driver = object()
    monkeypatch.setitem(sys.modules, 'graphiti_core', fake_module)

    client = create_graphiti_client(
        EmptyConfig,
        graph_driver=fake_driver,
        store_raw_episode_content=False,
    )

    assert client.kwargs == {
        'graph_driver': fake_driver,
        'store_raw_episode_content': False,
    }
