import importlib.util
import sys
import types
from pathlib import Path

import pytest


class FakeLLMConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeOpenAIClient:
    def __init__(self, config, **kwargs):
        self.config = config
        self.kwargs = kwargs


class FakeOpenAIEmbedderConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeOpenAIEmbedder:
    def __init__(self, config):
        self.config = config


class FakeOpenAIRerankerClient:
    def __init__(self, config):
        self.config = config


class FakeEpisodeType:
    text = "text"


class FakeRawEpisode:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class FakeGraphiti:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.add_calls = []
        self.closed = False
        FakeGraphiti.instances.append(self)

    async def add_episode_bulk(self, bulk_episodes, group_id, **kwargs):
        self.add_calls.append(
            {
                "bulk_episodes": bulk_episodes,
                "group_id": group_id,
                "kwargs": kwargs,
            }
        )
        return types.SimpleNamespace(
            episodes=[types.SimpleNamespace(uuid_=f"episode-{index}") for index, _ in enumerate(bulk_episodes, start=1)]
        )

    async def close(self):
        self.closed = True
        return "closed"


class FakeGraphitiModule(types.ModuleType):
    def __init__(self):
        super().__init__("graphiti_core")
        self.__path__ = []
        self.Graphiti = FakeGraphiti


class FakePackage(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []


class FakeLeafModule(types.ModuleType):
    pass



def _load_updater_module():
    backend_dir = Path(__file__).resolve().parents[1]
    app_dir = backend_dir / 'app'
    module_name = 'app.services.zep_graph_memory_updater'

    for name in [
        module_name,
        'app.config',
        'app.utils.graphiti_runtime',
        'app.utils.logger',
    ]:
        sys.modules.pop(name, None)

    sys.modules['app'] = types.ModuleType('app')
    sys.modules['app'].__path__ = [str(app_dir)]
    sys.modules['app.services'] = types.ModuleType('app.services')
    sys.modules['app.services'].__path__ = [str(app_dir / 'services')]
    sys.modules['app.utils'] = types.ModuleType('app.utils')
    sys.modules['app.utils'].__path__ = [str(app_dir / 'utils')]

    spec = importlib.util.spec_from_file_location(module_name, app_dir / 'services' / 'zep_graph_memory_updater.py')
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module



def _install_fake_graphiti(monkeypatch):
    FakeGraphiti.instances = []

    root_module = FakeGraphitiModule()
    cross_encoder_pkg = FakePackage('graphiti_core.cross_encoder')
    cross_encoder_leaf = FakeLeafModule('graphiti_core.cross_encoder.openai_reranker_client')
    cross_encoder_leaf.OpenAIRerankerClient = FakeOpenAIRerankerClient

    embedder_pkg = FakePackage('graphiti_core.embedder')
    embedder_leaf = FakeLeafModule('graphiti_core.embedder.openai')
    embedder_leaf.OpenAIEmbedder = FakeOpenAIEmbedder
    embedder_leaf.OpenAIEmbedderConfig = FakeOpenAIEmbedderConfig

    llm_leaf = FakeLeafModule('graphiti_core.llm_client')
    llm_leaf.LLMConfig = FakeLLMConfig
    llm_leaf.OpenAIClient = FakeOpenAIClient

    nodes_leaf = FakeLeafModule('graphiti_core.nodes')
    nodes_leaf.EpisodeType = FakeEpisodeType

    utils_pkg = FakePackage('graphiti_core.utils')
    bulk_leaf = FakeLeafModule('graphiti_core.utils.bulk_utils')
    bulk_leaf.RawEpisode = FakeRawEpisode

    monkeypatch.setitem(sys.modules, 'graphiti_core', root_module)
    monkeypatch.setitem(sys.modules, 'graphiti_core.cross_encoder', cross_encoder_pkg)
    monkeypatch.setitem(sys.modules, 'graphiti_core.cross_encoder.openai_reranker_client', cross_encoder_leaf)
    monkeypatch.setitem(sys.modules, 'graphiti_core.embedder', embedder_pkg)
    monkeypatch.setitem(sys.modules, 'graphiti_core.embedder.openai', embedder_leaf)
    monkeypatch.setitem(sys.modules, 'graphiti_core.llm_client', llm_leaf)
    monkeypatch.setitem(sys.modules, 'graphiti_core.nodes', nodes_leaf)
    monkeypatch.setitem(sys.modules, 'graphiti_core.utils', utils_pkg)
    monkeypatch.setitem(sys.modules, 'graphiti_core.utils.bulk_utils', bulk_leaf)



def test_init_fails_early_without_graphiti_runtime(monkeypatch):
    module = _load_updater_module()
    monkeypatch.setattr(module.Config, 'LLM_API_KEY', 'test-llm-key', raising=False)
    monkeypatch.setattr(module.Config, 'LLM_BASE_URL', 'https://llm.example.test/v1', raising=False)
    monkeypatch.setattr(module.Config, 'LLM_MODEL_NAME', 'gpt-test', raising=False)
    monkeypatch.setattr(
        module.ZepGraphMemoryUpdater,
        '_load_graphiti_sdk',
        lambda self: (_ for _ in ()).throw(RuntimeError('graphiti-core 未安装')),
    )

    with pytest.raises(RuntimeError, match='graphiti-core 未安装'):
        module.ZepGraphMemoryUpdater('graph-missing')


def test_send_batch_activities_uses_graphiti_bulk_episode_updates(monkeypatch):
    _install_fake_graphiti(monkeypatch)
    module = _load_updater_module()
    monkeypatch.setattr(module.Config, 'LLM_API_KEY', 'test-llm-key', raising=False)
    monkeypatch.setattr(module.Config, 'LLM_BASE_URL', 'https://llm.example.test/v1', raising=False)
    monkeypatch.setattr(module.Config, 'LLM_MODEL_NAME', 'gpt-test', raising=False)

    updater = module.ZepGraphMemoryUpdater('graph-1')
    activities = [
        module.AgentActivity(
            platform='twitter',
            agent_id=1,
            agent_name='Alice',
            action_type='CREATE_POST',
            action_args={'content': 'Hello world'},
            round_num=3,
            timestamp='2026-03-15T12:00:00',
        ),
        module.AgentActivity(
            platform='twitter',
            agent_id=2,
            agent_name='Bob',
            action_type='FOLLOW',
            action_args={'target_user_name': 'Alice'},
            round_num=3,
            timestamp='2026-03-15T12:00:05Z',
        ),
    ]

    updater._send_batch_activities(activities, 'twitter')

    stats = updater.get_stats()
    assert stats['batches_sent'] == 1
    assert stats['items_sent'] == 2
    assert stats['failed_count'] == 0

    client = FakeGraphiti.instances[0]
    assert len(client.add_calls) == 1
    call = client.add_calls[0]
    assert call['group_id'] == 'graph-1'
    assert len(call['bulk_episodes']) == 2
    assert call['bulk_episodes'][0].content == 'Alice: 发布了一条帖子：「Hello world」'
    assert call['bulk_episodes'][0].source_description == 'MiroFish simulation activity (twitter)'
    assert call['bulk_episodes'][0].reference_time.tzinfo is not None
    assert call['bulk_episodes'][1].content == 'Bob: 关注了用户「Alice」'



def test_stop_flushes_pending_activity_and_filters_do_nothing(monkeypatch):
    _install_fake_graphiti(monkeypatch)
    module = _load_updater_module()
    monkeypatch.setattr(module.Config, 'LLM_API_KEY', 'test-llm-key', raising=False)
    monkeypatch.setattr(module.Config, 'LLM_BASE_URL', 'https://llm.example.test/v1', raising=False)
    monkeypatch.setattr(module.Config, 'LLM_MODEL_NAME', 'gpt-test', raising=False)

    updater = module.ZepGraphMemoryUpdater('graph-2')
    updater.add_activity(
        module.AgentActivity(
            platform='reddit',
            agent_id=3,
            agent_name='Carol',
            action_type='DO_NOTHING',
            action_args={},
            round_num=1,
            timestamp='2026-03-15T12:05:00',
        )
    )
    updater.add_activity(
        module.AgentActivity(
            platform='reddit',
            agent_id=4,
            agent_name='Dave',
            action_type='SEARCH_USER',
            action_args={'username': 'Carol'},
            round_num=1,
            timestamp='2026-03-15T12:05:10',
        )
    )

    updater.stop()

    stats = updater.get_stats()
    assert stats['total_activities'] == 1
    assert stats['skipped_count'] == 1
    assert stats['batches_sent'] == 1
    assert stats['items_sent'] == 1
    assert stats['queue_size'] == 0
    assert stats['buffer_sizes']['reddit'] == 0

    client = FakeGraphiti.instances[0]
    assert client.closed is True
    assert client.add_calls[0]['bulk_episodes'][0].content == 'Dave: 搜索了用户「Carol」'
