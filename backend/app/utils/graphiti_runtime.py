"""
Graphiti 运行时辅助工具。

Phase 1 先提供最小共享脚手架，集中处理：
1. Neo4j / Graphiti 连接参数读取
2. Flask 同步上下文调用 Graphiti async API 的桥接
3. 延迟导入 graphiti-core，避免在依赖尚未安装时破坏其它模块导入
"""

from __future__ import annotations

import atexit
import asyncio
import logging
import os
import threading
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, TypeVar, cast

from ..config import Config

T = TypeVar('T')
logger = logging.getLogger(__name__)

_DEFAULT_NEO4J_URI = 'bolt://localhost:7687'
_DEFAULT_NEO4J_USER = 'neo4j'
_DEFAULT_NEO4J_PASSWORD = 'password'
_GRAPHITI_LOOP: asyncio.AbstractEventLoop | None = None
_GRAPHITI_LOOP_THREAD: threading.Thread | None = None
_GRAPHITI_LOOP_LOCK = threading.Lock()


@dataclass(frozen=True)
class GraphitiConnectionSettings:
    """Graphiti 连接 Neo4j 所需的基础配置。"""

    uri: str
    user: str
    password: str


def get_graphiti_connection_settings(config_cls: type[Config] = Config) -> GraphitiConnectionSettings:
    """从 Config（或环境变量回退）中读取 Graphiti 连接配置。"""

    return GraphitiConnectionSettings(
        uri=getattr(config_cls, 'NEO4J_URI', None) or os.environ.get('NEO4J_URI', _DEFAULT_NEO4J_URI),
        user=getattr(config_cls, 'NEO4J_USER', None) or os.environ.get('NEO4J_USER', _DEFAULT_NEO4J_USER),
        password=getattr(config_cls, 'NEO4J_PASSWORD', None) or os.environ.get('NEO4J_PASSWORD', _DEFAULT_NEO4J_PASSWORD),
    )


def create_graphiti_client(config_cls: type[Config] = Config, **kwargs: Any) -> Any:
    """延迟创建 Graphiti 客户端，避免模块导入阶段强依赖 graphiti-core。

    Graphiti 官方构造函数同时支持：
    1. `uri/user/password` 直连 Neo4j
    2. `graph_driver=...` 注入自定义驱动

    这里默认沿用仓库当前的 Neo4j 配置读取逻辑，但如果调用方已经显式传入
    连接参数或 `graph_driver`，则不再覆盖，方便后续 Phase 2/3 在 helper 层做
    兼容迁移。
    """

    from graphiti_core import Graphiti

    graphiti_kwargs = dict(kwargs)

    if graphiti_kwargs.get('graph_driver') is None:
        settings = get_graphiti_connection_settings(config_cls)
        graphiti_kwargs.setdefault('uri', settings.uri)
        graphiti_kwargs.setdefault('user', settings.user)
        graphiti_kwargs.setdefault('password', settings.password)

    return Graphiti(**graphiti_kwargs)


def _ensure_graphiti_loop() -> asyncio.AbstractEventLoop:
    """为 Graphiti async 客户端提供单一后台事件循环。"""

    global _GRAPHITI_LOOP, _GRAPHITI_LOOP_THREAD

    with _GRAPHITI_LOOP_LOCK:
        if _GRAPHITI_LOOP is not None and _GRAPHITI_LOOP.is_running():
            return _GRAPHITI_LOOP

        loop = asyncio.new_event_loop()
        ready = threading.Event()

        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                logger.debug('shutdown_asyncgens failed', exc_info=True)
            finally:
                asyncio.set_event_loop(None)
                loop.close()

        thread = threading.Thread(
            target=_run_loop,
            name='graphiti-runtime-loop',
            daemon=True,
        )
        thread.start()
        ready.wait()

        _GRAPHITI_LOOP = loop
        _GRAPHITI_LOOP_THREAD = thread
        return loop


def _shutdown_graphiti_loop() -> None:
    global _GRAPHITI_LOOP, _GRAPHITI_LOOP_THREAD

    with _GRAPHITI_LOOP_LOCK:
        loop = _GRAPHITI_LOOP
        thread = _GRAPHITI_LOOP_THREAD
        if loop is None:
            return
        if loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        _GRAPHITI_LOOP = None
        _GRAPHITI_LOOP_THREAD = None


atexit.register(_shutdown_graphiti_loop)


def run_graphiti_async(task: Awaitable[T] | Callable[[], Awaitable[T]]) -> T:
    """在同步代码中执行 Graphiti 异步调用。

    Graphiti 官方 API（如 build_indices_and_constraints / add_episode / search / close）
    为 async 方法。当前后端主流程仍以 Flask 同步视图和线程为主，因此这里统一提供
    一个最小桥接层，供后续服务迁移复用。
    """

    awaitable = task() if callable(task) else task
    loop = _ensure_graphiti_loop()
    future = asyncio.run_coroutine_threadsafe(awaitable, loop)
    return future.result()


def close_graphiti_client(client: Any) -> None:
    """同步关闭 Graphiti 客户端。"""

    close_method = getattr(client, 'close', None)
    if close_method is None:
        return

    run_graphiti_async(cast(Callable[[], Awaitable[Any]], close_method))
