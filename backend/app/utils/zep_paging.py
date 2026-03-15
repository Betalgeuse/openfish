"""Zep/Graphiti 图谱读取兼容层。

保留 `fetch_all_nodes` / `fetch_all_edges` 这组既有接口：
- 旧 Zep SDK 调用方继续使用 UUID cursor 分页
- Phase 2 Graphiti/Neo4j 调用方可改为直接读取 Neo4j 中的 group_id 分区数据

这样可以在不做大范围重命名的前提下，逐步把读取链路从 Zep 迁移到 Graphiti。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from neo4j import Driver, GraphDatabase
from zep_cloud import InternalServerError
from zep_cloud.client import Zep

from ..config import Config
from .logger import get_logger

logger = get_logger('mirofish.zep_paging')

_DEFAULT_PAGE_SIZE = 100
_MAX_NODES = 2000
_DEFAULT_MAX_RETRIES = 3
_DEFAULT_RETRY_DELAY = 2.0  # seconds, doubles each retry

_ENTITY_LABEL = 'Entity'
_RELATES_TO_LABEL = 'RELATES_TO'
_NODE_RESERVED_FIELDS = {
    'uuid',
    'name',
    'group_id',
    'name_embedding',
    'summary',
    'created_at',
    'labels',
}
_EDGE_RESERVED_FIELDS = {
    'uuid',
    'source_node_uuid',
    'target_node_uuid',
    'fact',
    'fact_embedding',
    'name',
    'group_id',
    'episodes',
    'created_at',
    'expired_at',
    'valid_at',
    'invalid_at',
}


@dataclass(slots=True)
class GraphNodeCompat:
    """兼容旧 Zep node 对象字段的 Graphiti/Neo4j 节点视图。"""

    uuid_: str
    name: str = ''
    labels: list[str] = field(default_factory=list)
    summary: str = ''
    attributes: dict[str, Any] = field(default_factory=dict)
    created_at: Any = None
    group_id: str = ''

    @property
    def uuid(self) -> str:
        return self.uuid_


@dataclass(slots=True)
class GraphEdgeCompat:
    """兼容旧 Zep edge 对象字段的 Graphiti/Neo4j 边视图。"""

    uuid_: str
    name: str = ''
    fact: str = ''
    source_node_uuid: str = ''
    target_node_uuid: str = ''
    attributes: dict[str, Any] = field(default_factory=dict)
    created_at: Any = None
    valid_at: Any = None
    invalid_at: Any = None
    expired_at: Any = None
    episodes: list[str] = field(default_factory=list)
    group_id: str = ''

    @property
    def uuid(self) -> str:
        return self.uuid_

    @property
    def episode_ids(self) -> list[str]:
        return self.episodes


@dataclass(slots=True)
class Neo4jGraphReader:
    """供 Phase 2 读取路径使用的轻量 Neo4j reader。"""

    driver: Driver
    owns_driver: bool = False

    def close(self) -> None:
        if self.owns_driver:
            self.driver.close()


def create_neo4j_graph_reader(
    config_cls: type[Config] = Config,
    *,
    driver: Driver | None = None,
) -> Neo4jGraphReader:
    """按当前 Config 创建一个同步 Neo4j reader。"""

    if driver is not None:
        return Neo4jGraphReader(driver=driver, owns_driver=False)

    created_driver = GraphDatabase.driver(
        config_cls.NEO4J_URI,
        auth=(config_cls.NEO4J_USER, config_cls.NEO4J_PASSWORD),
    )
    return Neo4jGraphReader(driver=created_driver, owns_driver=True)


def close_graph_reader(reader: Neo4jGraphReader | Driver | Any) -> None:
    """尽量安全地关闭 reader/driver。"""

    close_method = getattr(reader, 'close', None)
    if callable(close_method):
        close_method()


def _fetch_page_with_retry(
    api_call: Callable[..., list[Any]],
    *args: Any,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_delay: float = _DEFAULT_RETRY_DELAY,
    page_description: str = "page",
    **kwargs: Any,
) -> list[Any]:
    """单页请求，失败时指数退避重试。仅重试网络/IO类瞬态错误。"""
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")

    last_exception: Exception | None = None
    delay = retry_delay

    for attempt in range(max_retries):
        try:
            return api_call(*args, **kwargs)
        except (ConnectionError, TimeoutError, OSError, InternalServerError) as e:
            last_exception = e
            if attempt < max_retries - 1:
                logger.warning(
                    f"Zep {page_description} attempt {attempt + 1} failed: {str(e)[:100]}, retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
                delay *= 2
            else:
                logger.error(f"Zep {page_description} failed after {max_retries} attempts: {str(e)}")

    assert last_exception is not None
    raise last_exception


def _is_zep_client(client: Any) -> bool:
    graph = getattr(client, 'graph', None)
    return bool(
        graph
        and getattr(getattr(graph, 'node', None), 'get_by_graph_id', None)
        and getattr(getattr(graph, 'edge', None), 'get_by_graph_id', None)
    )


def _get_neo4j_driver(client: Neo4jGraphReader | Driver | Any) -> Driver:
    if isinstance(client, Neo4jGraphReader):
        return client.driver
    if hasattr(client, 'session') and callable(getattr(client, 'session')):
        return client
    driver = getattr(client, 'driver', None)
    if driver is not None and hasattr(driver, 'session') and callable(getattr(driver, 'session')):
        return driver
    raise TypeError(
        'client must be a Zep client, Neo4j Driver, or Neo4jGraphReader'
    )


def _sanitize_entity_labels(labels: list[str], group_id: str) -> list[str]:
    scoped_internal_label = f'Entity_{group_id.replace("-", "")}' if group_id else ''
    return [
        label
        for label in labels
        if label not in {_ENTITY_LABEL, scoped_internal_label}
    ]


def _clean_node_attributes(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in properties.items()
        if key not in _NODE_RESERVED_FIELDS
    }


def _clean_edge_attributes(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in properties.items()
        if key not in _EDGE_RESERVED_FIELDS
    }


def _build_graph_node(record: Any) -> GraphNodeCompat:
    group_id = record['group_id'] or ''
    labels = _sanitize_entity_labels(list(record['labels'] or []), group_id)
    properties = dict(record['attributes'] or {})
    return GraphNodeCompat(
        uuid_=record['uuid'] or '',
        name=record['name'] or '',
        labels=labels,
        summary=record['summary'] or '',
        attributes=_clean_node_attributes(properties),
        created_at=record.get('created_at'),
        group_id=group_id,
    )


def _build_graph_edge(record: Any) -> GraphEdgeCompat:
    properties = dict(record['attributes'] or {})
    episodes = record.get('episodes') or []
    if not isinstance(episodes, list):
        episodes = [episodes]

    return GraphEdgeCompat(
        uuid_=record['uuid'] or '',
        name=record['name'] or '',
        fact=record['fact'] or '',
        source_node_uuid=record['source_node_uuid'] or '',
        target_node_uuid=record['target_node_uuid'] or '',
        attributes=_clean_edge_attributes(properties),
        created_at=record.get('created_at'),
        valid_at=record.get('valid_at'),
        invalid_at=record.get('invalid_at'),
        expired_at=record.get('expired_at'),
        episodes=[str(episode) for episode in episodes if episode is not None],
        group_id=record.get('group_id') or '',
    )


def _query_graphiti_nodes(
    driver: Driver,
    graph_id: str,
    *,
    page_size: int,
    max_items: int,
) -> list[GraphNodeCompat]:
    all_nodes: list[GraphNodeCompat] = []
    cursor: str | None = None

    while len(all_nodes) < max_items:
        remaining = max_items - len(all_nodes)
        limit = min(page_size, remaining)
        query = """
            MATCH (n:Entity)
            WHERE n.group_id = $graph_id
              AND ($uuid_cursor IS NULL OR n.uuid < $uuid_cursor)
            RETURN
                n.uuid AS uuid,
                n.name AS name,
                labels(n) AS labels,
                properties(n) AS attributes,
                n.summary AS summary,
                n.created_at AS created_at,
                n.group_id AS group_id
            ORDER BY n.uuid DESC
            LIMIT $limit
        """

        with driver.session() as session:
            records = list(
                session.run(
                    query,
                    graph_id=graph_id,
                    uuid_cursor=cursor,
                    limit=limit,
                )
            )

        if not records:
            break

        batch = [_build_graph_node(record) for record in records]
        all_nodes.extend(batch)

        if len(batch) < limit:
            break

        cursor = batch[-1].uuid_
        if not cursor:
            logger.warning(f"Graphiti node missing uuid field, stopping pagination at {len(all_nodes)} nodes")
            break

    return all_nodes


def _query_graphiti_edges(
    driver: Driver,
    graph_id: str,
    *,
    page_size: int,
) -> list[GraphEdgeCompat]:
    all_edges: list[GraphEdgeCompat] = []
    cursor: str | None = None

    while True:
        query = f"""
            MATCH (source:Entity)-[e:{_RELATES_TO_LABEL}]->(target:Entity)
            WHERE e.group_id = $graph_id
              AND ($uuid_cursor IS NULL OR e.uuid < $uuid_cursor)
            RETURN
                e.uuid AS uuid,
                e.name AS name,
                e.fact AS fact,
                source.uuid AS source_node_uuid,
                target.uuid AS target_node_uuid,
                properties(e) AS attributes,
                e.created_at AS created_at,
                e.valid_at AS valid_at,
                e.invalid_at AS invalid_at,
                e.expired_at AS expired_at,
                e.episodes AS episodes,
                e.group_id AS group_id
            ORDER BY e.uuid DESC
            LIMIT $limit
        """

        with driver.session() as session:
            records = list(
                session.run(
                    query,
                    graph_id=graph_id,
                    uuid_cursor=cursor,
                    limit=page_size,
                )
            )

        if not records:
            break

        batch = [_build_graph_edge(record) for record in records]
        all_edges.extend(batch)

        if len(batch) < page_size:
            break

        cursor = batch[-1].uuid_
        if not cursor:
            logger.warning(f"Graphiti edge missing uuid field, stopping pagination at {len(all_edges)} edges")
            break

    return all_edges


def fetch_all_nodes(
    client: Zep | Neo4jGraphReader | Driver | Any,
    graph_id: str,
    page_size: int = _DEFAULT_PAGE_SIZE,
    max_items: int = _MAX_NODES,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_delay: float = _DEFAULT_RETRY_DELAY,
) -> list[Any]:
    """获取图谱中的全部节点。

    - Zep client: 维持原先的 cursor 分页 + 重试行为
    - Neo4j/Graphiti reader: 读取 `Entity` 节点，并按 Graphiti 的 `group_id` 做隔离
    """
    if _is_zep_client(client):
        all_nodes: list[Any] = []
        cursor: str | None = None
        page_num = 0

        while True:
            kwargs: dict[str, Any] = {"limit": page_size}
            if cursor is not None:
                kwargs["uuid_cursor"] = cursor

            page_num += 1
            batch = _fetch_page_with_retry(
                client.graph.node.get_by_graph_id,
                graph_id,
                max_retries=max_retries,
                retry_delay=retry_delay,
                page_description=f"fetch nodes page {page_num} (graph={graph_id})",
                **kwargs,
            )
            if not batch:
                break

            all_nodes.extend(batch)
            if len(all_nodes) >= max_items:
                all_nodes = all_nodes[:max_items]
                logger.warning(f"Node count reached limit ({max_items}), stopping pagination for graph {graph_id}")
                break
            if len(batch) < page_size:
                break

            cursor = getattr(batch[-1], "uuid_", None) or getattr(batch[-1], "uuid", None)
            if cursor is None:
                logger.warning(f"Node missing uuid field, stopping pagination at {len(all_nodes)} nodes")
                break

        return all_nodes

    driver = _get_neo4j_driver(client)
    return _query_graphiti_nodes(driver, graph_id, page_size=page_size, max_items=max_items)


def fetch_all_edges(
    client: Zep | Neo4jGraphReader | Driver | Any,
    graph_id: str,
    page_size: int = _DEFAULT_PAGE_SIZE,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_delay: float = _DEFAULT_RETRY_DELAY,
) -> list[Any]:
    """获取图谱中的全部边。"""
    if _is_zep_client(client):
        all_edges: list[Any] = []
        cursor: str | None = None
        page_num = 0

        while True:
            kwargs: dict[str, Any] = {"limit": page_size}
            if cursor is not None:
                kwargs["uuid_cursor"] = cursor

            page_num += 1
            batch = _fetch_page_with_retry(
                client.graph.edge.get_by_graph_id,
                graph_id,
                max_retries=max_retries,
                retry_delay=retry_delay,
                page_description=f"fetch edges page {page_num} (graph={graph_id})",
                **kwargs,
            )
            if not batch:
                break

            all_edges.extend(batch)
            if len(batch) < page_size:
                break

            cursor = getattr(batch[-1], "uuid_", None) or getattr(batch[-1], "uuid", None)
            if cursor is None:
                logger.warning(f"Edge missing uuid field, stopping pagination at {len(all_edges)} edges")
                break

        return all_edges

    driver = _get_neo4j_driver(client)
    return _query_graphiti_edges(driver, graph_id, page_size=page_size)


def fetch_node_by_uuid(
    client: Zep | Neo4jGraphReader | Driver | Any,
    graph_id: str | None,
    node_uuid: str,
) -> Any | None:
    """按 uuid 获取单个节点。"""
    if _is_zep_client(client):
        try:
            return client.graph.node.get(uuid_=node_uuid)
        except Exception:
            return None

    driver = _get_neo4j_driver(client)
    query = """
        MATCH (n:Entity {uuid: $node_uuid})
        WHERE ($graph_id IS NULL OR n.group_id = $graph_id)
        RETURN
            n.uuid AS uuid,
            n.name AS name,
            labels(n) AS labels,
            properties(n) AS attributes,
            n.summary AS summary,
            n.created_at AS created_at,
            n.group_id AS group_id
        LIMIT 1
    """
    with driver.session() as session:
        record = session.run(query, graph_id=graph_id, node_uuid=node_uuid).single()
    return _build_graph_node(record) if record else None


def fetch_node_edges(
    client: Zep | Neo4jGraphReader | Driver | Any,
    graph_id: str | None,
    node_uuid: str,
) -> list[Any]:
    """获取单个节点的全部实体边。"""
    if _is_zep_client(client):
        return list(client.graph.node.get_entity_edges(node_uuid=node_uuid))

    driver = _get_neo4j_driver(client)
    query = f"""
        MATCH (source:Entity)-[e:{_RELATES_TO_LABEL}]-(target:Entity)
        WHERE ($graph_id IS NULL OR e.group_id = $graph_id)
          AND (source.uuid = $node_uuid OR target.uuid = $node_uuid)
        RETURN
            e.uuid AS uuid,
            e.name AS name,
            e.fact AS fact,
            source.uuid AS source_node_uuid,
            target.uuid AS target_node_uuid,
            properties(e) AS attributes,
            e.created_at AS created_at,
            e.valid_at AS valid_at,
            e.invalid_at AS invalid_at,
            e.expired_at AS expired_at,
            e.episodes AS episodes,
            e.group_id AS group_id
        ORDER BY e.uuid DESC
    """
    with driver.session() as session:
        records = list(session.run(query, graph_id=graph_id, node_uuid=node_uuid))
    return [_build_graph_edge(record) for record in records]
