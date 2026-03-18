"""
Neo4jStorage — stores NER-extracted graph data directly to Neo4j.
Replaces graphiti_core (which required 10+ LLM calls per chunk and
was unstable with local thinking models).

Schema is compatible with zep_paging.py readers:
  - Nodes: (:Entity) with uuid, name, group_id, summary, created_at
  - Edges: [:RELATES_TO] with uuid, name, fact, group_id, created_at
"""

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from neo4j import GraphDatabase, Driver
from neo4j.exceptions import SessionExpired, ServiceUnavailable, TransientError

from .graph_storage import GraphStorage

logger = logging.getLogger('mirofish.neo4j_storage')


class Neo4jStorage(GraphStorage):
    """Neo4j-backed graph storage using NER extraction (no graphiti dependency)."""

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        embedding_service=None,
        llm_client=None,
    ):
        self.driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
        self.embedding_service = embedding_service

        if llm_client is None:
            from ..utils.llm_client import LLMClient
            llm_client = LLMClient()

        from .ner_extractor import NERExtractor
        self.ner = NERExtractor(llm_client=llm_client)

        self._ontology_cache: Dict[str, Dict] = {}
        self._ensure_schema()

    def close(self) -> None:
        self.driver.close()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _ensure_schema(self) -> None:
        stmts = [
            "CREATE CONSTRAINT entity_uuid IF NOT EXISTS FOR (n:Entity) REQUIRE n.uuid IS UNIQUE",
            "CREATE INDEX entity_group_id IF NOT EXISTS FOR (n:Entity) ON (n.group_id)",
            "CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)",
        ]
        with self.driver.session() as session:
            for stmt in stmts:
                try:
                    session.run(stmt)
                except Exception as e:
                    logger.debug(f"Schema init (may already exist): {e}")

    # ------------------------------------------------------------------
    # Retry helper
    # ------------------------------------------------------------------

    def _call_with_retry(self, fn: Callable, *args, max_retries: int = 3, **kwargs):
        for attempt in range(max_retries):
            try:
                return fn(*args, **kwargs)
            except (TransientError, ServiceUnavailable, SessionExpired) as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise

    # ------------------------------------------------------------------
    # Graph lifecycle
    # ------------------------------------------------------------------

    def create_graph(self, name: str, description: str = "") -> str:
        graph_id = f"mirofish_{uuid.uuid4().hex[:16]}"
        logger.info(f"Graph created: {graph_id} ({name})")
        return graph_id

    def delete_graph(self, graph_id: str) -> None:
        self._ontology_cache.pop(graph_id, None)
        with self.driver.session() as session:
            session.run(
                "MATCH (n:Entity) WHERE n.group_id = $gid DETACH DELETE n",
                gid=graph_id,
            )

    def set_ontology(self, graph_id: str, ontology: Dict[str, Any]) -> None:
        self._ontology_cache[graph_id] = ontology

    def get_ontology(self, graph_id: str) -> Dict[str, Any]:
        return self._ontology_cache.get(graph_id, {})

    # ------------------------------------------------------------------
    # Data ingestion
    # ------------------------------------------------------------------

    def add_text(self, graph_id: str, text: str) -> str:
        ontology = self._ontology_cache.get(graph_id, {})
        extracted = self.ner.extract(text, ontology)
        episode_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        entities: List[Dict] = extracted.get("entities", [])
        relations: List[Dict] = extracted.get("relations", [])

        logger.info(
            f"[{graph_id}] NER extracted {len(entities)} entities, "
            f"{len(relations)} relations from chunk"
        )

        # Embed entity names + relation facts (optional)
        all_texts = [e["name"] for e in entities] + [r["fact"] for r in relations]
        embeddings: Dict[str, List[float]] = {}
        if self.embedding_service and all_texts:
            try:
                vecs = self.embedding_service.embed_batch(all_texts)
                for t, v in zip(all_texts, vecs):
                    embeddings[t] = v
            except Exception as e:
                logger.warning(f"Embedding skipped (will continue without): {e}")

        # Write entity nodes (MERGE by name+group_id to deduplicate)
        node_uuids: Dict[str, str] = {}  # lower_name -> uuid
        with self.driver.session() as session:
            for ent in entities:
                name = ent["name"]
                ent_type = ent.get("type", "Entity") or "Entity"
                node_id = str(uuid.uuid4())

                result = session.run(
                    """
                    MERGE (n:Entity {name: $name, group_id: $gid})
                    ON CREATE SET
                        n.uuid       = $uuid,
                        n.summary    = $summary,
                        n.created_at = $created_at,
                        n.episode_id = $episode_id
                    ON MATCH SET
                        n.episode_id = $episode_id
                    RETURN n.uuid AS uuid
                    """,
                    name=name,
                    gid=graph_id,
                    uuid=node_id,
                    summary=f"{name} ({ent_type})",
                    created_at=now,
                    episode_id=episode_id,
                ).single()

                actual_uuid = result["uuid"] if result else node_id
                node_uuids[name.lower()] = actual_uuid

                # Add entity-type label (best-effort)
                if ent_type and ent_type != "Entity":
                    safe_label = ent_type.replace(" ", "_").replace("-", "_")
                    try:
                        session.run(
                            f"MATCH (n:Entity {{uuid: $uuid}}) SET n:{safe_label}",
                            uuid=actual_uuid,
                        )
                    except Exception:
                        pass

        # Write relation edges
        with self.driver.session() as session:
            for rel in relations:
                src_name = rel["source"]
                tgt_name = rel["target"]
                src_uuid = node_uuids.get(src_name.lower())
                tgt_uuid = node_uuids.get(tgt_name.lower())
                if not src_uuid or not tgt_uuid:
                    continue

                rel_type = str(rel.get("type", "RELATES_TO")).upper().replace(" ", "_")
                fact = rel.get("fact", f"{src_name} {rel_type} {tgt_name}")
                edge_id = str(uuid.uuid4())

                session.run(
                    """
                    MATCH (src:Entity {uuid: $src_uuid})
                    MATCH (tgt:Entity {uuid: $tgt_uuid})
                    CREATE (src)-[e:RELATES_TO {
                        uuid:       $uuid,
                        name:       $name,
                        fact:       $fact,
                        group_id:   $gid,
                        created_at: $created_at,
                        episode_id: $episode_id
                    }]->(tgt)
                    """,
                    src_uuid=src_uuid,
                    tgt_uuid=tgt_uuid,
                    uuid=edge_id,
                    name=rel_type,
                    fact=fact,
                    gid=graph_id,
                    created_at=now,
                    episode_id=episode_id,
                )

        return episode_id

    def add_text_batch(
        self,
        graph_id: str,
        chunks: List[str],
        batch_size: int = 1,
        progress_callback: Optional[Callable] = None,
    ) -> List[str]:
        episode_ids: List[str] = []
        total = len(chunks)
        for i, chunk in enumerate(chunks):
            if progress_callback:
                progress_callback(
                    f"处理第 {i + 1}/{total} 个文本块...",
                    (i + 1) / total,
                )
            try:
                ep_id = self.add_text(graph_id, chunk)
                episode_ids.append(ep_id)
            except Exception as e:
                logger.error(f"Chunk {i + 1}/{total} failed: {e}", exc_info=True)
        return episode_ids

    def wait_for_processing(
        self,
        episode_ids: List[str],
        progress_callback: Optional[Callable] = None,
        timeout: int = 600,
    ) -> None:
        # Neo4j writes are synchronous — nothing to wait for
        if progress_callback:
            progress_callback("Neo4j 写入已同步完成", 1.0)

    # ------------------------------------------------------------------
    # Read nodes
    # ------------------------------------------------------------------

    def get_all_nodes(self, graph_id: str, limit: int = 2000) -> List[Dict[str, Any]]:
        with self.driver.session() as session:
            records = list(
                session.run(
                    "MATCH (n:Entity) WHERE n.group_id = $gid RETURN n LIMIT $limit",
                    gid=graph_id,
                    limit=limit,
                )
            )
        return [self._node_to_dict(r["n"]) for r in records]

    def get_node(self, uuid: str) -> Optional[Dict[str, Any]]:
        with self.driver.session() as session:
            record = session.run(
                "MATCH (n:Entity {uuid: $uuid}) RETURN n LIMIT 1", uuid=uuid
            ).single()
        return self._node_to_dict(record["n"]) if record else None

    def get_node_edges(self, node_uuid: str) -> List[Dict[str, Any]]:
        with self.driver.session() as session:
            records = list(
                session.run(
                    """
                    MATCH (src:Entity)-[e:RELATES_TO]-(tgt:Entity)
                    WHERE src.uuid = $uuid OR tgt.uuid = $uuid
                    RETURN e, src.uuid AS src_uuid, tgt.uuid AS tgt_uuid
                    """,
                    uuid=node_uuid,
                )
            )
        return [self._edge_to_dict(r["e"], r["src_uuid"], r["tgt_uuid"]) for r in records]

    def get_nodes_by_label(self, graph_id: str, label: str) -> List[Dict[str, Any]]:
        safe_label = label.replace(" ", "_").replace("-", "_")
        with self.driver.session() as session:
            records = list(
                session.run(
                    f"MATCH (n:Entity:{safe_label}) WHERE n.group_id = $gid RETURN n",
                    gid=graph_id,
                )
            )
        return [self._node_to_dict(r["n"]) for r in records]

    # ------------------------------------------------------------------
    # Read edges
    # ------------------------------------------------------------------

    def get_all_edges(self, graph_id: str) -> List[Dict[str, Any]]:
        with self.driver.session() as session:
            records = list(
                session.run(
                    """
                    MATCH (src:Entity)-[e:RELATES_TO]->(tgt:Entity)
                    WHERE e.group_id = $gid
                    RETURN e, src.uuid AS src_uuid, tgt.uuid AS tgt_uuid
                    """,
                    gid=graph_id,
                )
            )
        return [self._edge_to_dict(r["e"], r["src_uuid"], r["tgt_uuid"]) for r in records]

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        graph_id: str,
        query: str,
        limit: int = 10,
        scope: str = "edges",
    ) -> Dict[str, Any]:
        q = query.lower()
        results: Dict[str, Any] = {"edges": [], "nodes": []}

        if scope in ("nodes", "both"):
            with self.driver.session() as session:
                records = list(
                    session.run(
                        """
                        MATCH (n:Entity) WHERE n.group_id = $gid
                        AND (toLower(n.name) CONTAINS $q OR toLower(coalesce(n.summary,'')) CONTAINS $q)
                        RETURN n LIMIT $limit
                        """,
                        gid=graph_id,
                        q=q,
                        limit=limit,
                    )
                )
            results["nodes"] = [self._node_to_dict(r["n"]) for r in records]

        if scope in ("edges", "both"):
            with self.driver.session() as session:
                records = list(
                    session.run(
                        """
                        MATCH (src:Entity)-[e:RELATES_TO]->(tgt:Entity)
                        WHERE e.group_id = $gid
                        AND (toLower(coalesce(e.fact,'')) CONTAINS $q
                             OR toLower(coalesce(e.name,'')) CONTAINS $q)
                        RETURN e, src.uuid AS src_uuid, tgt.uuid AS tgt_uuid
                        LIMIT $limit
                        """,
                        gid=graph_id,
                        q=q,
                        limit=limit,
                    )
                )
            results["edges"] = [
                self._edge_to_dict(r["e"], r["src_uuid"], r["tgt_uuid"]) for r in records
            ]

        return results

    # ------------------------------------------------------------------
    # Graph info / data
    # ------------------------------------------------------------------

    def get_graph_info(self, graph_id: str) -> Dict[str, Any]:
        with self.driver.session() as session:
            node_count = session.run(
                "MATCH (n:Entity) WHERE n.group_id = $gid RETURN count(n) AS c",
                gid=graph_id,
            ).single()["c"]
            edge_count = session.run(
                "MATCH ()-[e:RELATES_TO]->() WHERE e.group_id = $gid RETURN count(e) AS c",
                gid=graph_id,
            ).single()["c"]
            label_records = list(
                session.run(
                    """
                    MATCH (n:Entity) WHERE n.group_id = $gid
                    UNWIND labels(n) AS lbl
                    WITH lbl WHERE lbl <> 'Entity'
                    RETURN DISTINCT lbl
                    """,
                    gid=graph_id,
                )
            )
        entity_types = [r["lbl"] for r in label_records]
        return {
            "graph_id": graph_id,
            "node_count": node_count,
            "edge_count": edge_count,
            "entity_types": entity_types,
        }

    def get_graph_data(self, graph_id: str) -> Dict[str, Any]:
        nodes = self.get_all_nodes(graph_id)
        edges = self.get_all_edges(graph_id)

        node_map = {n["uuid"]: n.get("name", "") for n in nodes}
        for e in edges:
            e["source_node_name"] = node_map.get(e.get("source_node_uuid", ""), "")
            e["target_node_name"] = node_map.get(e.get("target_node_uuid", ""), "")
            e.setdefault("fact_type", e.get("name", ""))

        return {
            "graph_id": graph_id,
            "nodes": nodes,
            "edges": edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
        }

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def _node_to_dict(self, node) -> Dict[str, Any]:
        props = dict(node)
        _internal = {
            "uuid", "name", "group_id", "name_embedding",
            "summary", "created_at", "labels", "episode_id",
        }
        attrs = {k: v for k, v in props.items() if k not in _internal}
        labels = [lbl for lbl in node.labels if lbl != "Entity"]
        return {
            "uuid": props.get("uuid", ""),
            "name": props.get("name", ""),
            "labels": labels,
            "summary": props.get("summary", ""),
            "attributes": attrs,
            "created_at": str(props["created_at"]) if props.get("created_at") else None,
            "group_id": props.get("group_id", ""),
        }

    def _edge_to_dict(self, edge, src_uuid: str, tgt_uuid: str) -> Dict[str, Any]:
        props = dict(edge)
        _internal = {
            "uuid", "name", "fact", "group_id", "fact_embedding",
            "created_at", "source_node_uuid", "target_node_uuid", "episode_id",
        }
        attrs = {k: v for k, v in props.items() if k not in _internal}
        ep_id = props.get("episode_id", "")
        return {
            "uuid": props.get("uuid", ""),
            "name": props.get("name", ""),
            "fact": props.get("fact", ""),
            "fact_type": props.get("name", ""),
            "source_node_uuid": src_uuid,
            "target_node_uuid": tgt_uuid,
            "attributes": attrs,
            "created_at": str(props["created_at"]) if props.get("created_at") else None,
            "valid_at": None,
            "invalid_at": None,
            "expired_at": None,
            "episodes": [ep_id] if ep_id else [],
        }
