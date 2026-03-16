"""
图谱构建服务
接口2：使用 Graphiti + Neo4j 构建图谱
"""

import uuid
import threading
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from ..config import Config
from ..models.task import TaskManager, TaskStatus
from ..utils.graphiti_runtime import (
    close_graphiti_client,
    create_graphiti_client,
    run_graphiti_async,
)
from ..utils.zep_paging import (
    close_graph_reader,
    create_neo4j_graph_reader,
    fetch_all_edges,
    fetch_all_nodes,
)
from .text_processor import TextProcessor


@dataclass
class GraphInfo:
    """图谱信息"""
    graph_id: str
    node_count: int
    edge_count: int
    entity_types: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "entity_types": self.entity_types,
        }


@dataclass
class GraphitiOntology:
    """Graphiti 本体缓存。"""

    entity_types: Dict[str, type[BaseModel]] = field(default_factory=dict)
    edge_types: Dict[str, type[BaseModel]] = field(default_factory=dict)
    edge_type_map: Dict[tuple[str, str], List[str]] = field(default_factory=dict)


class GraphBuilderService:
    """
    图谱构建服务
    负责调用 Graphiti + Neo4j 构建知识图谱
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        if not Config.LLM_API_KEY:
            raise ValueError("LLM_API_KEY 未配置")

        self.graph_reader = create_neo4j_graph_reader()
        self._graphiti_client = None
        self._ontology_cache: Dict[str, GraphitiOntology] = {}
        self.task_manager = TaskManager()

    def __del__(self) -> None:
        try:
            if self._graphiti_client is not None:
                close_graphiti_client(self._graphiti_client)
        except Exception:
            pass

        try:
            close_graph_reader(self.graph_reader)
        except Exception:
            pass

    def _load_graphiti_sdk(self) -> Dict[str, Any]:
        try:
            from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
            from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
            from graphiti_core.llm_client import LLMConfig, OpenAIClient
            from graphiti_core.nodes import EpisodeType
            from graphiti_core.utils.bulk_utils import RawEpisode
        except ImportError as exc:
            raise RuntimeError(
                "graphiti-core 未安装。当前默认环境因 camel-oasis / neo4j 版本冲突不会自动安装 "
                "graphiti-core；请在迁移环境中手动安装 graphiti-core 后再运行图谱构建。"
            ) from exc

        return {
            "LLMConfig": LLMConfig,
            "OpenAIClient": OpenAIClient,
            "OpenAIEmbedder": OpenAIEmbedder,
            "OpenAIEmbedderConfig": OpenAIEmbedderConfig,
            "OpenAIRerankerClient": OpenAIRerankerClient,
            "EpisodeType": EpisodeType,
            "RawEpisode": RawEpisode,
        }

    def _get_graphiti_client(self) -> Any:
        if self._graphiti_client is not None:
            return self._graphiti_client

        sdk = self._load_graphiti_sdk()
        llm_config = sdk["LLMConfig"](
            api_key=Config.LLM_API_KEY,
            model=Config.LLM_MODEL_NAME,
            small_model=Config.LLM_MODEL_NAME,
            base_url=Config.LLM_BASE_URL,
        )
        embedder_config = sdk["OpenAIEmbedderConfig"](
            api_key=Config.EMBEDDING_API_KEY,
            base_url=Config.EMBEDDING_BASE_URL,
        )

        self._graphiti_client = create_graphiti_client(
            llm_client=sdk["OpenAIClient"](config=llm_config, reasoning='medium', verbosity='medium'),
            embedder=sdk["OpenAIEmbedder"](config=embedder_config),
            cross_encoder=sdk["OpenAIRerankerClient"](config=llm_config),
        )
        return self._graphiti_client

    @staticmethod
    def _safe_attr_name(attr_name: str) -> str:
        reserved_names = {'uuid', 'name', 'group_id', 'name_embedding', 'summary', 'created_at'}
        return f"entity_{attr_name}" if attr_name.lower() in reserved_names else attr_name

    def _build_graphiti_ontology(self, ontology: Dict[str, Any]) -> GraphitiOntology:
        entity_types: Dict[str, type[BaseModel]] = {}
        edge_types: Dict[str, type[BaseModel]] = {}
        edge_type_map: Dict[tuple[str, str], List[str]] = {}

        for entity_def in ontology.get("entity_types", []):
            name = entity_def["name"]
            description = entity_def.get("description", f"A {name} entity.")
            attrs: Dict[str, Any] = {"__doc__": description}
            annotations: Dict[str, Any] = {}

            for attr_def in entity_def.get("attributes", []):
                attr_name = self._safe_attr_name(attr_def["name"])
                attr_desc = attr_def.get("description", attr_name)
                attrs[attr_name] = Field(default=None, description=attr_desc)
                annotations[attr_name] = Optional[str]

            attrs["__annotations__"] = annotations
            class_name = ''.join(word.capitalize() for word in name.split('_'))
            entity_model = type(class_name, (BaseModel,), attrs)
            entity_model.__doc__ = description
            entity_types[name] = entity_model

        for edge_def in ontology.get("edge_types", []):
            name = edge_def["name"]
            description = edge_def.get("description", f"A {name} relationship.")
            attrs = {"__doc__": description}
            annotations: Dict[str, Any] = {}

            for attr_def in edge_def.get("attributes", []):
                attr_name = self._safe_attr_name(attr_def["name"])
                attr_desc = attr_def.get("description", attr_name)
                attrs[attr_name] = Field(default=None, description=attr_desc)
                annotations[attr_name] = Optional[str]

            attrs["__annotations__"] = annotations
            class_name = ''.join(word.capitalize() for word in name.split('_'))
            edge_model = type(class_name, (BaseModel,), attrs)
            edge_model.__doc__ = description
            edge_types[name] = edge_model

            source_targets = edge_def.get("source_targets") or [{"source": "Entity", "target": "Entity"}]
            for source_target in source_targets:
                key = (
                    source_target.get("source", "Entity"),
                    source_target.get("target", "Entity"),
                )
                edge_type_map.setdefault(key, [])
                if name not in edge_type_map[key]:
                    edge_type_map[key].append(name)

        return GraphitiOntology(
            entity_types=entity_types,
            edge_types=edge_types,
            edge_type_map=edge_type_map,
        )
    
    def build_graph_async(
        self,
        text: str,
        ontology: Dict[str, Any],
        graph_name: str = "MiroFish Graph",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        batch_size: int = 3
    ) -> str:
        """
        异步构建图谱
        
        Args:
            text: 输入文本
            ontology: 本体定义（来自接口1的输出）
            graph_name: 图谱名称
            chunk_size: 文本块大小
            chunk_overlap: 块重叠大小
            batch_size: 每批发送的块数量
            
        Returns:
            任务ID
        """
        # 创建任务
        task_id = self.task_manager.create_task(
            task_type="graph_build",
            metadata={
                "graph_name": graph_name,
                "chunk_size": chunk_size,
                "text_length": len(text),
            }
        )
        
        # 在后台线程中执行构建
        thread = threading.Thread(
            target=self._build_graph_worker,
            args=(task_id, text, ontology, graph_name, chunk_size, chunk_overlap, batch_size)
        )
        thread.daemon = True
        thread.start()
        
        return task_id
    
    def _build_graph_worker(
        self,
        task_id: str,
        text: str,
        ontology: Dict[str, Any],
        graph_name: str,
        chunk_size: int,
        chunk_overlap: int,
        batch_size: int
    ):
        """图谱构建工作线程"""
        try:
            self.task_manager.update_task(
                task_id,
                status=TaskStatus.PROCESSING,
                progress=5,
                message="开始构建图谱..."
            )
            
            # 1. 创建图谱
            graph_id = self.create_graph(graph_name)
            self.task_manager.update_task(
                task_id,
                progress=10,
                message=f"图谱已创建: {graph_id}"
            )
            
            # 2. 设置本体
            self.set_ontology(graph_id, ontology)
            self.task_manager.update_task(
                task_id,
                progress=15,
                message="本体已设置"
            )
            
            # 3. 文本分块
            chunks = TextProcessor.split_text(text, chunk_size, chunk_overlap)
            total_chunks = len(chunks)
            self.task_manager.update_task(
                task_id,
                progress=20,
                message=f"文本已分割为 {total_chunks} 个块"
            )
            
            # 4. 分批发送数据
            episode_uuids = self.add_text_batches(
                graph_id, chunks, batch_size,
                lambda msg, prog: self.task_manager.update_task(
                    task_id,
                    progress=20 + int(prog * 0.4),  # 20-60%
                    message=msg
                )
            )
            
            # 5. Graphiti add_episode_bulk 已同步完成，此处保留进度桥接
            self.task_manager.update_task(
                task_id,
                progress=60,
                message="等待 Graphiti 写入完成..."
            )
            
            self._wait_for_episodes(
                episode_uuids,
                lambda msg, prog: self.task_manager.update_task(
                    task_id,
                    progress=60 + int(prog * 0.3),  # 60-90%
                    message=msg
                )
            )
            
            # 6. 获取图谱信息
            self.task_manager.update_task(
                task_id,
                progress=90,
                message="获取图谱信息..."
            )
            
            graph_info = self._get_graph_info(graph_id)
            
            # 完成
            self.task_manager.complete_task(task_id, {
                "graph_id": graph_id,
                "graph_info": graph_info.to_dict(),
                "chunks_processed": total_chunks,
            })
            
        except Exception as e:
            import traceback
            error_msg = f"{str(e)}\n{traceback.format_exc()}"
            self.task_manager.fail_task(task_id, error_msg)
    
    def create_graph(self, name: str) -> str:
        """初始化 Graphiti/Neo4j 图谱分区（公开方法）。"""
        graph_id = f"mirofish_{uuid.uuid4().hex[:16]}"
        run_graphiti_async(lambda: self._get_graphiti_client().build_indices_and_constraints())
        return graph_id
    
    def set_ontology(self, graph_id: str, ontology: Dict[str, Any]):
        """缓存 Graphiti 所需的动态本体模型。"""
        self._ontology_cache[graph_id] = self._build_graphiti_ontology(ontology)
    
    def add_text_batches(
        self,
        graph_id: str,
        chunks: List[str],
        batch_size: int = 3,
        progress_callback: Optional[Callable] = None
    ) -> List[str]:
        """分批添加文本到图谱，返回所有 episode 的 uuid 列表。"""
        sdk = self._load_graphiti_sdk()
        schema = self._ontology_cache.get(graph_id, GraphitiOntology())
        graphiti = self._get_graphiti_client()
        episode_uuids = []
        total_chunks = len(chunks)
        
        for i in range(0, total_chunks, batch_size):
            batch_chunks = chunks[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (total_chunks + batch_size - 1) // batch_size
            
            if progress_callback:
                progress = (i + len(batch_chunks)) / total_chunks
                progress_callback(
                    f"发送第 {batch_num}/{total_batches} 批数据 ({len(batch_chunks)} 块)...",
                    progress
                )
            
            reference_time = datetime.now(timezone.utc)
            episodes = [
                sdk["RawEpisode"](
                    name=f"{graph_id}_chunk_{i + offset + 1}",
                    content=chunk,
                    source_description="MiroFish text chunk",
                    source=sdk["EpisodeType"].text,
                    reference_time=reference_time,
                )
                for offset, chunk in enumerate(batch_chunks)
            ]
            
            try:
                batch_result = run_graphiti_async(
                    lambda episodes=episodes: graphiti.add_episode_bulk(
                        bulk_episodes=episodes,
                        group_id=graph_id,
                        entity_types=schema.entity_types or None,
                        edge_types=schema.edge_types or None,
                        edge_type_map=schema.edge_type_map or None,
                    )
                )
                
                for episode in getattr(batch_result, "episodes", []) or []:
                    ep_uuid = getattr(episode, 'uuid_', None) or getattr(episode, 'uuid', None)
                    if ep_uuid:
                        episode_uuids.append(ep_uuid)
                
            except Exception as e:
                if progress_callback:
                    progress_callback(f"批次 {batch_num} 发送失败: {str(e)}", 0)
                raise
        
        return episode_uuids
    
    def _wait_for_episodes(
        self,
        episode_uuids: List[str],
        progress_callback: Optional[Callable] = None,
        timeout: int = 600
    ):
        """Graphiti add_episode(_bulk) 为同步等待结果，无需额外轮询。"""
        if progress_callback:
            if not episode_uuids:
                progress_callback("无需等待（没有 episode）", 1.0)
            else:
                progress_callback(
                    f"Graphiti 写入已完成，无需轮询 ({len(episode_uuids)} 个 episode)",
                    1.0
                )
    
    def _get_graph_info(self, graph_id: str) -> GraphInfo:
        """获取图谱信息"""
        # 获取节点（分页）
        nodes = fetch_all_nodes(self.graph_reader, graph_id)

        # 获取边（分页）
        edges = fetch_all_edges(self.graph_reader, graph_id)

        # 统计实体类型
        entity_types = set()
        for node in nodes:
            if node.labels:
                for label in node.labels:
                    if label not in ["Entity", "Node"]:
                        entity_types.add(label)

        return GraphInfo(
            graph_id=graph_id,
            node_count=len(nodes),
            edge_count=len(edges),
            entity_types=list(entity_types)
        )
    
    def get_graph_data(self, graph_id: str) -> Dict[str, Any]:
        """
        获取完整图谱数据（包含详细信息）
        
        Args:
            graph_id: 图谱ID
            
        Returns:
            包含nodes和edges的字典，包括时间信息、属性等详细数据
        """
        nodes = fetch_all_nodes(self.graph_reader, graph_id)
        edges = fetch_all_edges(self.graph_reader, graph_id)

        # 创建节点映射用于获取节点名称
        node_map = {}
        for node in nodes:
            node_map[node.uuid_] = node.name or ""
        
        nodes_data = []
        for node in nodes:
            # 获取创建时间
            created_at = getattr(node, 'created_at', None)
            if created_at:
                created_at = str(created_at)
            
            nodes_data.append({
                "uuid": node.uuid_,
                "name": node.name,
                "labels": node.labels or [],
                "summary": node.summary or "",
                "attributes": node.attributes or {},
                "created_at": created_at,
            })
        
        edges_data = []
        for edge in edges:
            # 获取时间信息
            created_at = getattr(edge, 'created_at', None)
            valid_at = getattr(edge, 'valid_at', None)
            invalid_at = getattr(edge, 'invalid_at', None)
            expired_at = getattr(edge, 'expired_at', None)
            
            # 获取 episodes
            episodes = getattr(edge, 'episodes', None) or getattr(edge, 'episode_ids', None)
            if episodes and not isinstance(episodes, list):
                episodes = [str(episodes)]
            elif episodes:
                episodes = [str(e) for e in episodes]
            
            # 获取 fact_type
            fact_type = getattr(edge, 'fact_type', None) or edge.name or ""
            
            edges_data.append({
                "uuid": edge.uuid_,
                "name": edge.name or "",
                "fact": edge.fact or "",
                "fact_type": fact_type,
                "source_node_uuid": edge.source_node_uuid,
                "target_node_uuid": edge.target_node_uuid,
                "source_node_name": node_map.get(edge.source_node_uuid, ""),
                "target_node_name": node_map.get(edge.target_node_uuid, ""),
                "attributes": edge.attributes or {},
                "created_at": str(created_at) if created_at else None,
                "valid_at": str(valid_at) if valid_at else None,
                "invalid_at": str(invalid_at) if invalid_at else None,
                "expired_at": str(expired_at) if expired_at else None,
                "episodes": episodes or [],
            })
        
        return {
            "graph_id": graph_id,
            "nodes": nodes_data,
            "edges": edges_data,
            "node_count": len(nodes_data),
            "edge_count": len(edges_data),
        }
    
    def delete_graph(self, graph_id: str):
        """删除图谱"""
        self._ontology_cache.pop(graph_id, None)
        with self.graph_reader.driver.session() as session:
            session.run(
                """
                MATCH (n)
                WHERE n.group_id = $graph_id
                DETACH DELETE n
                """,
                graph_id=graph_id,
            ).consume()
