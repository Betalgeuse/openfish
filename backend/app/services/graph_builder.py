"""
图谱构建服务
接口2：使用 NERExtractor + Neo4j 构建图谱（替换 graphiti_core）
"""

import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from ..config import Config
from ..models.task import TaskManager, TaskStatus
from ..storage.embedding_service import EmbeddingService
from ..storage.neo4j_storage import Neo4jStorage
from ..utils.llm_client import LLMClient
from ..utils.logger import get_logger

logger = get_logger('mirofish.graph_builder')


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


class GraphBuilderService:
    """
    图谱构建服务
    基于 NERExtractor + Neo4j（不依赖 graphiti_core）
    每个文本块只需一次 LLM 调用，适合本地小模型。
    """

    def __init__(self, api_key: Optional[str] = None):
        if not Config.LLM_API_KEY:
            raise ValueError("LLM_API_KEY 未配置")

        llm = LLMClient()
        embedder = EmbeddingService()

        self.storage = Neo4jStorage(
            uri=Config.NEO4J_URI,
            user=Config.NEO4J_USER,
            password=Config.NEO4J_PASSWORD,
            embedding_service=embedder,
            llm_client=llm,
        )
        self.task_manager = TaskManager()

    def __del__(self) -> None:
        try:
            self.storage.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public interface (called by graph.py build_task)
    # ------------------------------------------------------------------

    def create_graph(self, name: str) -> str:
        """初始化图谱分区，返回 graph_id。"""
        return self.storage.create_graph(name)

    def set_ontology(self, graph_id: str, ontology: Dict[str, Any]) -> None:
        """缓存本体定义供 NER 使用。"""
        self.storage.set_ontology(graph_id, ontology)

    def add_text_batches(
        self,
        graph_id: str,
        chunks: List[str],
        batch_size: int = 1,
        progress_callback: Optional[Callable] = None,
    ) -> List[str]:
        """逐块处理文本，返回 episode_id 列表。"""
        return self.storage.add_text_batch(graph_id, chunks, batch_size, progress_callback)

    def _wait_for_episodes(
        self,
        episode_uuids: List[str],
        progress_callback: Optional[Callable] = None,
        timeout: int = 600,
    ) -> None:
        """Neo4j 写入是同步的，此方法为兼容接口（无需等待）。"""
        self.storage.wait_for_processing(episode_uuids, progress_callback, timeout)

    def get_graph_data(self, graph_id: str) -> Dict[str, Any]:
        """获取完整图谱数据（节点+边，含前端所需的派生字段）。"""
        return self.storage.get_graph_data(graph_id)

    def _get_graph_info(self, graph_id: str) -> GraphInfo:
        info = self.storage.get_graph_info(graph_id)
        return GraphInfo(
            graph_id=graph_id,
            node_count=info["node_count"],
            edge_count=info["edge_count"],
            entity_types=info.get("entity_types", []),
        )

    def delete_graph(self, graph_id: str) -> None:
        """删除图谱（包含所有节点和边）。"""
        self.storage.delete_graph(graph_id)

    # ------------------------------------------------------------------
    # Legacy async build (kept for backward compat)
    # ------------------------------------------------------------------

    def build_graph_async(
        self,
        text: str,
        ontology: Dict[str, Any],
        graph_name: str = "MiroFish Graph",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        batch_size: int = 1,
    ) -> str:
        """异步构建图谱，返回任务 ID。"""
        from .text_processor import TextProcessor

        task_id = self.task_manager.create_task(
            task_type="graph_build",
            metadata={
                "graph_name": graph_name,
                "chunk_size": chunk_size,
                "text_length": len(text),
            },
        )
        thread = threading.Thread(
            target=self._build_graph_worker,
            args=(task_id, text, ontology, graph_name, chunk_size, chunk_overlap, batch_size),
            daemon=True,
        )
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
        batch_size: int,
    ) -> None:
        from .text_processor import TextProcessor

        try:
            self.task_manager.update_task(
                task_id, status=TaskStatus.PROCESSING, progress=5, message="开始构建图谱..."
            )
            graph_id = self.create_graph(graph_name)
            self.task_manager.update_task(task_id, progress=10, message=f"图谱已创建: {graph_id}")

            self.set_ontology(graph_id, ontology)
            self.task_manager.update_task(task_id, progress=15, message="本体已设置")

            chunks = TextProcessor.split_text(text, chunk_size, chunk_overlap)
            total_chunks = len(chunks)
            self.task_manager.update_task(
                task_id, progress=20, message=f"文本已分割为 {total_chunks} 个块"
            )

            episode_uuids = self.add_text_batches(
                graph_id,
                chunks,
                batch_size,
                lambda msg, prog: self.task_manager.update_task(
                    task_id, progress=20 + int(prog * 70), message=msg
                ),
            )

            graph_info = self._get_graph_info(graph_id)
            self.task_manager.complete_task(
                task_id,
                {
                    "graph_id": graph_id,
                    "graph_info": graph_info.to_dict(),
                    "chunks_processed": total_chunks,
                },
            )
        except Exception as e:
            import traceback

            self.task_manager.fail_task(task_id, f"{str(e)}\n{traceback.format_exc()}")
