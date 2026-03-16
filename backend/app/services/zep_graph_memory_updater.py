"""
图谱记忆更新服务（兼容旧 Zep 命名）。
将模拟中的 Agent 活动动态写入 Graphiti + Neo4j episodes。
"""

import time
import threading
import uuid
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from datetime import datetime, timezone
from queue import Queue, Empty

from ..config import Config
from ..utils.graphiti_runtime import (
    close_graphiti_client,
    create_graphiti_client,
    run_graphiti_async,
)
from ..utils.logger import get_logger

logger = get_logger('mirofish.zep_graph_memory_updater')


@dataclass
class AgentActivity:
    """Agent活动记录"""
    platform: str           # twitter / reddit
    agent_id: int
    agent_name: str
    action_type: str        # CREATE_POST, LIKE_POST, etc.
    action_args: Dict[str, Any]
    round_num: int
    timestamp: str
    
    def to_episode_text(self) -> str:
        """
        将活动转换为可以写入图谱 episode 的文本描述
        
        采用自然语言描述格式，让 Graphiti 能够从中提取实体和关系
        不添加模拟相关的前缀，避免误导图谱更新
        """
        # 根据不同的动作类型生成不同的描述
        action_descriptions = {
            "CREATE_POST": self._describe_create_post,
            "LIKE_POST": self._describe_like_post,
            "DISLIKE_POST": self._describe_dislike_post,
            "REPOST": self._describe_repost,
            "QUOTE_POST": self._describe_quote_post,
            "FOLLOW": self._describe_follow,
            "CREATE_COMMENT": self._describe_create_comment,
            "LIKE_COMMENT": self._describe_like_comment,
            "DISLIKE_COMMENT": self._describe_dislike_comment,
            "SEARCH_POSTS": self._describe_search,
            "SEARCH_USER": self._describe_search_user,
            "MUTE": self._describe_mute,
        }
        
        describe_func = action_descriptions.get(self.action_type, self._describe_generic)
        description = describe_func()
        
        # 直接返回 "agent名称: 活动描述" 格式，不添加模拟前缀
        return f"{self.agent_name}: {description}"
    
    def _describe_create_post(self) -> str:
        content = self.action_args.get("content", "")
        if content:
            return f"发布了一条帖子：「{content}」"
        return "发布了一条帖子"
    
    def _describe_like_post(self) -> str:
        """点赞帖子 - 包含帖子原文和作者信息"""
        post_content = self.action_args.get("post_content", "")
        post_author = self.action_args.get("post_author_name", "")
        
        if post_content and post_author:
            return f"点赞了{post_author}的帖子：「{post_content}」"
        elif post_content:
            return f"点赞了一条帖子：「{post_content}」"
        elif post_author:
            return f"点赞了{post_author}的一条帖子"
        return "点赞了一条帖子"
    
    def _describe_dislike_post(self) -> str:
        """踩帖子 - 包含帖子原文和作者信息"""
        post_content = self.action_args.get("post_content", "")
        post_author = self.action_args.get("post_author_name", "")
        
        if post_content and post_author:
            return f"踩了{post_author}的帖子：「{post_content}」"
        elif post_content:
            return f"踩了一条帖子：「{post_content}」"
        elif post_author:
            return f"踩了{post_author}的一条帖子"
        return "踩了一条帖子"
    
    def _describe_repost(self) -> str:
        """转发帖子 - 包含原帖内容和作者信息"""
        original_content = self.action_args.get("original_content", "")
        original_author = self.action_args.get("original_author_name", "")
        
        if original_content and original_author:
            return f"转发了{original_author}的帖子：「{original_content}」"
        elif original_content:
            return f"转发了一条帖子：「{original_content}」"
        elif original_author:
            return f"转发了{original_author}的一条帖子"
        return "转发了一条帖子"
    
    def _describe_quote_post(self) -> str:
        """引用帖子 - 包含原帖内容、作者信息和引用评论"""
        original_content = self.action_args.get("original_content", "")
        original_author = self.action_args.get("original_author_name", "")
        quote_content = self.action_args.get("quote_content", "") or self.action_args.get("content", "")
        
        base = ""
        if original_content and original_author:
            base = f"引用了{original_author}的帖子「{original_content}」"
        elif original_content:
            base = f"引用了一条帖子「{original_content}」"
        elif original_author:
            base = f"引用了{original_author}的一条帖子"
        else:
            base = "引用了一条帖子"
        
        if quote_content:
            base += f"，并评论道：「{quote_content}」"
        return base
    
    def _describe_follow(self) -> str:
        """关注用户 - 包含被关注用户的名称"""
        target_user_name = self.action_args.get("target_user_name", "")
        
        if target_user_name:
            return f"关注了用户「{target_user_name}」"
        return "关注了一个用户"
    
    def _describe_create_comment(self) -> str:
        """发表评论 - 包含评论内容和所评论的帖子信息"""
        content = self.action_args.get("content", "")
        post_content = self.action_args.get("post_content", "")
        post_author = self.action_args.get("post_author_name", "")
        
        if content:
            if post_content and post_author:
                return f"在{post_author}的帖子「{post_content}」下评论道：「{content}」"
            elif post_content:
                return f"在帖子「{post_content}」下评论道：「{content}」"
            elif post_author:
                return f"在{post_author}的帖子下评论道：「{content}」"
            return f"评论道：「{content}」"
        return "发表了评论"
    
    def _describe_like_comment(self) -> str:
        """点赞评论 - 包含评论内容和作者信息"""
        comment_content = self.action_args.get("comment_content", "")
        comment_author = self.action_args.get("comment_author_name", "")
        
        if comment_content and comment_author:
            return f"点赞了{comment_author}的评论：「{comment_content}」"
        elif comment_content:
            return f"点赞了一条评论：「{comment_content}」"
        elif comment_author:
            return f"点赞了{comment_author}的一条评论"
        return "点赞了一条评论"
    
    def _describe_dislike_comment(self) -> str:
        """踩评论 - 包含评论内容和作者信息"""
        comment_content = self.action_args.get("comment_content", "")
        comment_author = self.action_args.get("comment_author_name", "")
        
        if comment_content and comment_author:
            return f"踩了{comment_author}的评论：「{comment_content}」"
        elif comment_content:
            return f"踩了一条评论：「{comment_content}」"
        elif comment_author:
            return f"踩了{comment_author}的一条评论"
        return "踩了一条评论"
    
    def _describe_search(self) -> str:
        """搜索帖子 - 包含搜索关键词"""
        query = self.action_args.get("query", "") or self.action_args.get("keyword", "")
        return f"搜索了「{query}」" if query else "进行了搜索"
    
    def _describe_search_user(self) -> str:
        """搜索用户 - 包含搜索关键词"""
        query = self.action_args.get("query", "") or self.action_args.get("username", "")
        return f"搜索了用户「{query}」" if query else "搜索了用户"
    
    def _describe_mute(self) -> str:
        """屏蔽用户 - 包含被屏蔽用户的名称"""
        target_user_name = self.action_args.get("target_user_name", "")
        
        if target_user_name:
            return f"屏蔽了用户「{target_user_name}」"
        return "屏蔽了一个用户"
    
    def _describe_generic(self) -> str:
        # 对于未知的动作类型，生成通用描述
        return f"执行了{self.action_type}操作"


class ZepGraphMemoryUpdater:
    """
    图谱记忆更新器（兼容旧 Zep 命名）。

    监控模拟 actions 日志，将新的 agent 活动实时写入 Graphiti + Neo4j。
    按平台分组，每累积 BATCH_SIZE 条活动后批量写入 episode。
    """

    BATCH_SIZE = 5

    PLATFORM_DISPLAY_NAMES = {
        'twitter': '世界1',
        'reddit': '世界2',
    }

    SEND_INTERVAL = 0.5

    MAX_RETRIES = 3
    RETRY_DELAY = 2  # 秒

    def __init__(self, graph_id: str, api_key: Optional[str] = None):
        """
        初始化更新器。

        Args:
            graph_id: 图谱分区 ID（group_id）
            api_key: 兼容保留参数；如传入则作为 LLM API Key 覆盖 Config.LLM_API_KEY
        """
        self.graph_id = graph_id
        self.api_key = api_key or Config.LLM_API_KEY
        self.base_url = Config.LLM_BASE_URL
        self.model_name = Config.LLM_MODEL_NAME

        if not self.api_key:
            raise ValueError("LLM_API_KEY未配置")

        self._graphiti_client = None
        self._sdk: Optional[Dict[str, Any]] = None

        self._activity_queue: Queue = Queue()

        self._platform_buffers: Dict[str, List[AgentActivity]] = {
            'twitter': [],
            'reddit': [],
        }
        self._buffer_lock = threading.Lock()

        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

        self._total_activities = 0
        self._total_sent = 0
        self._total_items_sent = 0
        self._failed_count = 0
        self._skipped_count = 0

        # 提前校验 Graphiti 运行时，确保调用方能在启用阶段拿到明确失败，
        # 而不是等到后台线程首次消费活动时才延迟报错。
        self._get_graphiti_client()

        logger.info(
            f"ZepGraphMemoryUpdater 初始化完成（Graphiti 后端）: "
            f"graph_id={graph_id}, batch_size={self.BATCH_SIZE}"
        )

    def __del__(self) -> None:
        try:
            self._close_graphiti_client()
        except Exception:
            pass

    def _load_graphiti_sdk(self) -> Dict[str, Any]:
        if self._sdk is not None:
            return self._sdk

        try:
            from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
            from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
            from graphiti_core.llm_client import LLMConfig, OpenAIClient
            from graphiti_core.nodes import EpisodeType
            from graphiti_core.utils.bulk_utils import RawEpisode
        except ImportError as exc:
            raise RuntimeError(
                "graphiti-core 未安装。当前默认环境因 camel-oasis / neo4j 版本冲突不会自动安装 "
                "graphiti-core；请在迁移环境中手动安装 graphiti-core 后再启用运行时图谱记忆更新。"
            ) from exc

        self._sdk = {
            "LLMConfig": LLMConfig,
            "OpenAIClient": OpenAIClient,
            "OpenAIEmbedder": OpenAIEmbedder,
            "OpenAIEmbedderConfig": OpenAIEmbedderConfig,
            "OpenAIRerankerClient": OpenAIRerankerClient,
            "EpisodeType": EpisodeType,
            "RawEpisode": RawEpisode,
        }
        return self._sdk

    def _get_graphiti_client(self) -> Any:
        if self._graphiti_client is not None:
            return self._graphiti_client

        sdk = self._load_graphiti_sdk()
        llm_config = sdk["LLMConfig"](
            api_key=self.api_key,
            model=self.model_name,
            small_model=self.model_name,
            base_url=self.base_url,
        )
        embedder_config = sdk["OpenAIEmbedderConfig"](
            api_key=self.api_key,
            base_url=self.base_url,
        )

        self._graphiti_client = create_graphiti_client(
            llm_client=sdk["OpenAIClient"](config=llm_config, reasoning='medium', verbosity='medium'),
            embedder=sdk["OpenAIEmbedder"](config=embedder_config),
            cross_encoder=sdk["OpenAIRerankerClient"](config=llm_config),
        )
        return self._graphiti_client

    def _close_graphiti_client(self) -> None:
        if self._graphiti_client is None:
            return

        close_graphiti_client(self._graphiti_client)
        self._graphiti_client = None

    def _get_platform_display_name(self, platform: str) -> str:
        """获取平台的显示名称"""
        return self.PLATFORM_DISPLAY_NAMES.get(platform.lower(), platform)

    @staticmethod
    def _parse_reference_time(timestamp: Optional[str]) -> datetime:
        if not timestamp:
            return datetime.now(timezone.utc)

        try:
            parsed = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        except ValueError:
            return datetime.now(timezone.utc)

        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed

    def _build_raw_episode(self, activity: AgentActivity, index: int, sdk: Dict[str, Any]) -> Any:
        platform = activity.platform.lower() if activity.platform else 'unknown'
        return sdk["RawEpisode"](
            name=(
                f"{self.graph_id}_{platform}_round_{activity.round_num}_"
                f"agent_{activity.agent_id}_{index}_{uuid.uuid4().hex[:8]}"
            ),
            content=activity.to_episode_text(),
            source_description=f"MiroFish simulation activity ({platform})",
            source=sdk["EpisodeType"].text,
            reference_time=self._parse_reference_time(activity.timestamp),
        )

    def start(self):
        """启动后台工作线程"""
        if self._running:
            return

        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name=f"ZepMemoryUpdater-{self.graph_id[:8]}"
        )
        self._worker_thread.start()
        logger.info(f"ZepGraphMemoryUpdater 已启动（Graphiti 后端）: graph_id={self.graph_id}")

    def stop(self):
        """停止后台工作线程"""
        self._running = False

        self._flush_remaining()

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=10)

        self._close_graphiti_client()

        logger.info(
            f"ZepGraphMemoryUpdater 已停止: graph_id={self.graph_id}, "
            f"total_activities={self._total_activities}, "
            f"batches_sent={self._total_sent}, "
            f"items_sent={self._total_items_sent}, "
            f"failed={self._failed_count}, "
            f"skipped={self._skipped_count}"
        )

    def add_activity(self, activity: AgentActivity):
        """
        添加一个 agent 活动到队列。

        所有有意义的行为都会被添加到队列，随后按批次写入 Graphiti episode。
        """
        if activity.action_type == "DO_NOTHING":
            self._skipped_count += 1
            return

        self._activity_queue.put(activity)
        self._total_activities += 1
        logger.debug(f"添加活动到图谱队列: {activity.agent_name} - {activity.action_type}")

    def add_activity_from_dict(self, data: Dict[str, Any], platform: str):
        """
        从字典数据添加活动。

        Args:
            data: 从 actions.jsonl 解析的字典数据
            platform: 平台名称 (twitter/reddit)
        """
        if "event_type" in data:
            return

        activity = AgentActivity(
            platform=platform,
            agent_id=data.get("agent_id", 0),
            agent_name=data.get("agent_name", ""),
            action_type=data.get("action_type", ""),
            action_args=data.get("action_args", {}),
            round_num=data.get("round", 0),
            timestamp=data.get("timestamp", datetime.now().isoformat()),
        )

        self.add_activity(activity)

    def _worker_loop(self):
        """后台工作循环 - 按平台批量写入 Graphiti episodes"""
        while self._running or not self._activity_queue.empty():
            try:
                try:
                    activity = self._activity_queue.get(timeout=1)
                except Empty:
                    continue

                batch: Optional[List[AgentActivity]] = None
                platform = activity.platform.lower()
                with self._buffer_lock:
                    if platform not in self._platform_buffers:
                        self._platform_buffers[platform] = []
                    self._platform_buffers[platform].append(activity)

                    if len(self._platform_buffers[platform]) >= self.BATCH_SIZE:
                        batch = self._platform_buffers[platform][:self.BATCH_SIZE]
                        self._platform_buffers[platform] = self._platform_buffers[platform][self.BATCH_SIZE:]

                if batch:
                    self._send_batch_activities(batch, platform)
                    time.sleep(self.SEND_INTERVAL)

            except Exception as e:
                logger.error(f"工作循环异常: {e}")
                time.sleep(1)

    def _send_batch_activities(self, activities: List[AgentActivity], platform: str):
        """
        批量发送活动到 Graphiti 图谱。

        Args:
            activities: Agent 活动列表
            platform: 平台名称
        """
        if not activities:
            return

        sdk = self._load_graphiti_sdk()
        episodes = [
            self._build_raw_episode(activity, index + 1, sdk)
            for index, activity in enumerate(activities)
        ]

        for attempt in range(self.MAX_RETRIES):
            try:
                batch_result = run_graphiti_async(
                    lambda episodes=episodes: self._get_graphiti_client().add_episode_bulk(
                        bulk_episodes=episodes,
                        group_id=self.graph_id,
                    )
                )

                written_episodes = len(getattr(batch_result, "episodes", []) or [])
                self._total_sent += 1
                self._total_items_sent += len(activities)
                display_name = self._get_platform_display_name(platform)
                logger.info(
                    f"成功批量写入 {len(activities)} 条{display_name}活动到图谱 {self.graph_id}"
                    + (f" (episodes={written_episodes})" if written_episodes else "")
                )
                logger.debug(f"批量内容预览: {episodes[0].content[:200]}...")
                return

            except Exception as e:
                if attempt < self.MAX_RETRIES - 1:
                    logger.warning(
                        f"批量写入 Graphiti 失败 (尝试 {attempt + 1}/{self.MAX_RETRIES}): {e}"
                    )
                    time.sleep(self.RETRY_DELAY * (attempt + 1))
                else:
                    logger.error(f"批量写入 Graphiti 失败，已重试{self.MAX_RETRIES}次: {e}")
                    self._failed_count += 1

    def _flush_remaining(self):
        """发送队列和缓冲区中剩余的活动"""
        while not self._activity_queue.empty():
            try:
                activity = self._activity_queue.get_nowait()
                platform = activity.platform.lower()
                with self._buffer_lock:
                    if platform not in self._platform_buffers:
                        self._platform_buffers[platform] = []
                    self._platform_buffers[platform].append(activity)
            except Empty:
                break

        with self._buffer_lock:
            pending_batches = [
                (platform, buffer[:])
                for platform, buffer in self._platform_buffers.items()
                if buffer
            ]
            for platform in self._platform_buffers:
                self._platform_buffers[platform] = []

        for platform, buffer in pending_batches:
            display_name = self._get_platform_display_name(platform)
            logger.info(f"发送{display_name}平台剩余的 {len(buffer)} 条活动")
            self._send_batch_activities(buffer, platform)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        with self._buffer_lock:
            buffer_sizes = {p: len(b) for p, b in self._platform_buffers.items()}

        return {
            "graph_id": self.graph_id,
            "batch_size": self.BATCH_SIZE,
            "total_activities": self._total_activities,
            "batches_sent": self._total_sent,
            "items_sent": self._total_items_sent,
            "failed_count": self._failed_count,
            "skipped_count": self._skipped_count,
            "queue_size": self._activity_queue.qsize(),
            "buffer_sizes": buffer_sizes,
            "running": self._running,
        }


class ZepGraphMemoryManager:
    """
    管理多个模拟的图谱记忆更新器（兼容旧 Zep 命名）
    
    每个模拟可以有自己的更新器实例
    """
    
    _updaters: Dict[str, ZepGraphMemoryUpdater] = {}
    _lock = threading.Lock()
    
    @classmethod
    def create_updater(cls, simulation_id: str, graph_id: str) -> ZepGraphMemoryUpdater:
        """
        为模拟创建图谱记忆更新器
        
        Args:
            simulation_id: 模拟ID
            graph_id: 图谱分区 ID
            
        Returns:
            ZepGraphMemoryUpdater实例
        """
        with cls._lock:
            # 如果已存在，先停止旧的
            if simulation_id in cls._updaters:
                cls._updaters[simulation_id].stop()
            
            updater = ZepGraphMemoryUpdater(graph_id)
            updater.start()
            cls._updaters[simulation_id] = updater
            
            logger.info(f"创建图谱记忆更新器: simulation_id={simulation_id}, graph_id={graph_id}")
            return updater
    
    @classmethod
    def get_updater(cls, simulation_id: str) -> Optional[ZepGraphMemoryUpdater]:
        """获取模拟的更新器"""
        return cls._updaters.get(simulation_id)
    
    @classmethod
    def stop_updater(cls, simulation_id: str):
        """停止并移除模拟的更新器"""
        with cls._lock:
            if simulation_id in cls._updaters:
                cls._updaters[simulation_id].stop()
                del cls._updaters[simulation_id]
                logger.info(f"已停止图谱记忆更新器: simulation_id={simulation_id}")
    
    # 防止 stop_all 重复调用的标志
    _stop_all_done = False
    
    @classmethod
    def stop_all(cls):
        """停止所有更新器"""
        # 防止重复调用
        if cls._stop_all_done:
            return
        cls._stop_all_done = True
        
        with cls._lock:
            if cls._updaters:
                for simulation_id, updater in list(cls._updaters.items()):
                    try:
                        updater.stop()
                    except Exception as e:
                        logger.error(f"停止更新器失败: simulation_id={simulation_id}, error={e}")
                cls._updaters.clear()
            logger.info("已停止所有图谱记忆更新器")
    
    @classmethod
    def get_all_stats(cls) -> Dict[str, Dict[str, Any]]:
        """获取所有更新器的统计信息"""
        return {
            sim_id: updater.get_stats() 
            for sim_id, updater in cls._updaters.items()
        }
