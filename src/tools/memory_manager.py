"""
记忆管理器 - 基于向量检索的持久化记忆

功能：
1. 对话历史持久化存储
2. 文件上下文持久化存储
3. 基于语义检索相关记忆
4. 跨会话记忆保留
"""
import os
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings


class MemoryManager:
    """基于向量检索的记忆管理器"""

    def __init__(self, persist_dir: str = "./data/memory_db"):
        """
        初始化记忆管理器

        Args:
            persist_dir: 记忆数据库持久化目录
        """
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # 初始化 ChromaDB
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )

        # 对话记忆集合
        self.conversation_collection = self.client.get_or_create_collection(
            name="conversation_memory",
            metadata={"description": "对话历史记忆"},
        )

        # 文件记忆集合
        self.file_collection = self.client.get_or_create_collection(
            name="file_memory",
            metadata={"description": "文件操作记忆"},
        )

    # ==================== 对话记忆 ====================

    def store_conversation(self, user_msg: str, assistant_msg: str, session_id: str = "default"):
        """
        存储一轮对话

        Args:
            user_msg: 用户消息
            assistant_msg: 助手回复
            session_id: 会话 ID
        """
        timestamp = datetime.now().isoformat()

        # 存储用户消息
        user_id = f"{session_id}_user_{timestamp}"
        self.conversation_collection.add(
            documents=[user_msg],
            ids=[user_id],
            metadatas=[{
                "role": "user",
                "session_id": session_id,
                "timestamp": timestamp,
            }],
        )

        # 存储助手回复
        assistant_id = f"{session_id}_assistant_{timestamp}"
        self.conversation_collection.add(
            documents=[assistant_msg],
            ids=[assistant_id],
            metadatas=[{
                "role": "assistant",
                "session_id": session_id,
                "timestamp": timestamp,
            }],
        )

    def retrieve_conversations(self, query: str, n_results: int = 5) -> list[dict]:
        """
        检索相关对话历史

        Args:
            query: 当前查询
            n_results: 返回结果数量

        Returns:
            相关对话列表
        """
        if self.conversation_collection.count() == 0:
            return []

        results = self.conversation_collection.query(
            query_texts=[query],
            n_results=min(n_results, self.conversation_collection.count()),
        )

        conversations = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                conversations.append({
                    "content": doc,
                    "role": results["metadatas"][0][i].get("role", "unknown"),
                    "timestamp": results["metadatas"][0][i].get("timestamp", ""),
                    "distance": results["distances"][0][i] if results["distances"] else 0,
                })

        return conversations

    def get_recent_conversations(self, n_turns: int = 5, session_id: str = "default") -> list[dict]:
        """
        获取最近的对话（按时间顺序）

        Args:
            n_turns: 获取最近几轮对话
            session_id: 会话 ID

        Returns:
            最近的对话列表
        """
        # 获取所有对话
        all_data = self.conversation_collection.get(
            where={"session_id": session_id} if session_id else None,
        )

        if not all_data["ids"]:
            return []

        # 按时间排序
        conversations = []
        for i, id in enumerate(all_data["ids"]):
            conversations.append({
                "content": all_data["documents"][i],
                "role": all_data["metadatas"][i].get("role", "unknown"),
                "timestamp": all_data["metadatas"][i].get("timestamp", ""),
            })

        # 按时间排序
        conversations.sort(key=lambda x: x["timestamp"])

        # 返回最近 N 轮（每轮 2 条）
        return conversations[-(n_turns * 2):]

    # ==================== 文件记忆 ====================

    def store_file_operation(self, file_path: str, operation: str, content_preview: str = "",
                             session_id: str = "default"):
        """
        存储文件操作记录

        Args:
            file_path: 文件路径
            operation: 操作类型（读取/修改/创建）
            content_preview: 内容预览
            session_id: 会话 ID
        """
        timestamp = datetime.now().isoformat()
        doc_id = f"{session_id}_file_{file_path}_{timestamp}"

        # 使用 upsert 避免重复
        self.file_collection.upsert(
            documents=[f"{operation} {file_path}: {content_preview[:200]}"],
            ids=[doc_id],
            metadatas=[{
                "file_path": file_path,
                "operation": operation,
                "session_id": session_id,
                "timestamp": timestamp,
            }],
        )

    def get_current_file(self, session_id: str = "default") -> Optional[str]:
        """
        获取当前讨论的文件（最近操作的文件）

        Args:
            session_id: 会话 ID

        Returns:
            文件路径或 None
        """
        all_data = self.file_collection.get(
            where={"session_id": session_id} if session_id else None,
        )

        if not all_data["ids"]:
            return None

        # 找最近的文件操作
        latest_time = ""
        latest_file = None

        for i, meta in enumerate(all_data["metadatas"]):
            if meta.get("timestamp", "") > latest_time:
                latest_time = meta["timestamp"]
                latest_file = meta.get("file_path")

        return latest_file

    def get_file_history(self, session_id: str = "default") -> dict:
        """
        获取文件操作历史

        Args:
            session_id: 会话 ID

        Returns:
            文件历史字典
        """
        all_data = self.file_collection.get(
            where={"session_id": session_id} if session_id else None,
        )

        file_history = {}
        if all_data["metadatas"]:
            for meta in all_data["metadatas"]:
                file_path = meta.get("file_path")
                if file_path:
                    file_history[file_path] = {
                        "last_action": meta.get("operation", "未知"),
                        "timestamp": meta.get("timestamp", ""),
                    }

        return file_history

    # ==================== 辅助方法 ====================

    def clear_session(self, session_id: str = "default"):
        """清空指定会话的记忆"""
        # 获取该会话的所有 ID
        conv_data = self.conversation_collection.get(
            where={"session_id": session_id}
        )
        file_data = self.file_collection.get(
            where={"session_id": session_id}
        )

        # 删除
        if conv_data["ids"]:
            self.conversation_collection.delete(ids=conv_data["ids"])
        if file_data["ids"]:
            self.file_collection.delete(ids=file_data["ids"])

    def get_memory_stats(self) -> dict:
        """获取记忆统计信息"""
        return {
            "conversation_count": self.conversation_collection.count(),
            "file_count": self.file_collection.count(),
        }
