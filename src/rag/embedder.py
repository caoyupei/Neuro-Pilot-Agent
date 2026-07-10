"""
Embedding 模块 - 文本向量化

什么是 Embedding？
- Embedding 是将文本转换为数字向量的过程
- 语义相似的文本会被转换为相近的向量
- 例如："CSP 空间滤波" 和 "Common Spatial Pattern" 的向量会很接近
- 向量之间的距离可以用余弦相似度等方法计算

支持的 Embedding 方案（按推荐顺序）：
1. 阿里通义千问 DashScope API（推荐，效果好，国内访问快）
   - 模型：text-embedding-v2
   - 维度：1536 维
   - 价格：¥0.7/百万 tokens

2. DeepSeek API（备用，目前不支持 Embedding）
   - 保留代码以备将来使用

3. 本地 sentence-transformers（免费，需要下载模型）
   - 模型：BAAI/bge-small-zh-v1.5
   - 需要网络下载模型（约 100MB）

4. 简单哈希（仅用于测试）
   - 没有语义信息，仅用于调试
"""
import hashlib
import time
import os
from typing import Optional
from langchain_core.embeddings import Embeddings
from config.settings import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL


class DashScopeEmbedding(Embeddings):
    """
    阿里通义千问 DashScope Embedding API

    使用方法：
        embedding = DashScopeEmbedding()
        vector = embedding.embed_query("什么是 CSP？")  # 单条查询
        vectors = embedding.embed_documents(["文本1", "文本2"])  # 批量文档

    注意：
    - 需要配置 DASHSCOPE_API_KEY 环境变量
    - 每批最多处理 25 条文本（API 限制）
    - 会消耗 token（约 ¥0.7/百万 tokens）
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "text-embedding-v2",  # 通义千问的 Embedding 模型
        batch_size: int = 25,  # 每批处理数量（API 限制最多 25 条）
    ):
        """
        初始化 DashScope Embedding

        Args:
            api_key: DashScope API Key，如果不传则从环境变量读取
            model: 模型名称，可选 "text-embedding-v1" 或 "text-embedding-v2"
            batch_size: 每批处理的文本数量（最大 25）

        Raises:
            ValueError: 如果 API Key 未配置
        """
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        self.model = model
        self.batch_size = batch_size

        if not self.api_key:
            raise ValueError("DashScope API Key 未配置，请在 .env 中设置 DASHSCOPE_API_KEY")

    def _call_embedding_api(self, texts: list[str]) -> list[list[float]]:
        """
        调用 DashScope Embedding API（内部方法）

        处理流程：
        1. 将文本列表按 batch_size 分批
        2. 每批调用 DashScope API 获取向量
        3. 如果 API 失败，降级使用简单哈希（保证程序不崩溃）
        4. 批次之间添加延迟，避免触发速率限制

        Args:
            texts: 要转换的文本列表

        Returns:
            list[list[float]]: 向量列表，每个向量是 1536 维的浮点数列表
        """
        import dashscope
        from dashscope import TextEmbedding

        # 设置 API Key
        dashscope.api_key = self.api_key
        all_embeddings = []

        # 分批处理（DashScope 限制每批最多 25 条）
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            batch_num = i // self.batch_size + 1

            try:
                # 调用 DashScope Embedding API
                # 输入：文本列表
                # 输出：每个文本对应的向量（1536 维）
                response = TextEmbedding.call(
                    model=self.model,
                    input=batch,
                )

                if response.status_code == 200:
                    # 成功：提取向量
                    batch_embeddings = [item['embedding'] for item in response.output['embeddings']]
                    all_embeddings.extend(batch_embeddings)
                else:
                    # API 返回错误
                    print(f"DashScope API 错误 (batch {batch_num}): {response.code} - {response.message}")
                    # 降级到简单哈希（保证程序不崩溃）
                    fallback = SimpleHashEmbedding()
                    all_embeddings.extend([fallback.embed_query(t) for t in batch])

                # 批次之间添加延迟，避免触发速率限制
                if i + self.batch_size < len(texts):
                    time.sleep(0.5)  # 0.5 秒间隔

            except Exception as e:
                # 网络错误或其他异常
                print(f"DashScope API 调用失败 (batch {batch_num}): {e}")
                # 降级到简单哈希
                fallback = SimpleHashEmbedding()
                all_embeddings.extend([fallback.embed_query(t) for t in batch])

        return all_embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        嵌入多个文档（用于入库时批量处理）

        使用场景：
        - 将论文的文档块批量转换为向量
        - 存入 ChromaDB 时调用此方法

        Args:
            texts: 文档文本列表

        Returns:
            list[list[float]]: 向量列表
        """
        return self._call_embedding_api(texts)

    def embed_query(self, text: str) -> list[float]:
        """
        嵌入单条查询（用于检索时转换用户问题）

        使用场景：
        - 用户输入 "什么是 CSP？"
        - 调用此方法将问题转换为向量
        - 然后与数据库中的向量计算相似度

        Args:
            text: 查询文本

        Returns:
            list[float]: 1536 维的向量
        """
        return self._call_embedding_api([text])[0]


class DeepSeekEmbedding(Embeddings):
    """
    DeepSeek Embedding API（备用）

    注意：DeepSeek 目前不提供 Embedding API（2024年）
    保留此类以备将来使用
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "text-embedding-large",
        batch_size: int = 32,
    ):
        self.api_key = api_key or DEEPSEEK_API_KEY
        self.base_url = base_url or DEEPSEEK_BASE_URL
        self.model = model
        self.batch_size = batch_size

        if not self.api_key:
            raise ValueError("DeepSeek API Key 未配置")

        from openai import OpenAI
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    def _call_embedding_api(self, texts: list[str]) -> list[list[float]]:
        """调用 DeepSeek Embedding API"""
        all_embeddings = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]

            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                )
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)

                if i + self.batch_size < len(texts):
                    time.sleep(0.1)

            except Exception as e:
                print(f"Embedding API 调用失败 (batch {i}): {e}")
                fallback = SimpleHashEmbedding()
                all_embeddings.extend([fallback.embed_query(t) for t in batch])

        return all_embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """嵌入多个文档"""
        return self._call_embedding_api(texts)

    def embed_query(self, text: str) -> list[float]:
        """嵌入查询"""
        return self._call_embedding_api([text])[0]


class SimpleHashEmbedding(Embeddings):
    """
    简单的哈希 Embedding（用于测试和降级）

    特点：
    - 不需要网络，完全本地计算
    - 没有语义信息（相同文本产生相同向量，不同文本产生不同向量）
    - 仅用于测试流程或作为 API 失败时的降级方案

    警告：不要用于生产环境，检索效果会很差！
    """

    def __init__(self, dim: int = 384):
        """
        初始化哈希 Embedding

        Args:
            dim: 输出向量的维度（默认 384）
        """
        self.dim = dim

    def _text_to_vector(self, text: str) -> list[float]:
        """
        将文本转换为向量（基于 MD5 哈希）

        原理：
        1. 对文本计算 MD5 哈希（16 字节）
        2. 将哈希重复扩展到目标维度
        3. 归一化到单位向量

        注意：这没有语义信息！
        - "CSP" 和 "Common Spatial Pattern" 的向量完全不同
        - 仅用于保证程序不崩溃
        """
        # 计算 MD5 哈希
        hash_obj = hashlib.md5(text.encode())
        hash_bytes = hash_obj.digest()  # 16 字节

        # 扩展到目标维度
        vectors = []
        for i in range(self.dim):
            byte_idx = i % len(hash_bytes)
            vectors.append(float(hash_bytes[byte_idx]) / 255.0)

        # 归一化到单位向量
        norm = sum(v ** 2 for v in vectors) ** 0.5
        if norm > 0:
            vectors = [v / norm for v in vectors]

        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """嵌入多个文档"""
        return [self._text_to_vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """嵌入查询"""
        return self._text_to_vector(text)


class EmbeddingFactory:
    """
    Embedding 模型工厂

    职责：根据配置创建合适的 Embedding 模型实例

    使用方式：
        # 自动选择（优先 DashScope）
        embedding = EmbeddingFactory.create()

        # 指定使用 DashScope
        embedding = EmbeddingFactory.create(mode="dashscope")

        # 指定使用本地模型
        embedding = EmbeddingFactory.create(mode="local")

        # 仅用于测试（无语义信息）
        embedding = EmbeddingFactory.create(mode="hash")
    """

    @staticmethod
    def create(mode: str = "auto") -> Embeddings:
        """
        创建 Embedding 模型实例

        选择策略：
        - "auto": 按优先级尝试：DashScope → DeepSeek → 本地 → 哈希
        - "dashscope": 只用 DashScope，失败则抛异常
        - "deepseek": 只用 DeepSeek，失败则抛异常
        - "local": 只用本地模型，失败则抛异常
        - "hash": 只用哈希（测试用）

        Args:
            mode: 选择模式

        Returns:
            Embeddings: Embedding 模型实例

        Raises:
            ValueError: 如果指定的模式不可用
        """
        # 优先级 1：DashScope（推荐）
        if mode == "dashscope" or mode == "auto":
            try:
                embedding = DashScopeEmbedding()
                print("[OK] 使用阿里通义千问 Embedding API (text-embedding-v2)")
                return embedding
            except Exception as e:
                if mode == "dashscope":
                    raise  # 用户明确指定，直接抛异常
                print(f"[WARN] 通义千问 Embedding 不可用: {e}")

        # 优先级 2：DeepSeek（目前不支持）
        if mode == "deepseek" or mode == "auto":
            try:
                embedding = DeepSeekEmbedding()
                print("[OK] 使用 DeepSeek Embedding API")
                return embedding
            except Exception as e:
                if mode == "deepseek":
                    raise
                print(f"[WARN] DeepSeek Embedding 不可用: {e}")

        # 优先级 3：本地模型
        if mode == "local" or mode == "auto":
            try:
                from langchain_huggingface import HuggingFaceEmbeddings

                # 使用中文效果好的小模型
                embedding = HuggingFaceEmbeddings(
                    model_name="BAAI/bge-small-zh-v1.5",
                    model_kwargs={"device": "cpu"},  # 使用 CPU（无需 GPU）
                    encode_kwargs={"normalize_embeddings": True},  # 归一化向量
                )
                print("[OK] 使用本地 HuggingFace Embedding")
                return embedding
            except Exception as e:
                if mode == "local":
                    raise
                print(f"[WARN] 本地 Embedding 不可用: {e}")

        # 降级方案：简单哈希（无语义信息）
        print("[WARN] 降级使用简单哈希 Embedding（语义搜索效果有限）")
        return SimpleHashEmbedding(dim=384)
