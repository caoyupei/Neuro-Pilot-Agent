"""
Neuro-Pilot 全局配置
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# ===== 路径配置 =====
PROJECT_ROOT = Path(__file__).parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
PAPERS_DIR = KNOWLEDGE_BASE_DIR / "papers_selected"  # 使用精选论文目录
PAPERS_ALL_DIR = KNOWLEDGE_BASE_DIR / "papers"  # 全部论文备份
DOCS_DIR = KNOWLEDGE_BASE_DIR / "docs"
DATA_DIR = PROJECT_ROOT / "data"

# ===== DashScope 配置（统一使用）=====
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_MODEL = os.getenv("DASHSCOPE_MODEL", "qwen-plus")  # 代码生成、问答
DASHSCOPE_EMBEDDING_MODEL = os.getenv("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v2")

# ===== DeepSeek 配置（备用）=====
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-coder")

# ===== 向量数据库配置 =====
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma_db"))
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "neuro_pilot_kb")

# ===== 代码沙盒配置 =====
SANDBOX_MODE = os.getenv("SANDBOX_MODE", "subprocess")  # "docker" 或 "subprocess"
DOCKER_IMAGE = os.getenv("DOCKER_IMAGE", "neuro-pilot-sandbox:latest")
DOCKER_TIMEOUT = int(os.getenv("DOCKER_TIMEOUT", "120"))
SUBPROCESS_TIMEOUT = int(os.getenv("SUBPROCESS_TIMEOUT", "120"))  # 2 分钟
SUBPROCESS_MAX_MEMORY_MB = int(os.getenv("SUBPROCESS_MAX_MEMORY_MB", "512"))

# ===== RAG 配置 =====
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
RAG_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
RAG_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))

# ===== Agent 配置 =====
AGENT_MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "3"))
AGENT_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0.1"))

# ===== UI 配置 =====
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", "8501"))

# ===== 日志配置 =====
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")



def validate_config():
    """验证必要的配置项"""
    errors = []
    if not DASHSCOPE_API_KEY and not DEEPSEEK_API_KEY:
        errors.append("至少需要配置 DASHSCOPE_API_KEY 或 DEEPSEEK_API_KEY")
    return errors
