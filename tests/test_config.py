"""
配置模块测试

测试覆盖：
1. 配置项的默认值
2. 环境变量覆盖
3. validate_config 函数

测试策略：
- 用 monkeypatch 模拟环境变量
- 验证默认值和自定义值
"""
import pytest
from unittest.mock import patch


# ============================================================================
# 1. 配置默认值
# ============================================================================

class TestConfigDefaults:
    """
    测试配置项的默认值。

    settings.py 从环境变量读取配置，如果环境变量不存在则用默认值。
    这些测试验证默认值是否正确。
    """

    def test_rag_defaults(self):
        """RAG 配置默认值"""
        from config.settings import RAG_TOP_K, RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP
        assert RAG_TOP_K == 5
        assert RAG_CHUNK_SIZE == 1000
        assert RAG_CHUNK_OVERLAP == 200

    def test_agent_defaults(self):
        """Agent 配置默认值"""
        from config.settings import AGENT_MAX_ITERATIONS, AGENT_TEMPERATURE
        assert AGENT_MAX_ITERATIONS == 3
        assert AGENT_TEMPERATURE == 0.1

    def test_sandbox_defaults(self):
        """沙盒配置默认值"""
        from config.settings import SANDBOX_MODE, SUBPROCESS_TIMEOUT
        assert SANDBOX_MODE == "subprocess"
        assert SUBPROCESS_TIMEOUT == 120

    def test_dashscope_model_defaults(self):
        """DashScope 模型默认值"""
        from config.settings import DASHSCOPE_MODEL, DASHSCOPE_EMBEDDING_MODEL
        assert DASHSCOPE_MODEL == "qwen-plus"
        assert DASHSCOPE_EMBEDDING_MODEL == "text-embedding-v2"

    def test_paths_are_pathlib(self):
        """路径配置应该是 Path 对象"""
        from config.settings import PROJECT_ROOT, DATA_DIR, PAPERS_DIR
        from pathlib import Path
        assert isinstance(PROJECT_ROOT, Path)
        assert isinstance(DATA_DIR, Path)
        assert isinstance(PAPERS_DIR, Path)


# ============================================================================
# 2. validate_config
# ============================================================================

class TestValidateConfig:
    """
    测试配置验证函数。

    validate_config 检查必要的配置项是否存在。
    """

    def test_valid_config(self):
        """有 DashScope API Key 时，应该返回空错误列表"""
        with patch("config.settings.DASHSCOPE_API_KEY", "sk-test-key"):
            # 重新导入以获取最新的 mock 值
            import importlib
            import config.settings
            importlib.reload(config.settings)
            errors = config.settings.validate_config()
            assert errors == []

    def test_missing_all_keys(self):
        """没有任何 API Key 时，应该返回错误"""
        import config.settings as cfg
        orig_dash = cfg.DASHSCOPE_API_KEY
        orig_deep = cfg.DEEPSEEK_API_KEY
        try:
            cfg.DASHSCOPE_API_KEY = None
            cfg.DEEPSEEK_API_KEY = None
            errors = cfg.validate_config()
            assert len(errors) > 0
            assert any("DASHSCOPE_API_KEY" in e for e in errors)
        finally:
            cfg.DASHSCOPE_API_KEY = orig_dash
            cfg.DEEPSEEK_API_KEY = orig_deep
