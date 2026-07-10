"""
工具模块测试
"""
import pytest
from src.tools.arxiv_search import ArxivSearchTool
from src.tools.code_executor import CodeExecutorTool


class TestArxivSearchTool:
    """arXiv 搜索工具测试"""

    def test_search_basic(self):
        """测试基本搜索"""
        tool = ArxivSearchTool()
        result = tool.search("brain-computer interface", max_results=3)
        assert len(result) > 0
        assert len(result) <= 3
        assert result[0].title  # 确保有标题

    def test_run_returns_string(self):
        """测试 run 方法返回字符串"""
        tool = ArxivSearchTool()
        result = tool.run("motor imagery EEG", max_results=2)
        assert isinstance(result, str)
        assert "论文" in result or "找到" in result


class TestCodeExecutorTool:
    """代码执行工具测试"""

    def test_execute_success(self):
        """测试成功执行代码"""
        executor = CodeExecutorTool(mode="subprocess")
        code = "print('Hello, Neuro-Pilot!')"
        result = executor.execute(code)
        assert result.success is True
        assert "Hello, Neuro-Pilot!" in result.stdout

    def test_execute_failure(self):
        """测试代码执行失败"""
        executor = CodeExecutorTool(mode="subprocess")
        code = "raise ValueError('test error')"
        result = executor.execute(code)
        assert result.success is False
        assert "ValueError" in result.stderr

    def test_run_format(self):
        """测试 run 方法输出格式"""
        executor = CodeExecutorTool(mode="subprocess")
        code = "print(42)"
        result = executor.run(code)
        assert "执行成功" in result
        assert "42" in result
