"""
代码生成与执行测试

测试覆盖：
1. CodeGeneratorTool._extract_code — 代码提取（核心逻辑）
2. CodeGeneratorTool.generate — 代码生成（mock LLM）
3. CodeExecutorTool — 代码执行（真实 subprocess）

测试策略：
- _extract_code：纯函数测试，覆盖各种 LLM 输出格式
- generate：mock LLM，验证 prompt 构建和调用逻辑
- execute：用真实 subprocess 跑简单代码，验证沙盒逻辑
"""
import pytest
from unittest.mock import MagicMock, patch

from src.tools.code_generator import CodeGeneratorTool
from src.tools.code_executor import CodeExecutorTool, ExecutionResult


# ============================================================================
# 1. 代码提取 — _extract_code
# ============================================================================

class TestExtractCode:
    """
    测试代码提取函数。

    这是整个代码生成模块最关键的函数。
    LLM 的输出格式不固定，_extract_code 需要处理各种情况：

    1. 标准格式：```python\n...\n```
    2. 无语言标记：```\n...\n```
    3. 带解释文字：前面有文字，中间有代码块，后面有解释
    4. 纯代码：没有 ``` 标记
    5. 多个代码块：应该提取第一个
    """

    def setup_method(self):
        """每个测试前创建一个 CodeGeneratorTool 实例"""
        # 用 mock 替换 LLM 初始化，避免需要 API Key
        with patch.object(CodeGeneratorTool, '__init__', lambda self: None):
            self.tool = CodeGeneratorTool()

    def test_standard_python_block(self):
        """标准的 ```python ... ``` 格式"""
        content = "# FILE: test.py\n\n```python\nimport mne\nprint('hello')\n```"
        code, filename = self.tool._extract_code_and_filename(content)
        assert code == "import mne\nprint('hello')"
        assert filename == "test.py"

    def test_python_block_with_explanation(self):
        """代码块前后有解释文字"""
        content = (
            "# FILE: csp_classifier.py\n\n"
            "好的，下面是 CSP 分类代码：\n\n"
            "```python\n"
            "from mne.decoding import CSP\n"
            "print('CSP ready')\n"
            "```\n\n"
            "这段代码实现了基本的 CSP 分类。"
        )
        code, filename = self.tool._extract_code_and_filename(content)
        assert "from mne.decoding import CSP" in code
        assert "print('CSP ready')" in code
        assert filename == "csp_classifier.py"

    def test_block_without_language_tag(self):
        """没有语言标记的代码块"""
        content = "# FILE: test.py\n\n```\nimport mne\nprint('hello')\n```"
        code, filename = self.tool._extract_code_and_filename(content)
        assert "import mne" in code

    def test_pure_code_no_fences(self):
        """纯代码，没有 ``` 标记"""
        content = "# FILE: test.py\n\nimport mne\nprint('hello')"
        code, filename = self.tool._extract_code_and_filename(content)
        assert "import mne" in code

    def test_multiple_code_blocks(self):
        """多个代码块时，应该提取第一个"""
        content = (
            "# FILE: test.py\n\n"
            "第一段：\n```python\nprint('first')\n```\n\n"
            "第二段：\n```python\nprint('second')\n```"
        )
        code, filename = self.tool._extract_code_and_filename(content)
        assert "print('first')" in code
        assert "print('second')" not in code

    def test_empty_code_block(self):
        """空的代码块"""
        content = "```python\n\n```"
        code, filename = self.tool._extract_code_and_filename(content)
        assert code == ""

    def test_code_with_comments(self):
        """代码中包含注释"""
        content = "# FILE: test.py\n\n```python\n# CSP\nimport mne  # EEG\n```"
        code, filename = self.tool._extract_code_and_filename(content)
        assert "import mne" in code

    def test_code_with_special_characters(self):
        """代码中包含特殊字符"""
        content = "# FILE: test.py\n\n```python\nprint('hello')\nprint(\"world\")\n```"
        code, filename = self.tool._extract_code_and_filename(content)
        assert "print('hello')" in code

    def test_block_with_extra_whitespace(self):
        """代码块前后有多余空白"""
        content = "# FILE: test.py\n\n```python\n\n  import mne\n  print('hello')\n\n```"
        code, filename = self.tool._extract_code_and_filename(content)
        assert "import mne" in code

    def test_guess_filename_from_code(self):
        """没有 FILE 标记时，根据代码内容猜测文件名"""
        content = "```python\nfrom mne.decoding import CSP\nprint('CSP')\n```"
        code, filename = self.tool._extract_code_and_filename(content)
        # 代码包含 CSP，应该猜测为 csp_classifier.py
        assert filename == "csp_classifier.py"

    def test_filename_extraction(self):
        """从 # FILE: 标记中提取文件名"""
        content = "# FILE: my_bci_code.py\n\n```python\nprint('hello')\n```"
        code, filename = self.tool._extract_code_and_filename(content)
        assert filename == "my_bci_code.py"


# ============================================================================
# 2. 代码生成 — generate（mock LLM）
# ============================================================================

class TestCodeGenerator:
    """
    测试代码生成器的 generate 方法。

    generate 的逻辑：
    1. 构建 system prompt（BCI 专家角色）
    2. 拼接用户需求 + 参考资料 + 错误反馈
    3. 调用 LLM
    4. 从响应中提取代码
    """

    def test_basic_generate(self):
        """基本的代码生成"""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = "```python\nprint('hello')\n```"

        with patch.object(CodeGeneratorTool, '__init__', lambda self: None):
            tool = CodeGeneratorTool()
            tool.llm = mock_llm

        result = tool.generate(requirement="写一个 hello world")
        assert "print('hello')" in result

    def test_generate_with_context(self):
        """带参考资料的代码生成"""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = "```python\nimport mne\n```"

        with patch.object(CodeGeneratorTool, '__init__', lambda self: None):
            tool = CodeGeneratorTool()
            tool.llm = mock_llm

        result = tool.generate(
            requirement="写 CSP 代码",
            context="CSP 是一种空间滤波方法",
        )

        # 验证 LLM 收到的 prompt 包含参考资料
        call_args = mock_llm.invoke.call_args
        messages = call_args[0][0]
        user_msg = [m for m in messages if hasattr(m, 'content')][-1]
        assert "CSP 是一种空间滤波方法" in user_msg.content

    def test_generate_with_error_feedback(self):
        """带错误反馈的代码生成（修复模式）"""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = "```python\nimport mne\nprint('fixed')\n```"

        with patch.object(CodeGeneratorTool, '__init__', lambda self: None):
            tool = CodeGeneratorTool()
            tool.llm = mock_llm

        result = tool.generate(
            requirement="写 CSP 代码",
            error_feedback="ModuleNotFoundError: No module named 'mne'",
        )

        # 验证 prompt 包含错误信息
        call_args = mock_llm.invoke.call_args
        messages = call_args[0][0]
        user_msg = [m for m in messages if hasattr(m, 'content')][-1]
        assert "ModuleNotFoundError" in user_msg.content


# ============================================================================
# 3. 代码执行 — CodeExecutorTool
# ============================================================================

class TestCodeExecutor:
    """
    测试代码执行沙盒。

    这些测试用真实 subprocess 执行简单代码，验证：
    - 成功执行返回正确的 stdout
    - 代码错误返回正确的 stderr
    - 超时处理
    - 结果格式化
    """

    def test_execute_success(self):
        """成功执行简单代码"""
        executor = CodeExecutorTool(mode="subprocess")
        result = executor.execute("print('hello')")
        assert result.success is True
        assert "hello" in result.stdout
        assert result.exit_code == 0

    def test_execute_failure(self):
        """代码有错误时执行失败"""
        executor = CodeExecutorTool(mode="subprocess")
        result = executor.execute("raise ValueError('test error')")
        assert result.success is False
        assert "ValueError" in result.stderr
        assert result.exit_code != 0

    def test_execute_timeout(self):
        """代码超时"""
        executor = CodeExecutorTool(mode="subprocess")
        code = "import time; time.sleep(10)"
        result = executor.execute(code, timeout=1)
        assert result.success is False
        assert "超时" in result.stderr

    def test_execution_time_recorded(self):
        """执行时间应该被记录"""
        executor = CodeExecutorTool(mode="subprocess")
        result = executor.execute("print('hello')")
        assert result.execution_time > 0

    def test_run_format(self):
        """run 方法应该返回格式化的字符串"""
        executor = CodeExecutorTool(mode="subprocess")
        output = executor.run("print(42)")
        assert "成功" in output
        assert "42" in output

    def test_run_failure_format(self):
        """执行失败时的格式化输出"""
        executor = CodeExecutorTool(mode="subprocess")
        output = executor.run("raise Exception('boom')")
        assert "失败" in output

    def test_error_message_property(self):
        """error_message 属性"""
        success = ExecutionResult(True, "out", "", 0, 1.0)
        assert success.error_message is None

        failure = ExecutionResult(False, "", "error msg", 1, 0.1)
        assert failure.error_message == "error msg"

    def test_unicode_output(self):
        """代码输出包含中文"""
        executor = CodeExecutorTool(mode="subprocess")
        result = executor.execute("print('你好世界')")
        assert result.success is True
        assert "你好世界" in result.stdout
