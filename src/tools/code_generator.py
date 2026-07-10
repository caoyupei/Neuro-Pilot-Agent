"""
代码生成工具 - 基于上下文生成 Python 代码

使用 DashScope (通义千问) 生成 BCI 相关代码

输出格式：
    LLM 会在代码块第一行输出文件名标记：
    # FILE: csp_classifier.py

    generate() 返回 (code, filename) 元组：
    - code: 生成的 Python 代码（已去掉文件名标记）
    - filename: 建议的文件名（如 "csp_classifier.py"）
"""
from typing import Optional, Tuple
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config.settings import DASHSCOPE_API_KEY, DASHSCOPE_MODEL, AGENT_TEMPERATURE


SYSTEM_PROMPT = """你是 BCI（脑机接口）领域的 Python 代码生成专家。

代码规范：
1. 使用 mne 库处理 EEG 数据
2. 使用 moabb 进行 BCI 数据集加载
3. 使用 scikit-learn 进行机器学习
4. 代码必须包含必要的导入语句
5. 添加中文注释解释关键步骤

输出要求：
- 第一行必须是文件名标记：# FILE: your_filename.py
- 然后输出 Python 代码，不要其他解释
- 代码必须完整可运行
- 使用标准 Python 编码规范
- 文件名应简洁有意义，使用下划线命名（如 csp_classifier.py、eeg_preprocessing.py）

输出格式示例：
# FILE: csp_classifier.py

import mne
from mne.decoding import CSP
...
"""


class CodeGeneratorTool:
    """代码生成工具"""

    name = "code_generator"
    description = "根据需求生成 BCI 相关的 Python 代码"

    def __init__(self):
        self.llm = ChatOpenAI(
            model=DASHSCOPE_MODEL,
            api_key=DASHSCOPE_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=AGENT_TEMPERATURE,
            timeout=60,
            max_retries=2,
        )

    def generate(
        self,
        requirement: str,
        context: Optional[str] = None,
        error_feedback: Optional[str] = None,
    ) -> Tuple[str, str]:
        """
        生成代码

        Args:
            requirement: 用户需求
            context: RAG 检索的参考资料
            error_feedback: 错误信息（用于修复）

        Returns:
            (code, filename) 元组
            - code: 生成的 Python 代码
            - filename: 建议的文件名（如 "csp_classifier.py"）
        """
        messages = [SystemMessage(content=SYSTEM_PROMPT)]

        # 构建用户消息
        user_content = f"需求：{requirement}\n\n"
        if context:
            user_content += f"参考资料：\n{context}\n\n"
        if error_feedback:
            user_content += f"之前代码执行失败，错误：\n{error_feedback}\n\n请修复并生成完整代码。\n"

        messages.append(HumanMessage(content=user_content))

        response = self.llm.invoke(messages)
        return self._extract_code_and_filename(response.content)

    def _extract_code_and_filename(self, content: str) -> Tuple[str, str]:
        """
        从 LLM 响应中提取代码块和文件名

        LLM 输出格式：
            # FILE: csp_classifier.py

            import mne
            ...

        Returns:
            (code, filename) 元组
        """
        import re

        # 1. 提取文件名（从 # FILE: xxx.py 标记中）
        filename = ""
        file_match = re.search(r'#\s*FILE:\s*([\w_\-\.]+\.py)', content)
        if file_match:
            filename = file_match.group(1).strip()

        # 2. 提取代码块
        code = ""

        # 优先匹配 ```python ... ``` 代码块
        match = re.search(r'```python\s*\n(.*?)```', content, re.DOTALL)
        if match:
            code = match.group(1).strip()
        else:
            # 匹配任意 ``` ... ``` 代码块
            match = re.search(r'```\w*\s*\n(.*?)```', content, re.DOTALL)
            if match:
                code = match.group(1).strip()
            else:
                # 无代码块标记时，返回原文
                code = content.strip()

        # 3. 从代码中去掉 # FILE: 标记行
        code = re.sub(r'^#\s*FILE:\s*[\w_\-\.]+\.py\s*\n?', '', code).strip()

        # 4. 如果没提取到文件名，根据代码内容生成一个
        if not filename:
            filename = self._guess_filename(code)

        return code, filename

    def _guess_filename(self, code: str) -> str:
        """
        根据代码内容猜测文件名

        策略：
        1. 从代码注释中提取（如 # CSP 分类器 → csp_classifier.py）
        2. 从导入的模块推断
        3. 默认使用 generated_code.py
        """
        import re

        # 尝试从注释中提取
        first_line = code.split('\n')[0] if code else ""
        if first_line.startswith('#'):
            # 去掉 # 号，取前 30 个字符作为文件名基础
            name = first_line.lstrip('#').strip()[:30]
            # 转换为合法文件名
            name = re.sub(r'[^\w\s]', '', name)
            name = re.sub(r'\s+', '_', name).strip('_')
            if name and len(name) > 2:
                return f"{name.lower()}.py"

        # 从导入推断
        if 'from mne.decoding import CSP' in code or 'import CSP' in code:
            return "csp_classifier.py"
        if 'from sklearn' in code and 'EEG' in code.upper():
            return "eeg_classifier.py"
        if 'import mne' in code:
            return "eeg_processing.py"

        return "generated_code.py"
