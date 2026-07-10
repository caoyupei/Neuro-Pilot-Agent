"""
代码执行工具 - 在沙盒中安全执行代码
"""
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from config.settings import (
    SANDBOX_MODE,
    DOCKER_IMAGE,
    DOCKER_TIMEOUT,
    SUBPROCESS_TIMEOUT,
    SUBPROCESS_MAX_MEMORY_MB,
)


@dataclass
class ExecutionResult:
    """代码执行结果"""
    success: bool
    stdout: str
    stderr: str
    exit_code: int
    execution_time: float

    @property
    def error_message(self) -> Optional[str]:
        """获取错误信息"""
        if not self.success:
            return self.stderr or self.stdout
        return None


class CodeExecutorTool:
    """代码执行沙盒工具"""

    name = "code_executor"
    description = "在安全沙盒中执行 Python 代码"

    def __init__(self, mode: str = SANDBOX_MODE):
        self.mode = mode

    def execute(self, code: str, timeout: Optional[int] = None) -> ExecutionResult:
        """
        执行代码

        Args:
            code: Python 代码
            timeout: 超时时间（秒）

        Returns:
            执行结果
        """
        if self.mode == "docker":
            return self._execute_in_docker(code, timeout or DOCKER_TIMEOUT)
        else:
            return self._execute_in_subprocess(code, timeout or SUBPROCESS_TIMEOUT)

    def _execute_in_docker(self, code: str, timeout: int) -> ExecutionResult:
        """在 Docker 容器中执行代码"""
        import docker

        start_time = time.time()

        try:
            client = docker.from_env()

            # 将代码写入临时文件
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False
            ) as f:
                f.write(code)
                temp_file = f.name

            # 运行容器
            container = client.containers.run(
                DOCKER_IMAGE,
                command=f"python /code/script.py",
                volumes={temp_file: {"bind": "/code/script.py", "mode": "ro"}},
                detach=True,
                mem_limit="512m",
                cpu_period=100000,
                cpu_quota=50000,  # 50% CPU
            )

            # 等待执行完成
            result = container.wait(timeout=timeout)
            logs = container.logs().decode("utf-8")

            container.remove()

            execution_time = time.time() - start_time

            return ExecutionResult(
                success=result["StatusCode"] == 0,
                stdout=logs if result["StatusCode"] == 0 else "",
                stderr=logs if result["StatusCode"] != 0 else "",
                exit_code=result["StatusCode"],
                execution_time=execution_time,
            )

        except Exception as e:
            execution_time = time.time() - start_time
            return ExecutionResult(
                success=False,
                stdout="",
                stderr=f"Docker 执行错误: {str(e)}",
                exit_code=-1,
                execution_time=execution_time,
            )

    def _execute_in_subprocess(self, code: str, timeout: int) -> ExecutionResult:
        """在子进程中执行代码（备选方案）"""
        start_time = time.time()

        # 写入临时文件（指定 UTF-8 编码）
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(code)
            temp_file = f.name

        try:
            # 使用虚拟环境的 Python，并设置 UTF-8 编码
            import sys
            python_executable = sys.executable

            result = subprocess.run(
                [python_executable, temp_file],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tempfile.gettempdir(),
                encoding="utf-8",
                env={**__import__('os').environ, "PYTHONIOENCODING": "utf-8"},
            )

            execution_time = time.time() - start_time

            return ExecutionResult(
                success=result.returncode == 0,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.returncode,
                execution_time=execution_time,
            )

        except subprocess.TimeoutExpired:
            execution_time = time.time() - start_time
            return ExecutionResult(
                success=False,
                stdout="",
                stderr=f"执行超时（超过 {timeout} 秒）",
                exit_code=-1,
                execution_time=execution_time,
            )
        except Exception as e:
            execution_time = time.time() - start_time
            return ExecutionResult(
                success=False,
                stdout="",
                stderr=f"执行错误: {str(e)}",
                exit_code=-1,
                execution_time=execution_time,
            )

    def run(self, code: str) -> str:
        """运行代码并返回格式化结果"""
        result = self.execute(code)

        output = f"执行{'成功' if result.success else '失败'}"
        output += f"（耗时 {result.execution_time:.2f} 秒）\n\n"

        if result.stdout:
            output += f"## 输出\n```\n{result.stdout}\n```\n\n"

        if result.stderr:
            output += f"## 错误\n```\n{result.stderr}\n```\n\n"

        return output
