"""
Docker 沙盒 - 安全执行代码的 Docker 容器管理
"""
import docker
import tempfile
import time
from pathlib import Path
from typing import Optional

from config.settings import DOCKER_IMAGE, DOCKER_TIMEOUT


class DockerSandbox:
    """Docker 沙盒管理器"""

    def __init__(self, image: str = DOCKER_IMAGE, timeout: int = DOCKER_TIMEOUT):
        self.image = image
        self.timeout = timeout
        self.client = None

    def _get_client(self):
        """获取 Docker 客户端"""
        if self.client is None:
            self.client = docker.from_env()
        return self.client

    def build_image(self, dockerfile_path: Optional[Path] = None) -> str:
        """
        构建 Docker 镜像

        Args:
            dockerfile_path: Dockerfile 路径，默认使用项目内置的

        Returns:
            镜像名称
        """
        client = self._get_client()

        if dockerfile_path is None:
            dockerfile_path = Path(__file__).parent / "Dockerfile"

        # 构建镜像
        image, logs = client.images.build(
            path=str(dockerfile_path.parent),
            dockerfile=str(dockerfile_path),
            tag=self.image,
        )

        return image.tags[0]

    def execute(self, code: str) -> dict:
        """
        在 Docker 容器中执行代码

        Args:
            code: Python 代码

        Returns:
            执行结果字典
        """
        client = self._get_client()
        start_time = time.time()

        # 写入临时文件
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False
        ) as f:
            f.write(code)
            temp_file = f.name

        try:
            # 运行容器
            container = client.containers.run(
                self.image,
                command=f"python /code/script.py",
                volumes={temp_file: {"bind": "/code/script.py", "mode": "ro"}},
                detach=True,
                mem_limit="512m",
                cpu_period=100000,
                cpu_quota=50000,  # 50% CPU
                network_disabled=True,  # 禁用网络
            )

            # 等待执行完成
            result = container.wait(timeout=self.timeout)
            logs = container.logs().decode("utf-8")

            # 清理容器
            container.remove()

            execution_time = time.time() - start_time

            return {
                "success": result["StatusCode"] == 0,
                "stdout": logs if result["StatusCode"] == 0 else "",
                "stderr": logs if result["StatusCode"] != 0 else "",
                "exit_code": result["StatusCode"],
                "execution_time": execution_time,
            }

        except docker.errors.ContainerError as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"容器错误: {str(e)}",
                "exit_code": -1,
                "execution_time": time.time() - start_time,
            }
        except docker.errors.ImageNotFound:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"镜像未找到: {self.image}。请先运行 build_image()",
                "exit_code": -1,
                "execution_time": time.time() - start_time,
            }
        except Exception as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"执行错误: {str(e)}",
                "exit_code": -1,
                "execution_time": time.time() - start_time,
            }
