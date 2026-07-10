"""
文件管理工具 - 读取、写入、修改代码文件

功能：
1. 读取代码文件
2. 写入/保存代码文件
3. 修改现有代码（基于 LLM）
4. 列出目录文件
"""
import os
from pathlib import Path
from typing import Optional


class FileManager:
    """文件管理器"""

    def __init__(self, work_dir: str = "."):
        """
        初始化文件管理器

        Args:
            work_dir: 工作目录（默认当前目录）
        """
        self.work_dir = Path(work_dir).resolve()

    def read_file(self, file_path: str) -> dict:
        """
        读取文件内容

        Args:
            file_path: 文件路径（相对于工作目录或绝对路径）

        Returns:
            {"success": bool, "content": str, "error": str}
        """
        path = self._resolve_path(file_path)

        if not path.exists():
            return {"success": False, "content": "", "error": f"文件不存在: {path}"}

        try:
            content = path.read_text(encoding="utf-8")
            return {"success": True, "content": content, "error": ""}
        except Exception as e:
            return {"success": False, "content": "", "error": f"读取失败: {str(e)}"}

    def write_file(self, file_path: str, content: str, overwrite: bool = True) -> dict:
        """
        写入文件

        Args:
            file_path: 文件路径
            content: 文件内容
            overwrite: 是否覆盖已有文件

        Returns:
            {"success": bool, "message": str}
        """
        path = self._resolve_path(file_path)

        # 检查文件是否已存在
        if path.exists() and not overwrite:
            return {"success": False, "message": f"文件已存在: {path}"}

        try:
            # 创建父目录
            path.parent.mkdir(parents=True, exist_ok=True)

            # 写入文件
            path.write_text(content, encoding="utf-8")
            return {"success": True, "message": f"✅ 文件已保存: {path}"}
        except Exception as e:
            return {"success": False, "message": f"❌ 保存失败: {str(e)}"}

    def list_files(self, directory: str = ".", pattern: str = "*") -> dict:
        """
        列出目录下的文件

        Args:
            directory: 目录路径
            pattern: 文件模式（如 "*.py"）

        Returns:
            {"success": bool, "files": list, "error": str}
        """
        dir_path = self._resolve_path(directory)

        if not dir_path.is_dir():
            return {"success": False, "files": [], "error": f"目录不存在: {dir_path}"}

        try:
            files = []
            for f in sorted(dir_path.glob(pattern)):
                if f.is_file():
                    rel_path = f.relative_to(self.work_dir)
                    size = f.stat().st_size
                    files.append({
                        "path": str(rel_path),
                        "name": f.name,
                        "size": size,
                        "size_str": self._format_size(size),
                    })
            return {"success": True, "files": files, "error": ""}
        except Exception as e:
            return {"success": False, "files": [], "error": f"列出文件失败: {str(e)}"}

    def _resolve_path(self, file_path: str) -> Path:
        """解析文件路径"""
        path = Path(file_path)
        if not path.is_absolute():
            path = self.work_dir / path
        return path.resolve()

    def _format_size(self, size: int) -> str:
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB']:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} GB"
