"""
Neuro-Pilot 日志配置模块

提供统一的日志记录器设置，支持控制台输出与日志文件切分。
"""
import sys
import logging
from pathlib import Path
from typing import Optional

from config.settings import PROJECT_ROOT


def setup_logger(
    name: str = "neuro_pilot",
    log_level: str = "INFO",
    log_file: Optional[Path] = None,
) -> logging.Logger:
    """
    配置并获取全局 Logger 实例

    Args:
        name: Logger 名称
        log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: 日志输出文件路径（可选）

    Returns:
        logging.Logger 实例
    """
    logger = logging.getLogger(name)
    level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(level)

    # 避免重复增加 handler
    if logger.handlers:
        return logger

    # 控制台 Handler (输出到 sys.stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # 文件 Handler (可选)
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(str(log_file), encoding="utf-8")
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] [%(name)s:%(filename)s:%(lineno)d] %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger


# 默认获取模块根 logger
logger = setup_logger(
    name="neuro_pilot",
    log_file=PROJECT_ROOT / "logs" / "app.log",
)
