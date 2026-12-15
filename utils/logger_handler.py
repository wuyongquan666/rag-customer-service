"""
日志处理：控制台 INFO + 文件 DEBUG（按天落盘 logs/agent_YYYYMMDD.log）
"""
import os
import sys

# 支持直接以脚本路径运行（python -m 方式不受影响）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import logging
from datetime import datetime
from pathlib import Path

import config_data as config

_LOG_DIR = Path(config.log_dir)
_LOG_DIR.mkdir(exist_ok=True)

logger = logging.getLogger("rag_agent")
logger.setLevel(logging.DEBUG)
logger.propagate = False

if not logger.handlers:
    _fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    _console = logging.StreamHandler()
    _console.setLevel(logging.INFO)
    _console.setFormatter(_fmt)
    logger.addHandler(_console)

    _file = logging.FileHandler(
        _LOG_DIR / f"agent_{datetime.now():%Y%m%d}.log", encoding="utf-8"
    )
    _file.setLevel(logging.DEBUG)
    _file.setFormatter(_fmt)
    logger.addHandler(_file)