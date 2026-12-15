"""提示词加载：统一读取 prompts/ 目录下的模板文件"""
from pathlib import Path

import config_data as config

_PROMPTS_DIR = Path(config.prompts_dir)


def _load(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def load_system_prompt() -> str:
    return _load("main_prompt.txt")


def load_rag_prompt() -> str:
    return _load("rag_summarize.txt")


def load_report_prompt() -> str:
    return _load("report_prompt.txt")