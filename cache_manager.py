"""
cache_manager.py
====================================================

Streamlit RAG 缓存管理器

功能：
1. 保存当前 RAG 配置
2. 自动恢复 embedding / persist / collection
3. 保存聊天记录
4. 自动加载历史状态

====================================================
"""

import json
from pathlib import Path

# ====================================================
# cache directory
# ====================================================

CACHE_DIR = Path("./cache")
CACHE_DIR.mkdir(exist_ok=True)

CONFIG_PATH = CACHE_DIR / "config.json"
CHAT_PATH = CACHE_DIR / "chat_history.json"


# ====================================================
# 保存配置
# ====================================================

def save_config(config: dict):
    """
    保存 RAG 配置
    """

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


# ====================================================
# 加载配置
# ====================================================

def load_config():
    """
    加载 RAG 配置
    """

    if not CONFIG_PATH.exists():
        return None

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ====================================================
# 保存聊天记录
# ====================================================

def save_chat_history(messages: list):
    """
    保存 Streamlit messages
    """

    with open(CHAT_PATH, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)


# ====================================================
# 加载聊天记录
# ====================================================

def load_chat_history():
    """
    恢复聊天记录
    """

    if not CHAT_PATH.exists():
        return []

    with open(CHAT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ====================================================
# 清空缓存
# ====================================================

def clear_cache():
    """
    清空所有缓存
    """

    if CONFIG_PATH.exists():
        CONFIG_PATH.unlink()

    if CHAT_PATH.exists():
        CHAT_PATH.unlink()