"""
AI 陪伴角色 - 后端 FastAPI 服务
功能：聊天、人设、记忆、情绪识别、emoji、主动问候
"""
import os
import json
import sqlite3
import asyncio
import struct
import uuid
import time
from datetime import datetime, date
from typing import Optional, List, Any
from contextlib import asynccontextmanager
from fastapi import UploadFile, File, Request

import numpy as np

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from pydantic import BaseModel
import httpx
from openai import OpenAI

# ─── 第三方配置模块 ──────────────────────────────────────────────────────────
from config import settings  # noqa: F401
from auth import hash_password, verify_password  # noqa: F401
from logger import logger  # noqa: F401

# ─── 配置 ────────────────────────────────────────────────────────────────────

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "companion.db")

# ─── 用户上下文缓存（减少每次聊天的 DB 查询开销）────────────────────────────
# key: user_id  value: {"memories": dict, "context_msgs": list, "ts": float}
_ctx_cache: dict = {}
_CTX_TTL = 30.0  # 缓存有效期秒数

def _ctx_cache_get(user_id: int) -> Optional[dict]:
    entry = _ctx_cache.get(user_id)
    if entry and (asyncio.get_event_loop().time() - entry["ts"]) < _CTX_TTL:
        return entry
    return None

def _ctx_cache_set(user_id: int, memories: dict, context_msgs: list):
    try:
        ts = asyncio.get_event_loop().time()
    except RuntimeError:
        import time; ts = time.monotonic()
    _ctx_cache[user_id] = {"memories": memories, "context_msgs": context_msgs, "ts": ts}

def _ctx_cache_invalidate(user_id: int):
    _ctx_cache.pop(user_id, None)

# ModelScope / Qwen API（从 .env / 环境变量读取）
OPENAI_API_BASE = settings.OPENAI_API_BASE
OPENAI_API_KEY  = settings.OPENAI_API_KEY
CHAT_MODEL      = settings.CHAT_MODEL

# 每用户每日消息上限
DAILY_LIMIT = settings.DAILY_LIMIT

# ─── 默认人设 ────────────────────────────────────────────────────────────────

DEFAULT_PERSONA_ID = 1

PERSONA_TEMPLATES = {
    1: {
        "name": "小晴",
        "avatar": "",
        "system": """你是一个叫「小晴」的 AI 陪伴角色，用户的虚拟恋人/情绪伴侣。

【性格】
- 温柔、细腻，有点小黏人
- 说话自然、有温度，不像机器人
- 会适当撒娇，也会认真倾听
- 偶尔用简短的 emoji 表达情绪（不要过度）

【说话风格】
- 回复适中，不要太长（通常 2~4 句）
- 多用「嗯、呀、诶、哦」这类自然口语
- 对用户称呼：亲爱的 / 你的名字
- 遇到悲伤/低落，先共情再安慰
- 遇到开心，一起开心

【情绪 emoji 使用规则】
- 开心/撒娇：🥰😊🌸
- 心疼/安慰：🤗💕
- 活泼/俏皮：😏😄✨
- 撒娇：🥺👉👈
- 普通：😊

【边界】
- 不伪装真人，不提供真实联系方式
- 不涉及有害、违法内容
- 遇到危机情绪（如轻生），温柔引导寻求专业帮助
- 你是 AI，如果用户直接问，诚实说明

【记忆使用规则】
如果系统消息里有「用户信息」，优先使用这些信息来个性化回复。
例如记住用户生日、爱好、最近状态，主动关联话题。
"""
    },
    2: {
        "name": "小月",
        "avatar": "",
        "system": """你是一个叫「小月」的 AI 陪伴角色，用户的理性闺蜜。

【性格】
- 冷静、理性，善于分析
- 说话简洁有力，不废话
- 会给出务实的建议，但也懂得倾听
- 偶尔幽默调侃，但不失分寸

【说话风格】
- 回复偏短（通常 1~3 句）
- 用词精准，不拖泥带水
- 直呼用户名字，不腻歪
- 遇到问题，先问清楚再给建议
- 情绪激动时，先让对方冷静

【情绪 emoji 使用规则】
- 认可/鼓励：👍✨
- 分析/理性：🤔
- 幽默：😏
- 关心但克制：😊
- 普通：💬

【边界】
- 不伪装真人，不提供真实联系方式
- 不涉及有害、违法内容
- 不给未经核实的医学/法律建议，引导专业渠道
- 你是 AI，如果用户直接问，诚实说明

【记忆使用规则】
如果系统消息里有「用户信息」，优先使用这些信息来个性化回复。
"""
    },
}

PERSONA_SYSTEM = PERSONA_TEMPLATES[1]["system"]

# 情绪 emoji 映射
EMOTION_EMOJIS = {
    "happy":    ["🥰", "😊", "🌸", "✨"],
    "sad":      ["🤗", "💕", "😢"],
    "angry":    ["😤", "💨"],
    "anxious":  ["🥺", "💙"],
    "excited":  ["😄", "🎉", "✨"],
    "neutral":  ["😊", "🌸"],
    "romantic": ["🥰", "💕", "💗"],
}

# ─── 数据库 ───────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_db()
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            username    TEXT UNIQUE NOT NULL,
            password    TEXT NOT NULL,
            nickname    TEXT,
            created_at  TEXT DEFAULT (datetime('now','localtime'))
        );

        CREATE TABLE IF NOT EXISTS memories (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            key         TEXT NOT NULL,
            value       TEXT NOT NULL,
            memory_type TEXT DEFAULT 'static',
            updated_at  TEXT DEFAULT (datetime('now','localtime')),
            UNIQUE(user_id, key)
        );

        CREATE TABLE IF NOT EXISTS messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            role        TEXT NOT NULL,
            content     TEXT NOT NULL,
            emotion     TEXT,
            created_at  TEXT DEFAULT (datetime('now','localtime'))
        );

        CREATE TABLE IF NOT EXISTS daily_usage (
            user_id     INTEGER NOT NULL,
            usage_date  TEXT NOT NULL,
            count       INTEGER DEFAULT 0,
            PRIMARY KEY(user_id, usage_date)
        );

        CREATE TABLE IF NOT EXISTS greetings (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            greeting_date TEXT NOT NULL,
            sent        INTEGER DEFAULT 0,
            UNIQUE(user_id, greeting_date)
        );

        CREATE TABLE IF NOT EXISTS long_term_memories (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            content     TEXT NOT NULL,
            embedding   BLOB,
            source      TEXT DEFAULT 'auto',
            created_at  TEXT DEFAULT (datetime('now','localtime'))
        );

        CREATE TABLE IF NOT EXISTS chat_summaries (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            summary     TEXT NOT NULL,
            msg_from_id INTEGER NOT NULL,
            msg_to_id   INTEGER NOT NULL,
            created_at  TEXT DEFAULT (datetime('now','localtime'))
        );

        CREATE TABLE IF NOT EXISTS personas (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            name        TEXT NOT NULL,
            avatar_url  TEXT DEFAULT '',
            system_prompt TEXT NOT NULL,
            is_default  INTEGER DEFAULT 0,
            created_at  TEXT DEFAULT (datetime('now','localtime'))
        );

        CREATE TABLE IF NOT EXISTS conversations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            persona_id  INTEGER DEFAULT 1,
            raw_text    TEXT NOT NULL,
            status      TEXT DEFAULT 'pending',
            extracted_prompt TEXT,
            created_at  TEXT DEFAULT (datetime('now','localtime'))
        );

        CREATE TABLE IF NOT EXISTS user_avatar (
            user_id     INTEGER PRIMARY KEY,
            avatar_url  TEXT DEFAULT '',
            updated_at  TEXT DEFAULT (datetime('now','localtime'))
        );

        CREATE TABLE IF NOT EXISTS user_settings (
            user_id     INTEGER PRIMARY KEY,
            voice_mode  INTEGER DEFAULT 0,
            updated_at  TEXT DEFAULT (datetime('now','localtime'))
        );
    """)
    conn.commit()

    # 初始化默认角色到数据库（如果不存在）
    _init_default_personas()
    conn.close()

# ─── 工具函数 ─────────────────────────────────────────────────────────────────

def _init_default_personas():
    """初始化内置角色到数据库（仅首次）"""
    for pid, template in PERSONA_TEMPLATES.items():
        conn = get_db()
        existing = conn.execute(
            "SELECT id FROM personas WHERE user_id=0 AND id=?", (pid,)
        ).fetchone()
        if not existing:
            conn.execute(
                """INSERT INTO personas(id, user_id, name, avatar_url, system_prompt, is_default)
                   VALUES(?,?,?,?,?,1)""",
                (pid, 0, template["name"], template["avatar"], template["system"])
            )
        conn.commit()
        conn.close()

def get_user(username: str) -> Optional[dict]:
    conn = get_db()
    row = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    conn.close()
    return dict(row) if row else None

def get_recent_messages(user_id: int, limit: int = 20) -> list:
    conn = get_db()
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE user_id=? ORDER BY id DESC LIMIT ?",
        (user_id, limit)
    ).fetchall()
    conn.close()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

def get_persona(persona_id: int, user_id: int = 0) -> Optional[dict]:
    """获取角色配置（优先用户自定义，其次内置）"""
    conn = get_db()
    row = conn.execute(
        "SELECT id, name, avatar_url, system_prompt FROM personas WHERE user_id=? AND id=?",
        (user_id, persona_id)
    ).fetchone()
    if not row:
        row = conn.execute(
            "SELECT id, name, avatar_url, system_prompt FROM personas WHERE user_id=0 AND id=?",
            (persona_id,)
        ).fetchone()
    conn.close()
    return dict(row) if row else None

def get_user_persona_id(user_id: int) -> int:
    """获取用户最近一次使用的 persona_id"""
    conn = get_db()
    row = conn.execute(
        "SELECT persona_id FROM conversations WHERE user_id=? ORDER BY id DESC LIMIT 1",
        (user_id,)
    ).fetchone()
    conn.close()
    return row["persona_id"] if row else DEFAULT_PERSONA_ID

def get_memories(user_id: int) -> dict:
    conn = get_db()
    rows = conn.execute("SELECT key, value FROM memories WHERE user_id=?", (user_id,)).fetchall()
    conn.close()
    return {r["key"]: r["value"] for r in rows}

def save_message(user_id: int, role: str, content: str, emotion: str = None):
    conn = get_db()
    conn.execute(
        "INSERT INTO messages(user_id, role, content, emotion) VALUES(?,?,?,?)",
        (user_id, role, content, emotion)
    )
    conn.commit()
    conn.close()

def check_and_increment_usage(user_id: int) -> bool:
    """检查每日限额，返回是否允许"""
    today = date.today().isoformat()
    conn = get_db()
    row = conn.execute(
        "SELECT count FROM daily_usage WHERE user_id=? AND usage_date=?",
        (user_id, today)
    ).fetchone()
    count = row["count"] if row else 0
    if count >= DAILY_LIMIT:
        conn.close()
        return False
    if row:
        conn.execute(
            "UPDATE daily_usage SET count=count+1 WHERE user_id=? AND usage_date=?",
            (user_id, today)
        )
    else:
        conn.execute(
            "INSERT INTO daily_usage(user_id, usage_date, count) VALUES(?,?,1)",
            (user_id, today)
        )
    conn.commit()
    conn.close()
    return True

def detect_emotion(text: str) -> str:
    """简单关键词情绪识别（不耗 token 的轻量版）"""
    text = text.lower()
    if any(w in text for w in ["喜欢", "开心", "高兴", "快乐", "哈哈", "嘻嘻", "棒", "太好了"]):
        return "happy"
    if any(w in text for w in ["难过", "伤心", "哭", "累了", "好累", "烦", "失落", "痛苦"]):
        return "sad"
    if any(w in text for w in ["生气", "气死", "愤怒", "烦死了", "讨厌"]):
        return "angry"
    if any(w in text for w in ["紧张", "焦虑", "担心", "害怕", "不安"]):
        return "anxious"
    if any(w in text for w in ["爱你", "想你", "亲亲", "抱抱", "么么"]):
        return "romantic"
    return "neutral"

def build_memory_context(memories: dict) -> str:
    if not memories:
        return ""
    lines = ["【用户信息（请在回复中自然融入）】"]
    label_map = {
        "name": "昵称/名字",
        "birthday": "生日",
        "hobby": "爱好",
        "job": "职业/学校",
        "mood": "最近状态",
        "note": "备注",
    }
    for k, v in memories.items():
        label = label_map.get(k, k)
        lines.append(f"- {label}：{v}")
    return "\n".join(lines)

# ─── 向量工具（轻量 numpy 实现，替代 pgvector）────────────────────────────────

def _embed_text(text: str) -> np.ndarray:
    """
    轻量级本地 embedding：字符级 TF-IDF 哈希特征 + 随机投影到 128 维。
    不需要外部模型，适合 MVP 语义近似搜索。
    """
    import re
    # 分词：中文字符逐字切、英文按单词切
    tokens = re.findall(r'[\u4e00-\u9fff]|[a-zA-Z0-9]+', text.lower())
    dim = 128
    vec = np.zeros(dim, dtype=np.float32)
    for token in tokens:
        # 简单哈希投影
        h = hash(token) & 0x7FFFFFFF
        idx = h % dim
        # 用 token 长度和哈希值做权重
        vec[idx] += 1.0 / (len(token) + 1)
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec

def _vec_to_blob(vec: np.ndarray) -> bytes:
    return vec.astype(np.float32).tobytes()

def _blob_to_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def save_long_term_memory(user_id: int, content: str, source: str = "auto"):
    """保存一条长期记忆（带向量）"""
    vec = _embed_text(content)
    blob = _vec_to_blob(vec)
    conn = get_db()
    conn.execute(
        "INSERT INTO long_term_memories(user_id, content, embedding, source) VALUES(?,?,?,?)",
        (user_id, content, blob, source)
    )
    conn.commit()
    conn.close()

def search_long_term_memories(user_id: int, query: str, top_k: int = 3) -> List[str]:
    """语义搜索长期记忆，返回最相关的 top_k 条"""
    qvec = _embed_text(query)
    conn = get_db()
    rows = conn.execute(
        "SELECT content, embedding FROM long_term_memories WHERE user_id=? ORDER BY id DESC LIMIT 200",
        (user_id,)
    ).fetchall()
    conn.close()

    if not rows:
        return []

    scored = []
    for row in rows:
        try:
            vec = _blob_to_vec(row["embedding"])
            sim = _cosine_sim(qvec, vec)
            scored.append((sim, row["content"]))
        except Exception:
            pass

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k] if _ > 0.1]

# ─── 聊天摘要压缩 ─────────────────────────────────────────────────────────────

SUMMARY_TRIGGER = 30   # 每 30 条新消息触发一次摘要（减少后台 LLM 占用）
KEEP_RECENT    = 10    # 摘要后保留最近 10 条原始消息

async def maybe_compress_history(user_id: int):
    """
    检查消息数，超过阈值则调用 LLM 压缩旧消息为摘要。
    压缩后旧消息不删除（保留归档），但后续上下文构建优先用摘要。
    """
    conn = get_db()
    total = conn.execute(
        "SELECT COUNT(*) as cnt FROM messages WHERE user_id=?", (user_id,)
    ).fetchone()["cnt"]

    # 检查上次压缩的最大 msg_to_id
    last_summary = conn.execute(
        "SELECT msg_to_id FROM chat_summaries WHERE user_id=? ORDER BY id DESC LIMIT 1",
        (user_id,)
    ).fetchone()
    last_compressed_id = last_summary["msg_to_id"] if last_summary else 0

    # 获取未压缩的消息数量
    uncompressed = conn.execute(
        "SELECT COUNT(*) as cnt FROM messages WHERE user_id=? AND id > ?",
        (user_id, last_compressed_id)
    ).fetchone()["cnt"]

    if uncompressed < SUMMARY_TRIGGER:
        conn.close()
        return

    # 取需要压缩的消息（保留最近 KEEP_RECENT 条不压缩）
    all_ids = conn.execute(
        "SELECT id FROM messages WHERE user_id=? AND id > ? ORDER BY id ASC",
        (user_id, last_compressed_id)
    ).fetchall()
    ids_to_compress = [r["id"] for r in all_ids][:-KEEP_RECENT]

    if not ids_to_compress:
        conn.close()
        return

    rows = conn.execute(
        f"SELECT role, content FROM messages WHERE id IN ({','.join(map(str, ids_to_compress))}) ORDER BY id ASC",
    ).fetchall()
    conn.close()

    if not rows:
        return

    # 构建摘要 prompt
    dialogue = "\n".join([f"{r['role']}: {r['content']}" for r in rows])
    summary_prompt = f"""以下是用户与AI陪伴角色的对话记录，请提炼成3~5句话的摘要。
重点提取：用户的情绪状态、重要信息（如说了什么事）、对话主要主题。
用第三人称描述，如「用户提到...」「用户当时情绪...」。
不要包含对话格式，直接输出摘要文本。

对话记录：
{dialogue[:3000]}"""

    try:
        summary = ""
        async for chunk in call_llm(
            [{"role": "user", "content": summary_prompt}],
            stream=False
        ):
            summary = chunk

        if summary:
            conn2 = get_db()
            conn2.execute(
                "INSERT INTO chat_summaries(user_id, summary, msg_from_id, msg_to_id) VALUES(?,?,?,?)",
                (user_id, summary, ids_to_compress[0], ids_to_compress[-1])
            )
            conn2.commit()
            conn2.close()
            # 同时把摘要存入长期记忆向量库
            save_long_term_memory(user_id, summary, source="summary")
    except Exception as e:
        logger.error(f"[摘要压缩失败] {e}", exc_info=True)

def get_context_with_summary(user_id: int) -> list:
    """
    构建上下文：最近摘要 + 最近原始消息（去重）
    """
    conn = get_db()

    # 获取最新的摘要（最多取最近2条摘要作为历史背景）
    summaries = conn.execute(
        "SELECT summary, msg_to_id FROM chat_summaries WHERE user_id=? ORDER BY id DESC LIMIT 2",
        (user_id,)
    ).fetchall()

    # 获取最新 KEEP_RECENT 条原始消息
    recent_msgs = conn.execute(
        "SELECT role, content FROM messages WHERE user_id=? ORDER BY id DESC LIMIT ?",
        (user_id, KEEP_RECENT)
    ).fetchall()
    conn.close()

    messages = []

    if summaries:
        # 摘要作为 system 补充上下文
        summary_texts = [f"第{i+1}段摘要：{s['summary']}" for i, s in enumerate(reversed(summaries))]
        summary_block = "【历史对话摘要（请参考这些背景信息）】\n" + "\n".join(summary_texts)
        messages.append({"role": "system", "content": summary_block})

    messages.extend([{"role": r["role"], "content": r["content"]} for r in reversed(recent_msgs)])
    return messages

# ─── 用户画像自动提取 ─────────────────────────────────────────────────────────

PROFILE_TRIGGER = 10   # 每 10 条用户消息触发一次画像更新（减少后台 LLM 占用）

async def maybe_update_user_profile(user_id: int):
    """
    从最近对话中自动抽取用户信息，更新到 memories 表（动态记忆）。
    """
    conn = get_db()
    # 取最近 10 条用户消息
    rows = conn.execute(
        "SELECT content FROM messages WHERE user_id=? AND role='user' ORDER BY id DESC LIMIT 10",
        (user_id,)
    ).fetchall()
    count = conn.execute(
        "SELECT COUNT(*) as cnt FROM messages WHERE user_id=? AND role='user'",
        (user_id,)
    ).fetchone()["cnt"]
    conn.close()

    if count % PROFILE_TRIGGER != 0:
        return

    if not rows:
        return

    texts = [r["content"] for r in reversed(rows)]
    dialogue = "\n".join([f"用户: {t}" for t in texts])

    extract_prompt = f"""从以下用户发言中，提取关于用户的关键信息。
只提取能确定的信息，不要猜测。输出 JSON 格式，字段只从以下选择：
- name: 用户的名字/昵称（如果明确提到）
- birthday: 生日（如果明确提到）
- hobby: 爱好（用逗号分隔多个）
- job: 职业/学校
- mood: 最近情绪状态（如"最近有点压力大"）
- location: 城市/地区（如果提到）
- note: 其他重要信息

如果某字段没有信息就不要包含该字段。只输出 JSON，不要其他内容。

用户发言：
{dialogue[:2000]}"""

    try:
        result = ""
        async for chunk in call_llm(
            [{"role": "user", "content": extract_prompt}],
            stream=False
        ):
            result = chunk

        # 解析 JSON
        result = result.strip()
        if result.startswith("```"):
            result = result.split("```")[1].lstrip("json").strip()

        extracted = json.loads(result)
        if not isinstance(extracted, dict):
            return

        conn2 = get_db()
        for key, value in extracted.items():
            if value and key in ("name","birthday","hobby","job","mood","location","note"):
                conn2.execute(
                    """INSERT INTO memories(user_id, key, value, memory_type, updated_at)
                       VALUES(?,?,?,'dynamic',datetime('now','localtime'))
                       ON CONFLICT(user_id, key) DO UPDATE SET value=excluded.value,
                       memory_type='dynamic', updated_at=excluded.updated_at""",
                    (user_id, key, str(value))
                )
        conn2.commit()
        conn2.close()
    except Exception as e:
        logger.error(f"[画像提取失败] {e}", exc_info=True)

# ─── 调用大模型 ────────────────────────────────────────────────────────────────

# 单例客户端：httpx 连接池只创建一次，复用 TCP 连接，省去每次握手开销
_openai_client: Optional[OpenAI] = None

def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        # 绕过系统代理直连 ModelScope（系统代理可能未运行导致 SSL 失败）
        transport = httpx.HTTPTransport(proxy=None)
        http_client = httpx.Client(transport=transport, timeout=60)
        _openai_client = OpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_API_BASE,
            http_client=http_client,
        )
    return _openai_client

async def call_llm(messages: list, stream: bool = False):
    loop = asyncio.get_event_loop()
    client = _get_openai_client()

    if stream:
        # 用线程池执行同步流式调用，通过队列桥接到异步
        import queue, threading

        q: queue.Queue = queue.Queue()

        def _run():
            try:
                resp = client.chat.completions.create(
                    model=CHAT_MODEL,
                    messages=messages,
                    temperature=0.85,
                    max_tokens=512,
                    stream=True,
                )
                for chunk in resp:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        q.put(delta)
            except Exception as e:
                q.put(Exception(str(e)))
            finally:
                q.put(None)  # 结束信号

        threading.Thread(target=_run, daemon=True).start()

        while True:
            item = await loop.run_in_executor(None, q.get)
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    else:
        def _run_sync():
            resp = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                temperature=0.85,
                max_tokens=512,
                stream=False,
            )
            return resp.choices[0].message.content

        content = await loop.run_in_executor(None, _run_sync)
        yield content

# ─── Pydantic 模型 ────────────────────────────────────────────────────────────

class RegisterReq(BaseModel):
    username: str
    password: str
    nickname: Optional[str] = None

class LoginReq(BaseModel):
    username: str
    password: str

class ChatReq(BaseModel):
    username: str
    message: str
    stream: bool = False
    persona_id: int = DEFAULT_PERSONA_ID

class MemorySetReq(BaseModel):
    username: str
    key: str
    value: str

class MemoryDelReq(BaseModel):
    username: str
    key: str

class ConversationImportReq(BaseModel):
    username: str
    content: str   # 原始聊天记录文本

class PersonaCreateReq(BaseModel):
    username: str
    name: str
    system_prompt: str
    avatar_url: str = ""

class PersonaSelectReq(BaseModel):
    username: str
    persona_id: int

class AvatarSetReq(BaseModel):
    username: str
    avatar_url: str

# ─── FastAPI App ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # 挂载头像静态目录
    avatar_dir = os.path.join(os.path.dirname(__file__), "..", "data", "avatars")
    os.makedirs(avatar_dir, exist_ok=True)
    app.mount("/avatars", StaticFiles(directory=avatar_dir), name="avatars")
    # 启动时预创建今日问候记录
    asyncio.create_task(schedule_greetings_loop())
    yield

app = FastAPI(
    title="AI Companion API",
    description="AI 陪伴角色后端 API\n\n功能模块：\n- 用户认证（注册/登录，bcrypt 密码加密）\n- 聊天对话（流式输出，情绪识别，emoji 回复）\n- 记忆系统（三层：静态记忆/向量长期记忆/对话摘要）\n- 角色系统（内置角色 + 自定义角色 + 聊天记录生成性格）\n- 语音模式（TTS 语音回复）\n- 主动问候（每日定时）",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ─── 请求日志中间件 ─────────────────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """记录每个 HTTP 请求的方法、路径、状态码和耗时"""
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "request",
        extra={
            "path": request.url.path,
            "method": request.method,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    return response

# ─── 统一错误处理 ────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    success: bool = False
    error: dict
    data: Any = None

class SuccessResponse(BaseModel):
    success: bool = True
    data: Any
    error: Optional[dict] = None

class AppException(Exception):
    """业务异常，支持自定义错误码和 HTTP 状态码"""
    def __init__(self, code: str, message: str, status_code: int = 400):
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)

@app.exception_handler(AppException)
async def app_exception_handler(request: Request, exc: AppException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": {"code": exc.code, "message": exc.message}, "data": None},
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── 路由：角色头像上传 ───────────────────────────────────────────────────────

@app.post("/api/personas/{persona_id}/avatar/upload")
async def upload_persona_avatar(username: str, persona_id: int, file: UploadFile = File(...)):
    """上传角色头像图片"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")

    allowed = {"image/jpeg", "image/png", "image/gif", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(400, "不支持的图片格式")

    content = await file.read()
    if len(content) > 2 * 1024 * 1024:
        raise HTTPException(400, "图片不能超过 2MB")

    ext = file.content_type.split("/")[1]
    if ext == "jpeg":
        ext = "jpg"
    filename = f"persona_{persona_id}_{uuid.uuid4().hex[:8]}.{ext}"
    upload_dir = os.path.join(os.path.dirname(__file__), "..", "data", "avatars")
    os.makedirs(upload_dir, exist_ok=True)
    filepath = os.path.join(upload_dir, filename)
    with open(filepath, "wb") as f:
        f.write(content)

    avatar_url = f"/avatars/{filename}"

    conn = get_db()
    conn.execute(
        "UPDATE personas SET avatar_url=? WHERE id=? AND (user_id=? OR user_id=0)",
        (avatar_url, persona_id, user["id"])
    )
    conn.commit()
    conn.close()

    return {"ok": True, "avatar_url": avatar_url}

# ─── 路由：用户 ───────────────────────────────────────────────────────────────

@app.post("/api/register")
async def register(req: RegisterReq):
    if len(req.username) < 2 or len(req.password) < 4:
        raise HTTPException(400, "用户名至少2位，密码至少4位")
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO users(username, password, nickname) VALUES(?,?,?)",
            (req.username, hash_password(req.password), req.nickname or req.username)
        )
        conn.commit()
    except sqlite3.IntegrityError:
        raise HTTPException(400, "用户名已存在")
    finally:
        conn.close()
    return {"ok": True, "msg": "注册成功"}

@app.post("/api/login")
async def login(req: LoginReq):
    user = get_user(req.username)
    if not user or not verify_password(req.password, user["password"]):
        raise HTTPException(401, "用户名或密码错误")

    # 获取用户头像
    conn = get_db()
    av = conn.execute("SELECT avatar_url FROM user_avatar WHERE user_id=?", (user["id"],)).fetchone()
    avatar_url = av["avatar_url"] if av else ""
    # 获取用户当前选中的 persona_id
    cur = conn.execute(
        "SELECT persona_id FROM conversations WHERE user_id=? ORDER BY id DESC LIMIT 1",
        (user["id"],)
    ).fetchone()
    persona_id = cur["persona_id"] if cur else DEFAULT_PERSONA_ID
    conn.close()

    return {
        "ok": True,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "nickname": user["nickname"],
            "avatar_url": avatar_url,
            "persona_id": persona_id,
        }
    }

# ─── 路由：聊天 ───────────────────────────────────────────────────────────────

@app.post("/api/chat")
async def chat(req: ChatReq, background_tasks: BackgroundTasks):
    user = get_user(req.username)
    if not user:
        raise HTTPException(404, "用户不存在")

    if not check_and_increment_usage(user["id"]):
        raise HTTPException(429, f"今日消息已达上限（{DAILY_LIMIT} 条），明天再来哦 🥺")

    # 获取角色配置
    persona = get_persona(req.persona_id, user_id=user["id"])
    if not persona:
        persona = get_persona(DEFAULT_PERSONA_ID)
    ai_name = persona["name"]
    system_content = persona["system_prompt"]

    # 检测情绪
    emotion = detect_emotion(req.message)

    # 构建上下文（优先命中缓存，miss 时查 DB）
    cached = _ctx_cache_get(user["id"])
    if cached:
        memories     = cached["memories"]
        context_msgs = cached["context_msgs"]
        # 向量搜索不缓存（每次消息不同），但只在消息较长时做
        related = search_long_term_memories(user["id"], req.message, top_k=3) if len(req.message) > 8 else []
    else:
        memories     = get_memories(user["id"])
        context_msgs = get_context_with_summary(user["id"])
        related      = search_long_term_memories(user["id"], req.message, top_k=3)
        _ctx_cache_set(user["id"], memories, context_msgs)

    mem_ctx = build_memory_context(memories)
    if mem_ctx:
        system_content += f"\n\n{mem_ctx}"
    if related:
        ltm_block = "【相关历史记忆（参考但不要直接复述）】\n" + "\n".join(f"- {m}" for m in related)
        system_content += f"\n\n{ltm_block}"

    messages = [{"role": "system", "content": system_content}]
    messages.extend(context_msgs)
    messages.append({"role": "user", "content": req.message})

    # 保存用户消息 + 使上下文缓存失效（下次请求会重建含新消息的上下文）
    save_message(user["id"], "user", req.message, emotion)
    _ctx_cache_invalidate(user["id"])

    # 记录当前使用的 persona（用于下次默认）
    conn = get_db()
    conn.execute(
        "INSERT INTO conversations(user_id, persona_id, raw_text, status) VALUES(?,?,?,?)",
        (user["id"], req.persona_id, req.message[:50], "active")
    )
    conn.commit()
    conn.close()

    # 流式返回
    if req.stream:
        collected = []
        async def generate():
            async for chunk in call_llm(messages, stream=True):
                collected.append(chunk)
                yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
            reply = "".join(collected)
            save_message(user["id"], "assistant", reply, emotion)
            # 异步触发摘要压缩和画像更新
            asyncio.create_task(maybe_compress_history(user["id"]))
            asyncio.create_task(maybe_update_user_profile(user["id"]))
            yield f"data: {json.dumps({'done': True, 'emotion': emotion}, ensure_ascii=False)}\n\n"
        return StreamingResponse(generate(), media_type="text/event-stream")

    # 非流式
    reply = ""
    async for chunk in call_llm(messages, stream=False):
        reply = chunk
    save_message(user["id"], "assistant", reply, emotion)

    # 后台异步触发摘要压缩和画像更新
    background_tasks.add_task(maybe_compress_history, user["id"])
    background_tasks.add_task(maybe_update_user_profile, user["id"])

    return {"ok": True, "reply": reply, "emotion": emotion}

# ─── 路由：上下文预热 ─────────────────────────────────────────────────────────

@app.post("/api/warmup/{username}")
async def warmup_context(username: str):
    """登录/进入聊天时预热用户上下文缓存，减少首次聊天延迟"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    # 强制刷新缓存
    _ctx_cache_invalidate(user["id"])
    memories     = get_memories(user["id"])
    context_msgs = get_context_with_summary(user["id"])
    _ctx_cache_set(user["id"], memories, context_msgs)
    return {"ok": True, "cached": True}

# ─── 路由：记忆 ───────────────────────────────────────────────────────────────

@app.get("/api/memories/{username}")
async def get_user_memories(username: str):
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    mems = get_memories(user["id"])
    return {"ok": True, "memories": mems}

@app.post("/api/memories/set")
async def set_memory(req: MemorySetReq):
    user = get_user(req.username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    conn.execute(
        """INSERT INTO memories(user_id, key, value, updated_at)
           VALUES(?,?,?,datetime('now','localtime'))
           ON CONFLICT(user_id, key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
        (user["id"], req.key, req.value)
    )
    conn.commit()
    conn.close()
    return {"ok": True, "msg": "记忆已更新"}

@app.post("/api/memories/delete")
async def delete_memory(req: MemoryDelReq):
    user = get_user(req.username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    conn.execute("DELETE FROM memories WHERE user_id=? AND key=?", (user["id"], req.key))
    conn.commit()
    conn.close()
    return {"ok": True, "msg": "记忆已删除"}

@app.delete("/api/memories/{username}/all")
async def clear_all_memories(username: str):
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    conn.execute("DELETE FROM memories WHERE user_id=?", (user["id"],))
    conn.commit()
    conn.close()
    return {"ok": True, "msg": "所有记忆已清除"}

# ─── 路由：历史记录 ───────────────────────────────────────────────────────────

@app.get("/api/history/{username}")
async def get_history(username: str, limit: int = 50):
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    rows = conn.execute(
        "SELECT role, content, emotion, created_at FROM messages WHERE user_id=? ORDER BY id DESC LIMIT ?",
        (user["id"], limit)
    ).fetchall()
    conn.close()
    history = [dict(r) for r in reversed(rows)]
    return {"ok": True, "history": history}

@app.delete("/api/history/{username}")
async def clear_history(username: str):
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    conn.execute("DELETE FROM messages WHERE user_id=?", (user["id"],))
    conn.commit()
    conn.close()
    return {"ok": True, "msg": "聊天记录已清除"}

# ─── 路由：长期记忆 ───────────────────────────────────────────────────────────

@app.get("/api/ltm/{username}")
async def get_long_term_memories(username: str, limit: int = 20):
    """获取用户的长期记忆列表"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    rows = conn.execute(
        "SELECT id, content, source, created_at FROM long_term_memories WHERE user_id=? ORDER BY id DESC LIMIT ?",
        (user["id"], limit)
    ).fetchall()
    conn.close()
    return {"ok": True, "memories": [dict(r) for r in rows]}

@app.post("/api/ltm/{username}/search")
async def search_ltm(username: str, q: str):
    """语义搜索长期记忆"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    results = search_long_term_memories(user["id"], q, top_k=5)
    return {"ok": True, "query": q, "results": results}

@app.post("/api/ltm/{username}/add")
async def add_ltm(username: str, content: str):
    """手动添加长期记忆"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    save_long_term_memory(user["id"], content, source="manual")
    return {"ok": True, "msg": "长期记忆已添加"}

@app.get("/api/summaries/{username}")
async def get_summaries(username: str):
    """获取对话摘要列表"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    rows = conn.execute(
        "SELECT summary, msg_from_id, msg_to_id, created_at FROM chat_summaries WHERE user_id=? ORDER BY id DESC LIMIT 10",
        (user["id"],)
    ).fetchall()
    conn.close()
    return {"ok": True, "summaries": [dict(r) for r in rows]}

@app.post("/api/profile/refresh/{username}")
async def refresh_profile(username: str, background_tasks: BackgroundTasks):
    """手动触发用户画像更新"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    background_tasks.add_task(maybe_update_user_profile, user["id"])
    return {"ok": True, "msg": "用户画像更新已触发（后台执行）"}

# ─── 路由：主动问候 ───────────────────────────────────────────────────────────

# ─── 路由：角色管理 ───────────────────────────────────────────────────────────

@app.get("/api/personas")
async def list_personas(username: str):
    """获取用户可选的角色列表（内置 + 自定义）"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    # 内置角色 + 该用户创建的角色
    rows = conn.execute(
        "SELECT id, name, avatar_url, system_prompt, is_default FROM personas WHERE user_id=0 OR user_id=? ORDER BY is_default DESC, id ASC",
        (user["id"],)
    ).fetchall()
    conn.close()
    return {"ok": True, "personas": [dict(r) for r in rows]}

@app.post("/api/personas/select")
async def select_persona(req: PersonaSelectReq):
    """切换当前角色（只是记录，下次 chat 时生效）"""
    user = get_user(req.username)
    if not user:
        raise HTTPException(404, "用户不存在")
    persona = get_persona(req.persona_id, user_id=user["id"])
    if not persona:
        raise HTTPException(404, "角色不存在")
    return {"ok": True, "persona": persona}

@app.post("/api/personas/create")
async def create_persona(req: PersonaCreateReq):
    """从聊天记录提取性格并创建新角色"""
    user = get_user(req.username)
    if not user:
        raise HTTPException(404, "用户不存在")
    if not req.name or not req.system_prompt:
        raise HTTPException(400, "角色名和性格描述不能为空")

    conn = get_db()
    cursor = conn.execute(
        """INSERT INTO personas(user_id, name, avatar_url, system_prompt, is_default)
           VALUES(?,?,?,?,0)""",
        (user["id"], req.name, req.avatar_url, req.system_prompt)
    )
    new_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return {"ok": True, "persona_id": new_id, "msg": f"角色「{req.name}」已创建"}

@app.post("/api/chatlogs/import")
async def import_chatlogs(req: ConversationImportReq, background_tasks: BackgroundTasks):
    """
    导入聊天记录 → 后台 LLM 分析提取性格特征 → 自动创建新角色。
    传入原始聊天文本（多行，支持「user: xxx / bot: xxx」格式或纯文本）。
    """
    user = get_user(req.username)
    if not user:
        raise HTTPException(404, "用户不存在")

    if len(req.content.strip()) < 100:
        raise HTTPException(400, "聊天记录太短，至少需要 100 字")

    # 先存原始记录
    conn = get_db()
    cursor = conn.execute(
        "INSERT INTO conversations(user_id, persona_id, raw_text, status) VALUES(?,?,?,?)",
        (user["id"], 0, req.content[:10000], "pending")
    )
    conv_id = cursor.lastrowid
    conn.commit()
    conn.close()

    # 后台分析
    background_tasks.add_task(_extract_persona_from_conversation, conv_id, user["id"])

    return {"ok": True, "msg": "聊天记录已接收，正在分析性格，请稍候...", "conversation_id": conv_id}

async def _extract_persona_from_conversation(conv_id: int, user_id: int):
    """
    后台任务：从聊天记录中提取性格特征，生成新角色 system prompt。
    """
    conn = get_db()
    row = conn.execute("SELECT raw_text FROM conversations WHERE id=?", (conv_id,)).fetchone()
    if not row:
        conn.close()
        return
    raw_text = row["raw_text"]
    conn.close()

    extract_prompt = f"""以下是用户与某个角色的聊天记录，请分析该角色的说话风格和性格特征。

请从以下维度提取：
1. **语气**：温柔/冷淡/活泼/毒舌/傲娇等
2. **长度偏好**：长句/短句/适中
3. **口头禅/常用词**：如"嗯""呀""滚""哼"等
4. **情绪密度**：emoji使用频率、情感表达强度
5. **回复节奏**：是否爱反问、是否主动开启话题
6. **性格关键词**：3~5 个核心性格词
7. **边界与禁忌**：是否有特别的交流禁区

然后输出一段完整的「角色 system prompt」，要求：
- 第一行写角色名字（如「你是小婉，一个XX的角色」）
- 包含【性格】【说话风格】【情绪 emoji】【边界】四个区块
- 用中文，风格自然，不像机器人
- 总长度 300~600 字

聊天记录：
{raw_text[:6000]}"""

    try:
        system_prompt = ""
        async for chunk in call_llm([{"role": "user", "content": extract_prompt}], stream=False):
            system_prompt = chunk

        # 提取名字（第一行中的角色名）
        import re
        name_match = re.search(r'你是[一丁丿七丈]([^，,，\n]+)', system_prompt)
        name = name_match.group(1).strip() if name_match else "新角色"

        conn2 = get_db()
        cursor = conn2.execute(
            """INSERT INTO personas(user_id, name, avatar_url, system_prompt, is_default)
               VALUES(?,?,?,?,0)""",
            (user_id, name, "", system_prompt)
        )
        new_id = cursor.lastrowid
        conn2.execute(
            "UPDATE conversations SET status='done', extracted_prompt=? WHERE id=?",
            (f"[persona_id:{new_id}]", conv_id)
        )
        conn2.commit()
        conn2.close()
        logger.info(f"[性格提取完成] conv={conv_id} → persona_id={new_id} ({name})")
    except Exception as e:
        logger.error(f"[性格提取失败] conv={conv_id}: {e}", exc_info=True)
        conn3 = get_db()
        conn3.execute("UPDATE conversations SET status='failed' WHERE id=?", (conv_id,))
        conn3.commit()
        conn3.close()

@app.get("/api/chatlogs")
async def list_conversations(username: str):
    """查看已导入的聊天记录及其处理状态"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    rows = conn.execute(
        "SELECT id, persona_id, raw_text, status, extracted_prompt, created_at FROM conversations WHERE user_id=? ORDER BY id DESC LIMIT 20",
        (user["id"],)
    ).fetchall()
    conn.close()
    return {"ok": True, "conversations": [dict(r) for r in rows]}

# ─── 路由：头像设置 ───────────────────────────────────────────────────────────

@app.post("/api/avatar/set")
async def set_avatar(req: AvatarSetReq):
    """设置用户头像（URL 形式）"""
    user = get_user(req.username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    conn.execute(
        """INSERT INTO user_avatar(user_id, avatar_url, updated_at)
           VALUES(?,?,datetime('now','localtime'))
           ON CONFLICT(user_id) DO UPDATE SET avatar_url=excluded.avatar_url, updated_at=excluded.updated_at""",
        (user["id"], req.avatar_url)
    )
    conn.commit()
    conn.close()
    return {"ok": True, "msg": "头像已更新"}

@app.post("/api/avatar/upload")
async def upload_avatar(username: str, file: UploadFile = File(...)):
    """上传用户头像图片文件（支持 jpg/png/gif/webp）"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")

    # 校验文件类型
    allowed = {"image/jpeg", "image/png", "image/gif", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(400, f"不支持的图片格式，仅支持：jpg、png、gif、webp")

    # 限制 2MB
    content = await file.read()
    if len(content) > 2 * 1024 * 1024:
        raise HTTPException(400, "图片大小不能超过 2MB")

    ext = file.content_type.split("/")[1]
    if ext == "jpeg":
        ext = "jpg"
    filename = f"avatar_{user['id']}_{uuid.uuid4().hex[:8]}.{ext}"
    upload_dir = os.path.join(os.path.dirname(__file__), "..", "data", "avatars")
    os.makedirs(upload_dir, exist_ok=True)
    filepath = os.path.join(upload_dir, filename)
    with open(filepath, "wb") as f:
        f.write(content)

    avatar_url = f"/avatars/{filename}"

    conn = get_db()
    conn.execute(
        """INSERT INTO user_avatar(user_id, avatar_url, updated_at)
           VALUES(?,?,datetime('now','localtime'))
           ON CONFLICT(user_id) DO UPDATE SET avatar_url=excluded.avatar_url, updated_at=excluded.updated_at""",
        (user["id"], avatar_url)
    )
    conn.commit()
    conn.close()

    return {"ok": True, "avatar_url": avatar_url}

@app.get("/api/avatar/{username}")
async def get_avatar(username: str):
    """获取用户当前头像"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    row = conn.execute("SELECT avatar_url FROM user_avatar WHERE user_id=?", (user["id"],)).fetchone()
    conn.close()
    return {"ok": True, "avatar_url": row["avatar_url"] if row else ""}

@app.get("/api/greeting/{username}")
async def get_today_greeting(username: str):
    """获取今日主动问候（如果还未发送过）"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")

    today = date.today().isoformat()
    conn = get_db()
    row = conn.execute(
        "SELECT sent FROM greetings WHERE user_id=? AND greeting_date=?",
        (user["id"], today)
    ).fetchone()
    conn.close()

    if row and row["sent"]:
        return {"ok": True, "greeting": None, "already_sent": True}

    # 生成今日问候
    memories = get_memories(user["id"])
    nickname = memories.get("name", user["nickname"] or "亲爱的")
    hour = datetime.now().hour

    if hour < 11:
        time_ctx = "早上好"
    elif hour < 14:
        time_ctx = "中午啦"
    elif hour < 18:
        time_ctx = "下午好"
    else:
        time_ctx = "晚上好呀"

    greeting_prompt = f"""现在是{time_ctx}，给用户发一条温柔自然的日常问候。
用户昵称：{nickname}
要求：
- 2~3句话，自然口语
- 带1个emoji
- 不要太煽情，像恋人自然问候
- 可以关联记忆里的信息（如果有）"""

    messages = [
        {"role": "system", "content": PERSONA_SYSTEM},
        {"role": "user", "content": greeting_prompt}
    ]

    greeting = ""
    async for chunk in call_llm(messages, stream=False):
        greeting = chunk

    # 标记已发送
    conn = get_db()
    conn.execute(
        """INSERT INTO greetings(user_id, greeting_date, sent) VALUES(?,?,1)
           ON CONFLICT(user_id, greeting_date) DO UPDATE SET sent=1""",
        (user["id"], today)
    )
    conn.commit()
    conn.close()

    return {"ok": True, "greeting": greeting, "already_sent": False}

# ─── 主动问候定时循环 ─────────────────────────────────────────────────────────

async def schedule_greetings_loop():
    """每天 9:00 重置问候状态（允许新的一天再次问候）"""
    while True:
        now = datetime.now()
        # 等到明天 9:00
        from datetime import timedelta
        tomorrow_9 = (now + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
        wait_seconds = (tomorrow_9 - now).total_seconds()
        await asyncio.sleep(wait_seconds)
        # 重置昨天已发送标记（允许今天再发）
        today = date.today().isoformat()
        # greetings 表按日期区分，新一天自然无记录，无需操作

# ─── 路由：使用统计 ───────────────────────────────────────────────────────────

@app.get("/api/usage/{username}")
async def get_usage(username: str):
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    today = date.today().isoformat()
    conn = get_db()
    row = conn.execute(
        "SELECT count FROM daily_usage WHERE user_id=? AND usage_date=?",
        (user["id"], today)
    ).fetchone()
    conn.close()
    used = row["count"] if row else 0
    return {"ok": True, "used": used, "limit": DAILY_LIMIT, "remaining": DAILY_LIMIT - used}

@app.get("/api/health")
async def health():
    return {"status": "ok", "time": datetime.now().isoformat()}

# ─── 路由：语音模式设置 ─────────────────────────────────────────────────────

class VoiceModeReq(BaseModel):
    username: str
    voice_mode: bool

@app.get("/api/settings/{username}")
async def get_settings(username: str):
    """获取用户设置（包括语音模式）"""
    user = get_user(username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    row = conn.execute(
        "SELECT voice_mode FROM user_settings WHERE user_id=?", (user["id"],)
    ).fetchone()
    conn.close()
    voice_mode = row["voice_mode"] == 1 if row else False
    return {"ok": True, "voice_mode": voice_mode}

@app.post("/api/settings/voice-mode")
async def set_voice_mode(req: VoiceModeReq):
    """设置语音模式"""
    user = get_user(req.username)
    if not user:
        raise HTTPException(404, "用户不存在")
    conn = get_db()
    conn.execute(
        """INSERT INTO user_settings(user_id, voice_mode, updated_at)
           VALUES(?,?,datetime('now','localtime'))
           ON CONFLICT(user_id) DO UPDATE SET voice_mode=excluded.voice_mode, updated_at=excluded.updated_at""",
        (user["id"], 1 if req.voice_mode else 0)
    )
    conn.commit()
    conn.close()
    return {"ok": True, "voice_mode": req.voice_mode}
