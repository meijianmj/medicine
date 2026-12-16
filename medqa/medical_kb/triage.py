"""多轮问诊共用的会话异常与回答归一化。"""

from __future__ import annotations

import re


class UnknownSessionError(KeyError):
    """state_token 不存在、已使用或已过期。"""


_CN_NUM = {"一": 1, "二": 2, "三": 3}
_OPTION_INDEX_RE = re.compile(
    r"^(?:选|选项|第)?\s*([123一二三])\s*(?:个|项|号)?\s*[。.!！]?$"
)


def map_option_reply(reply: str, options: list[str]) -> str:
    text = (reply or "").strip()
    compact = re.sub(r"\s+", "", text)
    match = _OPTION_INDEX_RE.match(compact)
    if match:
        raw = match.group(1)
        index = int(raw) if raw.isdigit() else _CN_NUM[raw]
        if 1 <= index <= len(options):
            return options[index - 1]
    return text


def classify_answer(reply: str, options: list[str]) -> str:
    text = map_option_reply(reply, options).strip()
    if not text:
        return "unknown"
    if text in ("是", "有", "是的", "对", "会", "有的", "嗯", "嗯嗯"):
        return "yes"
    if text in ("否", "没有", "无", "不是", "不会", "没", "不对"):
        return "no"
    if text in ("不确定", "不知道", "不清楚", "说不清", "可能", "说不好", "忘了"):
        return "unknown"
    if re.search(r"不确定|不知道|不清楚|说不清|不好说|忘了|记不清", text):
        return "unknown"
    if re.match(r"^(没有|没|无|不是|否)", text) or "都没有" in text or "不伴" in text:
        return "no"
    # 自由文本只把非常短的明确肯定当成“是”。
    # 避免“有时候会腹泻”这类以“有”开头的句子被误判为肯定回答。
    if re.fullmatch(r"(?:是|有|对|会|嗯){1,2}(?:的|啊|呀)?[。.!！\s]*", text):
        return "yes"
    return "unknown"
