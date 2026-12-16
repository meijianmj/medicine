"""OpenAI 兼容的大模型客户端（DeepSeek / 智谱 GLM / 其他兼容接口）。"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx


class LLMError(RuntimeError):
    """大模型接口调用或返回解析失败。"""


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.2,
        timeout: float = 60.0,
        max_tokens: int = 1500,
    ) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        self.api_key = (api_key or "").strip()
        self.model = (model or "").strip()
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        if not self.base_url:
            raise LLMError("未配置大模型接口地址（MEDQA_LLM_BASE_URL）。")
        if not self.api_key:
            raise LLMError("未配置大模型 API Key（MEDQA_LLM_API_KEY）。")
        if not self.model:
            raise LLMError("未配置大模型名称（MEDQA_LLM_MODEL）。")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = httpx.post(
                url, headers=headers, json=payload, timeout=self.timeout
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"请求大模型失败：{type(exc).__name__}") from exc
        if response.status_code >= 400:
            detail = response.text.replace("\n", " ")[:300]
            raise LLMError(
                f"大模型接口返回 {response.status_code}：{detail}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("大模型接口返回了无法解析的内容。") from exc
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            raise LLMError("大模型接口没有返回 choices。")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
            )
        if not content or not str(content).strip():
            raise LLMError("大模型返回内容为空。")
        return str(content).strip()


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str) -> dict[str, Any]:
    """从模型输出中提取 JSON 对象（兼容 ```json 代码块和前后多余文字）。"""
    raw = (text or "").strip()
    cleaned = _FENCE_RE.sub("", raw).strip()
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except ValueError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            value = json.loads(cleaned[start : end + 1])
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    raise LLMError("大模型没有返回有效的 JSON 对象。")
