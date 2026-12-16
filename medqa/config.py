"""配置与 .env 加载。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

KB_SUFFIXES = (".docx", ".md", ".markdown", ".txt")


def is_kb_filename(name: str) -> bool:
    path = Path(name)
    if path.name.startswith(".") or path.name.startswith("~$"):
        return False
    return path.suffix.lower() in KB_SUFFIXES


def _load_dotenv(path: Path) -> None:
    """极简 .env 加载：KEY=VALUE，不覆盖已有环境变量。"""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else default


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass
class Settings:
    """全部可调参数。"""

    # 路径
    audit_log_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "logs" / "audit.jsonl"
    )

    # 医学知识库（文件或目录；目录内多文件会合并）
    kb_file: Path | None = None
    max_triage_rounds: int = 8
    min_triage_rounds: int = 2

    # 引用卡片摘要长度
    citation_snippet_chars: int = 120

    # OpenAI 兼容大模型（智谱 GLM / DeepSeek 等）
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0

    # Neo4j（仅 scripts/build_neo4j_graph.py --write-neo4j 使用）
    neo4j_uri: str | None = None
    neo4j_user: str = "neo4j"
    neo4j_password: str | None = None

    disclaimer: str = (
        "本回答基于您提供的医学知识库整理，仅供 OTC 对症参考，"
        "不能替代医师的面诊、检查和诊断；用药前请阅读药品说明书，"
        "如症状持续、加重或出现警示症状，请立即就医。"
    )

    def kb_files(self) -> list[Path]:
        """当前配置下的知识库文件列表（支持单个文件或目录）。"""
        path = self.kb_file
        if path is None:
            return []
        if path.is_dir():
            return sorted(
                (
                    item
                    for item in path.iterdir()
                    if item.is_file() and is_kb_filename(item.name)
                ),
                key=lambda item: item.name,
            )
        return [path] if path.is_file() else []

    def kb_upload_dir(self) -> Path:
        """网页上传知识库文件保存的目录。"""
        path = self.kb_file
        if path is None:
            return PROJECT_ROOT / "kb"
        if path.is_dir():
            return path
        if path.suffix:
            return path.parent
        return path

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv(PROJECT_ROOT / ".env")
        return cls(
            audit_log_path=_env_path(
                "MEDQA_AUDIT_LOG", PROJECT_ROOT / "logs" / "audit.jsonl"
            ),
            kb_file=_env_path("MEDQA_KB_FILE", Path(""))
            if os.environ.get("MEDQA_KB_FILE")
            else None,
            max_triage_rounds=_env_int("MEDQA_MAX_TRIAGE_ROUNDS", 8),
            min_triage_rounds=_env_int("MEDQA_MIN_TRIAGE_ROUNDS", 2),
            citation_snippet_chars=_env_int("MEDQA_CITATION_SNIPPET_CHARS", 120),
            llm_api_key=os.environ.get("MEDQA_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY"),
            llm_base_url=os.environ.get("MEDQA_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL"),
            llm_model=os.environ.get("MEDQA_LLM_MODEL", "gpt-4o-mini"),
            llm_temperature=_env_float("MEDQA_LLM_TEMPERATURE", 0.0),
            neo4j_uri=os.environ.get("NEO4J_URI"),
            neo4j_user=os.environ.get("NEO4J_USER", "neo4j"),
            neo4j_password=os.environ.get("NEO4J_PASSWORD"),
        )
