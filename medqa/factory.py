"""依赖装配：配置 → 医学知识库 → 大模型多轮问诊 Pipeline。"""

from __future__ import annotations

from .audit import AuditLogger
from .config import Settings
from .medical_kb import LLMTriagePipeline, MedicalKnowledgeBase


def create_pipeline(
    settings: Settings | None = None,
    *,
    kb: MedicalKnowledgeBase | None = None,
    audit: AuditLogger | None = None,
) -> LLMTriagePipeline:
    settings = settings or Settings.from_env()
    if kb is None:
        files = settings.kb_files()
        if not files:
            raise RuntimeError(
                "未配置知识库文件：请设置 MEDQA_KB_FILE 指向知识库文件或目录，"
                "使用 --kb-file 指定，或在网页中上传知识库文件。"
            )
        kb = MedicalKnowledgeBase.from_files(files)
    if not settings.llm_api_key:
        raise RuntimeError(
            "未配置大模型 API Key：请在 .env 设置 MEDQA_LLM_API_KEY（或 OPENAI_API_KEY）。"
        )
    audit = audit or AuditLogger(settings.audit_log_path)
    return LLMTriagePipeline(kb, settings, audit)
