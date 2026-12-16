"""基于用户医学文档的知识库问答（多轮缩小病症范围 + 用药建议）。"""

from .loader import ParsedKnowledgeBase, load_knowledge_base, parse_paragraphs
from .llm_pipeline import LLMTriagePipeline
from .models import KBEntry, ScoredEntry, TriageQuestion
from .store import MedicalKnowledgeBase
from .triage import UnknownSessionError

__all__ = [
    "KBEntry",
    "ScoredEntry",
    "TriageQuestion",
    "MedicalKnowledgeBase",
    "LLMTriagePipeline",
    "UnknownSessionError",
    "ParsedKnowledgeBase",
    "load_knowledge_base",
    "parse_paragraphs",
]
