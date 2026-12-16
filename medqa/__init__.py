"""医学知识库大模型多轮问诊与知识图谱。"""

from .factory import create_pipeline
from .medical_kb import LLMTriagePipeline, UnknownSessionError
from .models import PipelineResult

__all__ = [
    "LLMTriagePipeline",
    "PipelineResult",
    "UnknownSessionError",
    "create_pipeline",
]

__version__ = "0.2.0"
