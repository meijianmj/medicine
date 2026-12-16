"""统一响应模型。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class Citation:
    id: str
    source: str
    title: str
    snippet: str
    kind: str = ""
    entry_number: Optional[int] = None


@dataclass
class PipelineResult:
    """一次调用的统一输出（成功、拒答、需要用户补充）。"""

    status: str  # answered | refused | need_user_input
    trace_id: str
    answer: Optional[str] = None
    citations: list[Citation] = field(default_factory=list)
    disclaimer: Optional[str] = None
    refusal_reason: Optional[str] = None
    refusal_message: Optional[str] = None
    question: Optional[str] = None
    options: list[str] = field(default_factory=list)
    clarify_round: Optional[int] = None
    state_token: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["citations"] = [asdict(citation) for citation in self.citations]
        return data
