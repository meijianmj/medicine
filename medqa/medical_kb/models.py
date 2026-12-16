"""医学知识库条目与多轮问诊状态。"""

from __future__ import annotations

from dataclasses import dataclass, field


SEX_OPTIONS = ("男", "女")
AGE_GROUPS = (
    "0-3月",
    "4-5月",
    "6-11月",
    "1-2岁",
    "3-5岁",
    "6-11岁",
    "12-17岁",
    "18-29岁",
    "30-44岁",
    "45-64岁",
    "65岁及以上",
)
CHILD_AGE_GROUPS = frozenset(AGE_GROUPS[:6])


def is_child_age_group(age_group: str) -> bool:
    return age_group in CHILD_AGE_GROUPS


@dataclass
class KBEntry:
    number: int
    title: str
    section: str
    disease_name_raw: str
    symptoms_text: str
    medication_text: str
    precautions_text: str
    usage_text: str
    condition: str = ""
    aliases: list[str] = field(default_factory=list)
    features: list[str] = field(default_factory=list)
    differential_features: list[str] = field(default_factory=list)
    feature_keys: list[str] = field(default_factory=list)
    drug_names: list[str] = field(default_factory=list)
    support: bool = False
    is_child: bool = False
    otc_blocked: bool = False
    urgent: bool = False
    sex_scope: str = "any"          # any | male | female
    medication_markup: str = ""
    raw_text: str = ""
    source_file: str = ""

    @property
    def disease_id(self) -> str:
        return f"disease:{self.number}"

    @property
    def display_name(self) -> str:
        return self.condition or self.title


@dataclass
class ScoredEntry:
    entry: KBEntry
    score: float


@dataclass
class TriageQuestion:
    kind: str                 # feature | child
    feature: str              # __child__ 或具体症状短语
    prompt: str
    options: list[str] = field(default_factory=lambda: ["是", "否", "不确定"])
    p: float = 0.0
    checks: list[str] = field(default_factory=list)


@dataclass
class DifferentialPoint:
    """知识库附录中的一条“A vs B”鉴别要点。"""

    scene: str
    left_name: str
    right_name: str
    left_features: list[str] = field(default_factory=list)
    right_features: list[str] = field(default_factory=list)
