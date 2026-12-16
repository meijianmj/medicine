"""知识库检索、多轮鉴别问诊的问题选择与候选更新。"""

from __future__ import annotations

import math
import re
from collections import Counter

from .loader import ParsedKnowledgeBase, load_knowledge_base, load_knowledge_bases
from .models import (
    CHILD_AGE_GROUPS,
    KBEntry,
    ScoredEntry,
    TriageQuestion,
)
from .text import (
    features_match,
    features_overlap,
    is_negative_feature,
    lcs_length,
    normalize_match,
)


# 除知识库总则中的 RedFlag 外，再从知识库各条的“使用说明/药物注意事项”中
# 归并出的就医警示关键词（这些词都来自文档本身）。
_EXTRA_RED_FLAG_TERMS = (
    "黑便",
    "柏油样",
    "呕血",
    "咖啡样物",
    "剧烈腹痛",
    "剧烈持续性上腹痛",
    "上腹剧烈绞痛",
    "腰腹部剧烈绞痛",
    "板状腹",
    "压痛反跳痛",
    "呼吸困难",
    "意识改变",
    "意识模糊",
    "昏迷",
    "胸痛",
    "无尿",
    "不能排尿",
    "排不出尿",
    "高热不退",
    "持续高热",
    "抽搐",
    "惊厥",
    "便血",
    "血便",
    "大量出血",
    "雷击样",
    "突发剧烈头痛",
    "肢体无力",
    "言语不清",
    "视物障碍",
    "晕厥",
    "单侧水疱",
    "停止排便排气",
    "高烧不退",
    "急性尿潴留",
)

_CHILD_QUERY_RE = re.compile(r"儿童|小儿|婴幼儿|婴儿|宝宝|少儿")
_ADULT_QUERY_RE = re.compile(r"成人|大人|老人|老年|成年人")
_NEGATION_RE = re.compile(r"没有|无|不|未|否认|没")
_SKIP_QUESTION_RE = re.compile(
    r"不显著|不加重|不伴|无症状|无特异性|非特异性|无下肢|无明显|无器质|"
    r"^无|^不|表现$|等非|等表现|等非特异性|症状突出$|性表现$"
)
# 用于跨条目关联“可能的其他诊断”的通用症状（来自知识库自身的症状词汇）
_RELATED_SYMPTOMS = frozenset(
    {
        "发热",
        "咳嗽",
        "流涕",
        "鼻塞",
        "喷嚏",
        "咽痛",
        "头痛",
        "恶心",
        "呕吐",
        "腹泻",
        "便秘",
    }
)
# 症状字段里偶有非症状碎片（多为描述词/部位/检查术语），不适合向患者逐项询问
_NON_SYMPTOM_FRAGMENTS = frozenset(
    normalize_match(item)
    for item in (
        "透明",
        "黏液样",
        "量减少",
        "突出",
        "特征",
        "冷空气",
        "急性期",
        "慢性期",
        "易复发",
        "尽快",
        "与钙剂",
        "与铁剂",
        "停用并",
        "可擦去",
        "基底红",
        "外伤后",
        "专用",
        "易碎",
        "浑浊",
        "基础",
        "口腔科",
        "儿科",
        "眼科",
        "妇科",
        "kg",
        "解毒",
        "用凉",
        "乘车船",
        "抓耳",
        "刷牙",
        "小切口",
        "已感染",
        "渗出多",
        "潮湿",
        "水疱型",
        "化脓处",
        "指缝",
        "腕屈侧",
        "腋窝",
        "隧道",
        "面部",
        "胸背",
        "唇周",
        "眼部",
        "手指",
        "足趾",
        "骨骼",
        "关节",
        "病毒",
        "变色",
        "甲分离",
        "大量水样",
        "黄绿色脓性",
        "夜间",
    )
)


class MedicalKnowledgeBase:
    def __init__(self, parsed: ParsedKnowledgeBase) -> None:
        self.title = parsed.title
        self.source_file = parsed.source_file
        self.source_files = parsed.source_files or (
            [parsed.source_file] if parsed.source_file else []
        )
        self.entries = parsed.entries
        self.global_notes = parsed.global_notes
        self.red_flag_phrases = parsed.red_flag_phrases
        self.differential_points = parsed.differential_points
        self.by_number = {entry.number: entry for entry in self.entries}
        self.sections = list(
            dict.fromkeys(entry.section for entry in self.entries if entry.section)
        )
        self._apply_differential_points()
        self._df: Counter[str] = Counter()
        for entry in self.entries:
            for key in set(entry.feature_keys):
                self._df[key] += 1
        self._graph: dict | None = None

    @staticmethod
    def _char_similarity(left: str, right: str) -> float:
        left_set, right_set = set(left), set(right)
        if not left_set or not right_set:
            return 0.0
        return len(left_set & right_set) / len(left_set | right_set)

    def _resolve_entry_name(self, name: str) -> KBEntry | None:
        key = (name or "").strip()
        if not key:
            return None
        best: tuple[float, KBEntry] | None = None
        for entry in self.entries:
            texts = [entry.condition, entry.title, *entry.aliases]
            score = 0.0
            for text in texts:
                text = (text or "").strip()
                if not text:
                    continue
                if text == key:
                    score = max(score, 1.0)
                elif key in text or text in key:
                    score = max(score, 0.9 if min(len(key), len(text)) >= 2 else 0.5)
                else:
                    # 处理“流感”这类被知识库附录使用的简称
                    score = max(score, self._char_similarity(key, text))
            if score >= 0.35 and (best is None or score > best[0]):
                best = (score, entry)
        return best[1] if best else None

    def _apply_differential_points(self) -> None:
        """把附录鉴别表中的关键特征并入对应条目，供检索与追问使用。"""
        for point in self.differential_points:
            left_entry = self._resolve_entry_name(point.left_name)
            right_entry = self._resolve_entry_name(point.right_name)
            if left_entry is not None and right_entry is not None and left_entry is right_entry:
                continue
            for entry, extra_features in (
                (left_entry, point.left_features),
                (right_entry, point.right_features),
            ):
                if entry is None:
                    continue
                existing_keys = {
                    normalize_match(feature) for feature in entry.features
                }
                for feature in extra_features:
                    key = normalize_match(feature)
                    if not key or key in existing_keys:
                        continue
                    entry.features.append(feature)
                    entry.differential_features.append(feature)
                    entry.feature_keys.append(key)
                    existing_keys.add(key)

    @classmethod
    def from_file(cls, path: str) -> "MedicalKnowledgeBase":
        return cls(load_knowledge_base(path))

    @classmethod
    def from_files(cls, paths) -> "MedicalKnowledgeBase":
        return cls(load_knowledge_bases(list(paths)))

    @property
    def condition_entries(self) -> list[KBEntry]:
        return [entry for entry in self.entries if not entry.support]

    def _idf(self, key: str) -> float:
        n = len(self.entries)
        return math.log(1.0 + n / (1.0 + self._df.get(key, 0)))

    # ------------------------------------------------------------------ search

    def _feature_score(self, query: str, feature: str) -> float:
        nf = normalize_match(feature)
        if len(nf) < 2 or not query:
            return 0.0
        weight = self._idf(nf)
        if nf in query or nf == query:
            return 1.6 * weight
        if query in nf:
            return 1.0 * weight
        common = lcs_length(query, nf)
        if common >= 2:
            return 0.9 * weight * min(1.0, common / len(nf))
        return 0.0

    def _score_entry(
        self, entry: KBEntry, query: str, child_context: str
    ) -> float:
        score = 0.0
        texts = [
            (entry.condition, 20.0),
            (entry.title, 16.0),
            *((alias, 8.0) for alias in entry.aliases),
        ]
        for text, weight in texts:
            normalized = normalize_match(text)
            if len(normalized) < 2:
                continue
            if normalized == query:
                score += weight
            elif len(query) >= 2 and query in normalized:
                score += weight * 0.55
            elif normalized in query:
                score += weight * 0.22
            else:
                common = lcs_length(query, normalized)
                if common >= 2:
                    score += weight * 0.15 * (common / max(len(normalized), 1))
        for feature in entry.features:
            if is_negative_feature(feature):
                continue
            score += self._feature_score(query, feature)
        if score <= 0:
            return 0.0
        if entry.is_child:
            if child_context == "yes":
                score *= 2.2
            elif child_context == "no":
                score *= 0.15
            else:
                score *= 0.35
        return score

    def _profile_allows(
        self, entry: KBEntry, sex: str | None, child_context: str
    ) -> bool:
        if sex == "男" and entry.sex_scope == "female":
            return False
        if sex == "女" and entry.sex_scope == "male":
            return False
        if child_context == "no" and entry.is_child:
            return False
        # 低龄儿童不把妇科/男性专属条目作为候选
        if child_context == "yes" and entry.sex_scope in ("male", "female"):
            return False
        return True

    def search(
        self,
        query: str,
        child_context: str | None = None,
        sex: str | None = None,
    ) -> tuple[str, list[ScoredEntry], str]:
        """根据描述返回候选病症（已归一化分数，首项 score=1）。"""
        from .text import clean_query

        cleaned = clean_query(query)
        if child_context is None:
            if _CHILD_QUERY_RE.search(query):
                child_context = "yes"
            elif _ADULT_QUERY_RE.search(query):
                child_context = "no"
            else:
                child_context = "unknown"
        if not cleaned:
            return cleaned, [], child_context

        scored: list[ScoredEntry] = []
        for entry in self.entries:
            value = self._score_entry(entry, cleaned, child_context)
            if value > 0:
                scored.append(ScoredEntry(entry, value))
        if not scored:
            return cleaned, [], child_context
        scored.sort(key=lambda item: item.score, reverse=True)
        condition_candidates = [item for item in scored if not item.entry.support]
        if condition_candidates:
            scored = condition_candidates
        scored = [
            item
            for item in scored
            if self._profile_allows(item.entry, sex, child_context)
        ]
        if not scored:
            return cleaned, [], child_context

        top_score = scored[0].score
        if top_score < 0.6:
            return cleaned, [], child_context
        # 放宽相对阈值：避免标题完全命中（如“咳嗽”）时把“普通感冒”等
        # 常见相关条目排除在初始鉴别之外。
        threshold = max(top_score * 0.05, 0.7)
        candidates = [item for item in scored if item.score >= threshold][:8]
        top_score = candidates[0].score
        for item in candidates:
            item.score = round(item.score / top_score, 6)
        if len(candidates) < 5:
            candidates = self._expand_related(candidates, cleaned, sex, child_context)
        return cleaned, candidates, child_context

    def _expand_related(
        self,
        candidates: list[ScoredEntry],
        query: str,
        sex: str | None,
        child_context: str,
    ) -> list[ScoredEntry]:
        """初始候选很少时，借助知识库内共有的通用症状补充“可能的其他诊断”。

        例如“头晕”字面只命中暑湿感冒、消化道出血等少数条目；但暑湿感冒同时
        有发热/恶心，因此普通感冒、偏头痛等也应进入初步鉴别，供后续追问排除。
        """
        if len(candidates) >= 8:
            return candidates
        direct_numbers = {item.entry.number for item in candidates}
        raw: dict[int, float] = {}
        for item in candidates:
            entry = item.entry
            for feature in entry.features:
                if feature not in _RELATED_SYMPTOMS:
                    continue
                if features_match(query, feature):
                    continue
                idf = self._idf(feature)
                for other in self.entries:
                    if other.number in direct_numbers or other.support:
                        continue
                    if other.urgent or other.otc_blocked:
                        continue
                    if not self._profile_allows(other, sex, child_context):
                        continue
                    if not any(
                        features_match(feature, other_feature)
                        and not is_negative_feature(other_feature)
                        for other_feature in other.features
                    ):
                        continue
                    bonus = 2.0 if other.section == entry.section else 1.0
                    raw[other.number] = (
                        raw.get(other.number, 0.0) + item.score * idf * bonus
                    )
        if not raw:
            return candidates
        ranked = sorted(raw.items(), key=lambda pair: pair[1], reverse=True)
        limit = 8 - len(candidates)
        chosen: list[tuple[int, float]] = []
        per_section: Counter[str] = Counter()
        for number, value in ranked:
            section = self.by_number[number].section
            if per_section[section] >= 2:
                continue
            per_section[section] += 1
            chosen.append((number, value))
            if len(chosen) >= limit:
                break
        if not chosen:
            return candidates
        max_value = chosen[0][1] or 1.0
        for number, value in chosen:
            score = round(0.35 + 0.45 * value / max_value, 6)
            candidates.append(ScoredEntry(self.by_number[number], score))
        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates

    # ------------------------------------------------------------------ questions

    @staticmethod
    def _feature_asked(feature: str, asked: list[str]) -> bool:
        return any(
            asked_feature != "__child__" and features_overlap(feature, asked_feature)
            for asked_feature in asked
        )

    def askable_features(self, entry: KBEntry) -> list[str]:
        """条目中适合向患者逐项确认的症状特征（去重、去噪）。"""
        result: list[str] = []
        for feature in entry.features:
            if len(normalize_match(feature)) < 2:
                continue
            if _SKIP_QUESTION_RE.search(feature):
                continue
            if is_negative_feature(feature):
                continue
            if normalize_match(feature) in _NON_SYMPTOM_FRAGMENTS:
                continue
            if any(features_overlap(feature, seen) for seen in result):
                continue
            result.append(feature)
        return result

    def _pick_verification_feature(
        self, entry: KBEntry, asked_features: list[str]
    ) -> str | None:
        """为首位条目挑选下一个待核对的症状特征。

        优先“常见症状”原文中的核心、简短特征，其次才是附录鉴别特征；
        避免一上来就追问长句或罕见特征。
        """
        possible = [
            feature
            for feature in self.askable_features(entry)
            if not self._feature_asked(feature, asked_features)
        ]
        if not possible:
            return None

        def priority(feature: str) -> tuple[int, int, int, float]:
            normalized = normalize_match(feature)
            is_differential = any(
                features_overlap(feature, item)
                for item in entry.differential_features
            )
            return (
                1 if is_differential else 0,
                1 if len(normalized) > 12 else 0,
                len(normalized),
                -self._idf(normalized),
            )

        return min(possible, key=priority)

    def choose_question(
        self,
        candidates: list[ScoredEntry],
        asked_features: list[str],
        child_asked: bool,
    ) -> TriageQuestion | None:
        if not candidates:
            return None

        if not child_asked:
            child_weight = sum(c.score for c in candidates if c.entry.is_child)
            adult_weight = sum(c.score for c in candidates if not c.entry.is_child)
            total_weight = child_weight + adult_weight
            if (
                child_weight > 0
                and adult_weight > 0
                and total_weight > 0
                and child_weight / total_weight >= 0.15
                and adult_weight / total_weight >= 0.15
            ):
                return TriageQuestion(
                    kind="child",
                    feature="__child__",
                    prompt="这是儿童的症状吗？",
                    p=round(child_weight / total_weight, 3),
                )

        top = max(candidates, key=lambda item: item.score)
        # 追问只在仍然有竞争力的候选之间做区分，避免为分数很低的条目问无关问题
        relevant = [
            item for item in candidates if item.score >= top.score * 0.4
        ] or [top]
        total_weight = sum(c.score for c in relevant) or 1.0
        second_score = max(
            (c.score for c in relevant if c is not top), default=0.0
        )
        top_share = top.score / total_weight
        margin = top.score / second_score if second_score > 0 else float("inf")
        dominant = len(candidates) == 1 or margin >= 1.5 or top_share >= 0.55

        if dominant:
            feature = self._pick_verification_feature(top.entry, asked_features)
            if feature is not None:
                return TriageQuestion(
                    kind="feature",
                    feature=feature,
                    prompt=f"请确认是否存在以下情况：{feature}？",
                    p=round(top_share, 3),
                )

        seen: list[str] = []
        best: tuple[float, str, float] | None = None

        for candidate in relevant:
            for feature in candidate.entry.features:
                normalized = normalize_match(feature)
                if len(normalized) < 2:
                    continue
                if _SKIP_QUESTION_RE.search(feature):
                    continue
                if is_negative_feature(feature):
                    continue
                if normalized in _NON_SYMPTOM_FRAGMENTS:
                    continue
                if self._feature_asked(feature, asked_features):
                    continue
                if self._feature_asked(feature, seen):
                    continue
                seen.append(feature)
                present = [
                    item
                    for item in relevant
                    if any(
                        features_match(feature, entry_feature)
                        and not is_negative_feature(entry_feature)
                        for entry_feature in item.entry.features
                    )
                ]
                if not present:
                    continue
                p = sum(item.score for item in present) / total_weight
                if p <= 0.0 or p >= 1.0:
                    continue
                entropy = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
                idf = self._idf(normalized)
                top_has = any(
                    features_match(feature, item)
                    and not is_negative_feature(item)
                    for item in top.entry.features
                )
                if len(normalized) > 16:
                    length_factor = 0.45
                elif len(normalized) > 8:
                    length_factor = 0.7
                else:
                    length_factor = 1.0
                score = (
                    entropy
                    * (0.7 + 0.3 * idf / 4.0)
                    * (1.0 if top_has else 0.45)
                    * length_factor
                )
                if best is None or score > best[0]:
                    best = (score, feature, p)

        if best is None:
            return None
        _, feature, p = best
        return TriageQuestion(
            kind="feature",
            feature=feature,
            prompt=f"请确认是否存在以下情况：{feature}？",
            p=round(p, 3),
        )

    def update_candidates(
        self,
        candidates: list[ScoredEntry],
        question: TriageQuestion,
        answer_kind: str,
    ) -> list[ScoredEntry]:
        updated: list[ScoredEntry] = []
        if question.kind == "child":
            for item in candidates:
                if answer_kind == "yes":
                    multiplier = 2.5 if item.entry.is_child else 0.35
                elif answer_kind == "no":
                    multiplier = 0.25 if item.entry.is_child else 2.0
                else:
                    multiplier = 1.0
                updated.append(ScoredEntry(item.entry, item.score * multiplier))
        else:
            idf = min(self._idf(normalize_match(question.feature)), 5.0)
            for item in candidates:
                present = any(
                    features_match(question.feature, feature)
                    and not is_negative_feature(feature)
                    for feature in item.entry.features
                )
                if answer_kind == "yes":
                    multiplier = (1.0 + 0.35 * idf) if present else 0.6
                elif answer_kind == "no":
                    multiplier = 0.5 if present else (1.0 + 0.15 * idf)
                else:
                    multiplier = 1.0
                updated.append(ScoredEntry(item.entry, item.score * multiplier))

        updated.sort(key=lambda item: item.score, reverse=True)
        # 不因单次回答就把其他候选直接剔除：保留候选直到给出最终结论，
        # 后续追问才能继续区分或核对。
        updated = [item for item in updated if item.score > 0][:8]
        if not updated:
            return []
        top_score = updated[0].score
        for item in updated:
            item.score = round(item.score / top_score, 6)
        return updated

    # -------------------------------------------------------------- red flags

    @staticmethod
    def _mentions_without_negation(text: str, term: str) -> bool:
        start = 0
        while True:
            index = text.find(term, start)
            if index < 0:
                return False
            prefix = text[max(0, index - 6) : index]
            if not _NEGATION_RE.search(prefix):
                return True
            start = index + len(term)

    def detect_red_flags(self, text: str) -> list[str]:
        raw = (text or "").strip()
        if not raw:
            return []
        matched: list[str] = []
        terms = list(dict.fromkeys([*self.red_flag_phrases, *_EXTRA_RED_FLAG_TERMS]))
        if (
            any(token in raw for token in ("3月龄以下", "3个月以下", "三个月以下"))
            and any(token in raw for token in ("发热", "发烧", "体温"))
        ):
            matched.append("3月龄以下发热")
        if any(
            token in raw for token in ("剧烈", "厉害", "难忍", "受不了")
        ) and any(
            token in raw
            for token in ("腹痛", "肚子疼", "肚子痛", "胃疼", "胃痛", "上腹痛")
        ):
            if "剧烈腹痛" not in matched:
                matched.append("剧烈腹痛")
        for phrase, canonical in (
            ("喘不上气", "呼吸困难"),
            ("喘不过气", "呼吸困难"),
            ("呼吸费力", "呼吸困难"),
            ("呼吸急促", "呼吸困难"),
            ("胸口疼", "胸痛"),
            ("胸口痛", "胸痛"),
            ("意识不清", "意识改变"),
            ("晕过去", "晕厥"),
        ):
            if (
                self._mentions_without_negation(raw, phrase)
                and canonical not in matched
            ):
                matched.append(canonical)
        for term in terms:
            if term in ("3月龄以下发热",):
                continue
            if self._mentions_without_negation(raw, term) and term not in matched:
                matched.append(term)
        return matched

    def profile_red_flags(self, age_group: str, text: str) -> list[str]:
        if age_group not in CHILD_AGE_GROUPS:
            return []
        if age_group != "0-3月":
            return []
        for term in ("发热", "发烧", "体温", "高烧", "低烧"):
            if self._mentions_without_negation(text or "", term):
                return ["3月龄以下发热"]
        return []

    def find_red_flag_entries(
        self, terms: list[str], limit: int = 3
    ) -> list[tuple[KBEntry, list[str]]]:
        def entry_hits_term(haystack: str, term: str) -> bool:
            if term == "3月龄以下发热":
                return any(
                    marker in haystack
                    for marker in ("3月龄以下", "3个月以下", "三个月以下")
                ) and any(
                    marker in haystack for marker in ("发热", "发烧", "体温")
                )
            if term == "剧烈腹痛":
                return "剧烈腹痛" in haystack or (
                    "剧烈" in haystack
                    and any(marker in haystack for marker in ("腹痛", "上腹痛"))
                )
            if term == "单侧水疱伴疼痛":
                return "单侧水疱" in haystack or (
                    "单侧" in haystack and "水疱" in haystack
                )
            return term in haystack

        results: list[tuple[KBEntry, list[str]]] = []
        for entry in self.entries:
            haystack = " ".join(
                [
                    entry.title,
                    entry.condition,
                    entry.disease_name_raw,
                    entry.symptoms_text,
                    entry.precautions_text,
                    entry.usage_text,
                    *entry.aliases,
                ]
            )
            hits = [term for term in terms if entry_hits_term(haystack, term)]
            if hits:
                results.append((entry, hits))
        results.sort(
            key=lambda item: (
                0 if not item[0].support else 1,
                0 if item[0].urgent else 1,
                -len(item[1]),
                item[0].number,
            )
        )
        return results[:limit]

    # ------------------------------------------------------------------ graph

    def graph(self) -> dict:
        if self._graph is None:
            from .graph import build_graph

            self._graph = build_graph(self)
        return self._graph

    def stats(self) -> dict:
        graph = self.graph()
        counts = Counter(node["type"] for node in graph["nodes"])
        edge_counts = Counter(edge["type"] for edge in graph["edges"])
        return {
            "entries": len(self.entries),
            "sections": counts.get("section", 0),
            "diseases": counts.get("disease", 0),
            "care": counts.get("care", 0),
            "symptoms": counts.get("symptom", 0),
            "drugs": counts.get("drug", 0),
            "nodes": len(graph["nodes"]),
            "edges": len(graph["edges"]),
            "contains": edge_counts.get("CONTAINS", 0),
            "has_symptom": edge_counts.get("HAS_SYMPTOM", 0),
            "treated_by": edge_counts.get("TREATED_BY", 0),
        }
