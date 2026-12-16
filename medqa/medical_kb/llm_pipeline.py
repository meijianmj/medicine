"""大模型驱动的多轮分诊：理解症状 → 检索知识库 → 区分性追问 → 综合判断。"""

from __future__ import annotations

import secrets
import threading
import uuid
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from datetime import datetime, timezone

from ..audit import AuditLogger
from ..config import Settings
from ..llm import LLMError, OpenAICompatibleClient, parse_json_object
from ..models import Citation, PipelineResult
from ..serialization import to_jsonable
from .models import (
    SEX_OPTIONS,
    AGE_GROUPS,
    ScoredEntry,
    TriageQuestion,
    is_child_age_group,
)
from .triage import UnknownSessionError, classify_answer
from .store import MedicalKnowledgeBase
from .text import features_match, is_negative_feature, normalize_match

MAX_LLM_CANDIDATES = 8
_EXTRA_RED_FLAG_HINTS = (
    "黑便",
    "呕血",
    "剧烈腹痛",
    "呼吸困难",
    "胸痛",
    "意识改变",
    "3月龄以下发热",
    "抽搐",
    "晕厥",
    "雷击样头痛",
    "急性尿潴留",
    "单侧水疱伴疼痛",
)


def _short(text: str, limit: int) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[:limit].rstrip() + "…"


def _sections_to_text(sections: list[dict]) -> str:
    blocks: list[str] = []
    for section in sections:
        title = str(section.get("title") or "").strip()
        content = str(section.get("content") or "").strip()
        if title and content:
            blocks.append(f"【{title}】\n{content}")
        elif title:
            blocks.append(f"【{title}】")
        elif content:
            blocks.append(content)
    return "\n\n".join(blocks)


_OPTION_SUFFIX_RE = re.compile(
    r"\s*[（(]\s*(?:选项|可选)[:：].*?[）)]\s*$", re.DOTALL
)


def _clean_question_text(text: str) -> str:
    value = (text or "").strip()
    value = _OPTION_SUFFIX_RE.sub("", value).strip()
    return value


def _strip_parentheticals(text: str) -> str:
    return re.sub(r"[（(][^）)]*[）)]", "", text or "").strip()


def _question_key(text: str) -> str:
    value = re.sub(r"[（(][^）)]*[）)]", "", text or "")
    value = re.sub(r"选项[:：].*$", "", value)
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", value)


def _is_duplicate_question(text: str, history: list[dict]) -> bool:
    key = _question_key(text)
    if not key:
        return False
    for item in history:
        old = _question_key(str(item.get("question") or ""))
        if not old:
            continue
        if key == old or key in old or old in key:
            return True
        if SequenceMatcher(None, key, old).ratio() >= 0.85:
            return True
    return False


@dataclass
class LLMTriageSession:
    trace_id: str
    original_query: str
    user_turns: list[str]
    sex: str
    age_group: str
    child_context: str = "no"
    candidates: list = field(default_factory=list)
    candidate_scores: dict[int, float] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    asked_features: list[str] = field(default_factory=list)
    confirmed: list[str] = field(default_factory=list)
    denied: list[str] = field(default_factory=list)
    llm_notes: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    rounds: int = 0
    initial_candidate_count: int = 0
    pending: TriageQuestion | None = None
    understanding: str = ""


class LLMTriagePipeline:
    """与规则 Pipeline 接口一致的“大模型全流程”版本。"""

    def __init__(
        self,
        kb: MedicalKnowledgeBase,
        settings: Settings,
        audit: AuditLogger | None = None,
        client=None,
    ) -> None:
        self.kb = kb
        self.settings = settings
        self._audit = audit or AuditLogger(settings.audit_log_path)
        self._client = client or OpenAICompatibleClient(
            base_url=self._default_base_url(settings),
            api_key=settings.llm_api_key or "",
            model=settings.llm_model or "deepseek-chat",
            temperature=settings.llm_temperature,
        )
        self._sessions: dict[str, LLMTriageSession] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _default_base_url(settings: Settings) -> str:
        if settings.llm_base_url:
            return settings.llm_base_url
        model = (settings.llm_model or "").lower()
        if model.startswith("glm"):
            return "https://open.bigmodel.cn/api/paas/v4"
        return "https://api.deepseek.com"

    # ------------------------------------------------------------------ API

    def start(self, query: str, *, sex: str, age_group: str) -> PipelineResult:
        query = (query or "").strip()
        if not query:
            raise ValueError("query must not be empty")
        if sex not in SEX_OPTIONS:
            raise ValueError("请先选择性别。")
        if age_group not in AGE_GROUPS:
            raise ValueError("请先选择年龄。")
        state = LLMTriageSession(
            trace_id=uuid.uuid4().hex,
            original_query=query,
            user_turns=[query],
            sex=sex,
            age_group=age_group,
        )
        matched = self._red_flags_in(query, age_group)
        if matched:
            return self._urgent_result(state, matched, "")

        state.child_context = "yes" if is_child_age_group(age_group) else "no"
        understanding = self._understand(state, query)
        state.understanding = understanding.get("summary") or ""
        llm_flags = understanding.get("red_flags") or []
        if llm_flags:
            return self._urgent_result(state, llm_flags, "")

        queries: list[str] = [query]
        for item in [
            *understanding.get("symptoms", []),
            *understanding.get("search_queries", []),
        ]:
            if item and item not in queries:
                queries.append(item)
        candidates, candidate_scores = self._retrieve_candidates(
            queries[:6], sex, state.child_context
        )
        state.candidates = candidates
        state.candidate_scores = candidate_scores
        state.initial_candidate_count = len(candidates)
        if not candidates:
            return self._refuse(
                state,
                "知识库中暂未找到与该描述足够接近的病症条目。"
                "请补充具体症状（如部位、性质、持续时间、伴随症状）；"
                "如果症状明显、持续或加重，请及时就医。",
            )
        return self._advance(state)

    def resume(self, state_token: str, reply: str) -> PipelineResult:
        token = (state_token or "").strip()
        if not token:
            raise UnknownSessionError("missing state_token")
        reply = (reply or "").strip()
        if not reply:
            raise ValueError("reply must not be empty")
        with self._lock:
            state = self._sessions.pop(token, None)
        if state is None or state.pending is None:
            raise UnknownSessionError(token)

        state.user_turns.append(reply)
        matched = self._red_flags_in(reply, state.age_group)
        if matched:
            state.pending = None
            return self._urgent_result(state, matched, "")

        question = state.pending
        state.pending = None
        state.rounds += 1
        answer_kind = classify_answer(reply, question.options)
        if answer_kind == "yes":
            question_flags = self._clean_red_flag_question_flags(
                question.prompt, state.age_group
            )
            if question_flags:
                return self._urgent_result(state, question_flags, "")
        normalized = {"yes": "是", "no": "否", "unknown": "不确定"}.get(
            answer_kind, "其他"
        )
        state.history.append(
            {
                "round": state.rounds,
                "question": question.prompt,
                "options": list(question.options),
                "answer": reply,
                "normalized": normalized,
            }
        )
        if answer_kind == "yes":
            state.confirmed.append(question.prompt)
        elif answer_kind == "no":
            state.denied.append(question.prompt)
        if answer_kind in ("yes", "no") and question.checks:
            for feature in question.checks:
                self._apply_evidence(state, feature, answer_kind)
        return self._advance(state)

    # ------------------------------------------------------------- retrieval

    def _understand(self, state: LLMTriageSession, query: str) -> dict:
        messages = [
            {
                "role": "system",
                "content": (
                    "你负责理解患者的中文症状描述。只输出一个 JSON 对象，"
                    "不要输出 Markdown 或解释。字段："
                    "symptoms（规范化中文症状词数组，例如['头晕','恶心']）；"
                    "search_queries（用于检索医学知识库的短关键词数组，"
                    "尽量使用知识库常用词）；red_flags（患者描述中明确存在的"
                    "就医警示信号，没有则空数组）；summary（一句话概括主诉）。"
                    "只做文本理解，不要下诊断。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"就诊人：{state.sex}，{state.age_group}\n"
                    f"症状描述：{query}\n请输出 JSON。"
                ),
            },
        ]
        try:
            text = self._client.chat(messages, temperature=0.0, max_tokens=400)
            data = parse_json_object(text)
        except (LLMError, ValueError):
            return {
                "symptoms": [],
                "search_queries": [],
                "red_flags": [],
                "summary": "",
            }
        return {
            "symptoms": self._string_list(data.get("symptoms"), 6),
            "search_queries": self._string_list(
                data.get("search_queries"), 6
            ),
            "red_flags": self._string_list(data.get("red_flags"), 6),
            "summary": str(data.get("summary") or "").strip()[:300],
        }

    def _retrieve_candidates(
        self, queries: list[str], sex: str, child_context: str
    ) -> tuple[list, dict[int, float]]:
        seen: dict[int, object] = {}
        ordered: list = []
        scores: dict[int, float] = {}
        for query in queries:
            try:
                _cleaned, scored, _ = self.kb.search(
                    query, child_context=child_context, sex=sex
                )
            except Exception:
                continue
            for item in scored:
                number = item.entry.number
                if number not in seen:
                    seen[number] = item.entry
                    ordered.append(item.entry)
                    scores[number] = float(item.score)
            if len(ordered) >= MAX_LLM_CANDIDATES:
                break
        return ordered[:MAX_LLM_CANDIDATES], scores

    def _add_candidates_from_search(
        self, state: LLMTriageSession, query: str
    ) -> list[int]:
        if len(state.candidates) >= MAX_LLM_CANDIDATES:
            return []
        try:
            _cleaned, scored, _ = self.kb.search(
                query, child_context=state.child_context, sex=state.sex
            )
        except Exception:
            return []
        existing = {entry.number for entry in state.candidates}
        added: list[int] = []
        for item in scored:
            entry = item.entry
            if entry.number in existing:
                continue
            state.candidates.append(entry)
            state.candidate_scores[entry.number] = float(item.score)
            existing.add(entry.number)
            added.append(entry.number)
            if len(state.candidates) >= MAX_LLM_CANDIDATES:
                break
        return added

    # ------------------------------------------------------------- decisions

    def _min_rounds(self, state: LLMTriageSession) -> int:
        if state.initial_candidate_count <= 1:
            return 1
        return max(1, self.settings.min_triage_rounds)

    def _advance(self, state: LLMTriageSession) -> PipelineResult:
        if not state.candidates:
            return self._refuse(
                state,
                "知识库中暂未找到匹配的病症条目，请补充更具体的症状或及时就医。",
            )
        max_rounds = max(1, self.settings.max_triage_rounds)
        force_conclude = state.rounds >= max_rounds
        try:
            decision = self._resolve_decision(
                state,
                force_conclude=force_conclude,
                min_rounds=self._min_rounds(state),
            )
        except LLMError as exc:
            return self._llm_failure(state, exc)

        action = str(decision.get("action") or "").strip().lower()
        if force_conclude and action not in ("conclude", "urgent"):
            decision = self._default_conclusion(state)
            action = "conclude"
        if action == "urgent":
            terms = self._string_list(decision.get("matched_terms"), 6)
            if not terms:
                terms = ["需要立即就医的症状"]
            return self._urgent_result(
                state, terms, str(decision.get("advice") or "")
            )
        if action == "conclude":
            return self._finalize(state, decision)
        if action == "ask":
            return self._ask_result(state, decision)
        return self._finalize(state, self._default_conclusion(state))

    def _resolve_decision(
        self,
        state: LLMTriageSession,
        *,
        force_conclude: bool,
        min_rounds: int,
    ) -> dict:
        searches = 0
        must_ask = False
        avoid_repeat = False
        for _attempt in range(5):
            decision = self._call_decision(
                state,
                force_conclude=force_conclude,
                must_ask=must_ask,
                avoid_repeat=avoid_repeat,
            )
            action = str(decision.get("action") or "").strip().lower()
            if action == "search_kb":
                if force_conclude or searches >= 2:
                    state.llm_notes.append("不允许继续检索，要求模型直接提问或下结论")
                    must_ask = not force_conclude
                    continue
                query = str(decision.get("query") or "").strip()
                if not query:
                    state.llm_notes.append("模型请求检索但未给出关键词")
                    must_ask = not force_conclude
                    continue
                added = self._add_candidates_from_search(state, query)
                state.llm_notes.append(
                    f"检索「{query}」新增候选：{','.join(str(n) for n in added) or '无'}"
                )
                searches += 1
                must_ask = False
                avoid_repeat = False
                continue
            if (
                action == "conclude"
                and not force_conclude
                and state.rounds < min_rounds
                and not must_ask
            ):
                state.llm_notes.append("模型过早下结论，要求继续追问")
                must_ask = True
                continue
            if action == "ask":
                question_text = _clean_question_text(
                    str(decision.get("question") or "")
                )
                if self._ambiguous_red_flag_question(question_text):
                    state.llm_notes.append(
                        "问题把警示症状和其他症状混在一起，要求拆开提问"
                    )
                    avoid_repeat = True
                    continue
                if question_text and _is_duplicate_question(
                    question_text, state.history
                ):
                    state.llm_notes.append("模型重复提问，要求换一个不同的问题")
                    avoid_repeat = True
                    continue
                return decision
            if action in ("conclude", "urgent"):
                return decision
            state.llm_notes.append(f"模型返回未知动作：{action or '空'}")
            must_ask = not force_conclude
        fallback = self._fallback_question(state)
        if fallback is not None:
            return fallback
        return self._default_conclusion(state)

    def _fallback_question(self, state: LLMTriageSession) -> dict | None:
        """模型重复提问/返回无效结果时，用知识库特征自动补一个未问过的问题。"""
        scored = [
            ScoredEntry(entry, state.candidate_scores.get(entry.number, 1.0))
            for entry in state.candidates
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        asked = list(state.asked_features)
        if state.candidates:
            top = scored[0].entry
            for feature in self.kb.askable_features(top):
                if (
                    features_match(state.original_query, feature)
                    and feature not in asked
                ):
                    asked.append(feature)
        question = self.kb.choose_question(
            scored, asked, True
        )
        if question is None:
            return None
        return {
            "action": "ask",
            "question": question.prompt,
            "options": list(question.options),
            "reason": "系统在模型未给出新问题时自动补充区分性问题",
        }

    def _default_conclusion(
        self, state: LLMTriageSession, summary: str | None = None
    ) -> dict:
        numbers = [entry.number for entry in state.candidates[:3]]
        return {
            "action": "conclude",
            "entry_number": None,
            "confidence": "low",
            "entry_numbers": numbers,
            "summary": summary
            or "当前多轮信息仍不足以确定单一病症，只能列出知识库中最接近的条目。",
            "differential": [],
        }

    def _ask_result(self, state: LLMTriageSession, decision: dict) -> PipelineResult:
        question_text = _clean_question_text(
            str(decision.get("question") or "")
        )
        # 统一用“是 / 否 / 不确定”，便于稳定归一化回答，也方便程序更新候选分数
        options = ["是", "否", "不确定"]
        if not question_text:
            top = state.candidates[0]
            feature = self.kb._pick_verification_feature(top, [])
            if feature:
                question_text = f"请确认是否存在以下情况：{feature}"
        if not question_text:
            question_text = "请补充更具体的症状描述"
        if not question_text.endswith(("？", "?")):
            question_text += "？"
        checks = self._infer_checks(state, decision, question_text)
        question = TriageQuestion(
            kind="llm",
            feature=question_text,
            prompt=question_text,
            options=options,
            checks=checks,
        )
        state.pending = question
        state.asked_features.append(question_text)
        token = secrets.token_urlsafe(18)
        with self._lock:
            self._sessions[token] = state
        result = PipelineResult(
            status="need_user_input",
            trace_id=state.trace_id,
            question=question_text,
            options=options,
            clarify_round=state.rounds + 1,
            state_token=token,
            extra={
                "question_kind": "llm",
                "llm": True,
                "model": self._client.model,
                "reason": str(decision.get("reason") or ""),
            },
        )
        self._log(state, result)
        return result

    def _call_decision(
        self,
        state: LLMTriageSession,
        *,
        force_conclude: bool,
        must_ask: bool,
        avoid_repeat: bool = False,
    ) -> dict:
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {
                "role": "user",
                "content": self._decision_prompt(
                    state,
                    force_conclude=force_conclude,
                    must_ask=must_ask,
                    avoid_repeat=avoid_repeat,
                ),
            },
        ]
        text = self._client.chat(messages, temperature=0.2, max_tokens=1200)
        return parse_json_object(text)

    def _system_prompt(self) -> str:
        min_rounds = max(1, self.settings.min_triage_rounds)
        return (
            "你是一位严谨的全科医生式分诊助手，正在通过多轮问答做"
            "“知识库匹配”，不是确诊。你必须只依据下面提供的知识库候选条目"
            "进行判断，不能编造疾病、药物、剂量或知识库中没有的内容。"
            "所有用药建议最终由系统从知识库原文中摘录。\n\n"
            "你的输出必须是一个 JSON 对象，不要输出 Markdown 代码块或额外解释。"
            "可选动作：\n"
            "1. 提问：{\"action\":\"ask\",\"question\":\"一句只能用‘是/否’回答的自然中文问题\","
            "\"options\":[\"是\",\"否\",\"不确定\"],"
            "\"checks\":[\"该问题核对的知识库症状特征\"],"
            "\"reason\":\"为什么问这个\"}。"
            "options 固定为 [\"是\",\"否\",\"不确定\"]；checks 必须填写 1-2 个"
            "来自候选条目“可核对特征”列表的原始特征短语（例如 [\"单侧\"] 或"
            " [\"恶心\"]）；"
            "question 字段只写问题本身，不要把“（选项：…）”写进 question；"
            "问题要能区分当前最可能的候选病症，或核对首位候选的核心症状；"
            "一次只询问一个具体症状，不要把多个症状用“或”“以及”“伴随”"
            "合并成一个是非题；优先从【系统建议优先核对的症状特征】中选择或改写，"
            "只有它们确实不能区分候选时才问别的。每轮都必须先看【问答记录】，"
            "绝对不要重复问已经问过的问题。\n"
            "2. 检索知识库：{\"action\":\"search_kb\",\"query\":\"症状或疾病关键词\"}。"
            "只在现有候选明显不足时使用，每轮最多 2 次。\n"
            "3. 立即就医：{\"action\":\"urgent\",\"matched_terms\":[\"黑便\"],"
            "\"advice\":\"简短建议\"}。患者明确有知识库警示信号时使用。\n"
            "4. 给出结论：{\"action\":\"conclude\",\"entry_number\":14,"
            "\"confidence\":\"high|medium|low\",\"entry_numbers\":[14],"
            "\"summary\":\"用 1-3 句话说明判断依据，只能依据知识库与患者回答\","
            "\"differential\":[{\"entry_number\":13,\"verdict\":\"支持|排除|存疑\","
            "\"reason\":\"简短理由\"}]}。entry_number 必须是给定候选条目之一；"
            "无法确定时填 null，confidence 填 low，并在 entry_numbers 里给出"
            " 2-3 个最接近的候选编号。至少追问 "
            f"{min_rounds} 轮后才能下结论；只有患者确认了足够多知识库症状、"
            "候选区分清晰时才给 high/medium。summary 和 differential 只能引用"
            "【问答记录】里患者真实回答过的内容，不能声称排除了某个候选而实际上"
            "没有问过它的相关症状；没有被核对过的候选只能写“存疑/未充分核对”。\n\n"
            "安全规则：出现黑便、呕血、剧烈腹痛、呼吸困难、胸痛、意识改变、"
            "3月龄以下发热、抽搐、晕厥、雷击样头痛、急性尿潴留、单侧水疱伴疼痛等，"
            "必须输出 urgent，不要推荐自行用药；不要给出知识库之外的药物或剂量；"
            "你的结论只是“知识库匹配结果”，不能替代医师诊断。"
        )

    def _decision_prompt(
        self,
        state: LLMTriageSession,
        *,
        force_conclude: bool,
        must_ask: bool,
        avoid_repeat: bool = False,
    ) -> str:
        max_rounds = max(1, self.settings.max_triage_rounds)
        min_rounds = self._min_rounds(state)
        lines = [
            f"【就诊人】{state.sex}，{state.age_group}",
            f"【儿童上下文】{state.child_context}",
            f"【原始主诉】{state.original_query}",
        ]
        if state.understanding:
            lines.append(f"【对主诉的初步理解】{state.understanding}")
        lines.append(
            f"【轮数】已追问 {state.rounds} 轮，最多 {max_rounds} 轮，"
            f"至少 {min_rounds} 轮后才可下结论。"
        )
        if state.history:
            lines.append("【问答记录】")
            for item in state.history:
                options = "、".join(item.get("options") or [])
                lines.append(
                    f"第{item['round']}轮 问：{item['question']}"
                    f"（选项：{options}） 答：{item['answer']}"
                    f"（系统归一化：{item.get('normalized', '')}）"
                )
        else:
            lines.append("【问答记录】尚未追问。")
        suggestions = self._suggest_features(state)
        if suggestions:
            lines.append(
                "【系统建议优先核对的症状特征】"
                + "、".join(suggestions)
                + "（请优先从中选择一个症状单独提问，不要合并多个症状；若确有更好的问题也可自主选择）"
            )
        lines.append("【当前候选条目】")
        for entry in state.candidates:
            marks = []
            if entry.otc_blocked:
                marks.append("OTC不适用")
            if entry.urgent:
                marks.append("RedFlag条目")
            if entry.is_child:
                marks.append("儿童")
            lines.append(
                f"编号 {entry.number}｜名称：{entry.title}｜"
                f"疾病名称：{entry.condition}｜分类：{entry.section}｜"
                f"初始匹配度：{state.candidate_scores.get(entry.number, 1.0):.2f}｜"
                f"标记：{'、'.join(marks) or '无'}"
            )
            lines.append(f"  常见症状：{_short(entry.symptoms_text, 500)}")
            askable = self.kb.askable_features(entry)[:15]
            if askable:
                lines.append("  可核对特征：" + "、".join(askable))
        if state.llm_notes:
            lines.append("【系统执行记录】" + "；".join(state.llm_notes[-4:]))
        lines.append(
            "【知识库就医警示词】" + "、".join(self._red_flag_terms())
        )
        if force_conclude:
            lines.append(
                "【本轮硬性要求】已到最大追问轮数，必须立即输出 conclude，"
                "不能提问或检索知识库。"
            )
        elif avoid_repeat:
            lines.append(
                "【本轮硬性要求】不要重复已经问过的问题；请换一个不同的问题，"
                "或直接给出有依据的结论。"
            )
        elif must_ask:
            lines.append(
                "【本轮硬性要求】现在必须输出一个 ask 问题来继续区分候选，不能下结论。"
            )
        else:
            lines.append("【本轮要求】请输出下一步的 JSON 动作。")
        return "\n".join(lines)

    def _suggest_features(self, state: LLMTriageSession) -> list[str]:
        """借用规则引擎的区分度算法，给大模型提供几个优先核对的特征。"""
        scored = [
            ScoredEntry(entry, state.candidate_scores.get(entry.number, 1.0))
            for entry in state.candidates
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        asked = list(state.asked_features)
        if state.candidates:
            top = max(
                state.candidates,
                key=lambda entry: state.candidate_scores.get(entry.number, 1.0),
            )
            for feature in self.kb.askable_features(top):
                if features_match(state.original_query, feature) and feature not in asked:
                    asked.append(feature)
        suggestions: list[str] = []
        for _ in range(3):
            question = self.kb.choose_question(scored, asked, True)
            if question is None or question.kind != "feature":
                break
            feature = question.feature
            if feature not in suggestions:
                suggestions.append(feature)
            asked.append(feature)
        return suggestions

    # --------------------------------------------------------------- results

    def _make_citation(self, entry, index: int) -> Citation:
        return Citation(
            id=f"E{index}",
            source="document",
            title=f"{self.kb.title} · 第{entry.number}条 {entry.title}",
            snippet=_short(
                entry.symptoms_text
                or entry.medication_text
                or entry.usage_text,
                self.settings.citation_snippet_chars,
            ),
            kind="知识库条目",
            entry_number=entry.number,
        )

    def _finalize(self, state: LLMTriageSession, decision: dict) -> PipelineResult:
        confidence = str(decision.get("confidence") or "low").strip().lower()
        if confidence not in ("high", "medium", "low"):
            confidence = "low"
        summary = str(decision.get("summary") or "").strip()
        differential = decision.get("differential")
        entry_number = self._as_int(decision.get("entry_number"))
        entry = self.kb.by_number.get(entry_number) if entry_number is not None else None
        if confidence in ("high", "medium") and entry is not None:
            supported, contradicted = self._entry_evidence(state, entry)
            if state.evidence:
                if contradicted > supported:
                    confidence = "low"
                elif supported == 0 and confidence == "high":
                    confidence = "medium"
            if confidence in ("high", "medium"):
                return self._finalize_single(
                    state, entry, confidence, summary, differential
                )

        numbers: list[int] = []
        for number in [
            entry_number,
            *self._int_list(decision.get("entry_numbers")),
            *[item.number for item in state.candidates],
        ]:
            if number in self.kb.by_number and number not in numbers:
                numbers.append(number)
            if len(numbers) >= 3:
                break
        return self._finalize_uncertain(state, numbers, summary)

    def _finalize_single(
        self,
        state: LLMTriageSession,
        entry,
        confidence: str,
        summary: str,
        differential,
    ) -> PipelineResult:
        citation = self._make_citation(entry, 1)
        sections: list[dict] = [
            {
                "kind": "patient",
                "title": "就诊人",
                "content": f"{state.sex} · {state.age_group}",
            }
        ]
        if entry.support:
            heading = f"知识库中最接近的条目：第{entry.number}条 {entry.title}"
        else:
            heading = f"最可能的病症（知识库匹配）：{entry.display_name}"
        sections.append(
            {
                "kind": "verdict",
                "title": "判断结果",
                "content": f"{heading} [E1]",
            }
        )
        level = {"high": "高", "medium": "中等"}.get(confidence, "中等")
        supported, contradicted = self._entry_evidence(state, entry)
        match_text = f"大模型综合判断为{level}置信度（共 {state.rounds} 轮问诊）。"
        if state.evidence:
            match_text += (
                f"\n该条目相关症状特征已确认 {supported} 项、"
                f"被否认 {contradicted} 项。"
            )
        sections.append(
            {"kind": "match", "title": "匹配情况", "content": match_text}
        )
        if entry.otc_blocked:
            sections.append(
                {
                    "kind": "warning",
                    "title": "重要提示",
                    "content": (
                        "知识库将该条目标注为“OTC 不适用 / 需医生评估”，"
                        "请勿自行用药；以下内容仅作就医沟通参考。"
                    ),
                }
            )
        if summary:
            sections.append(
                {"kind": "analysis", "title": "医生分析", "content": summary}
            )
        if isinstance(differential, list) and differential:
            parts: list[str] = []
            for item in differential[:5]:
                if not isinstance(item, dict):
                    continue
                number = self._as_int(item.get("entry_number"))
                diff_entry = self.kb.by_number.get(number) if number else None
                if diff_entry is None:
                    continue
                name = diff_entry.display_name
                supported, contradicted = self._entry_evidence(state, diff_entry)
                checked = self._checked_feature_count(state, diff_entry)
                if checked == 0:
                    verdict = "未充分核对"
                    reason = "尚未询问该条目的相关症状"
                elif contradicted > supported:
                    verdict = "不支持"
                    reason = (
                        f"已核对 {checked} 项相关症状，"
                        f"否认 {contradicted} 项、确认 {supported} 项"
                    )
                elif supported > 0:
                    verdict = "支持" if supported > contradicted else "存疑"
                    reason = (
                        f"已核对 {checked} 项相关症状，"
                        f"确认 {supported} 项、否认 {contradicted} 项"
                    )
                else:
                    verdict = "未充分核对"
                    reason = f"已核对 {checked} 项相关症状，尚不足以确认"
                parts.append(f"{name}（{verdict}）：{reason}")
            if parts:
                sections.append(
                    {
                        "kind": "differential",
                        "title": "鉴别判断",
                        "content": "\n".join(parts),
                    }
                )
        if entry.symptoms_text:
            sections.append(
                {
                    "kind": "symptoms",
                    "title": "知识库常见表现",
                    "content": entry.symptoms_text,
                }
            )
        if entry.medication_text:
            sections.append(
                {
                    "kind": "medication",
                    "title": "建议用药（知识库原文）",
                    "content": entry.medication_text,
                }
            )
        else:
            sections.append(
                {
                    "kind": "medication",
                    "title": "建议用药",
                    "content": "知识库该条目未单独设置“建议用药”字段。",
                }
            )
        if entry.precautions_text:
            sections.append(
                {
                    "kind": "precautions",
                    "title": "药物注意事项",
                    "content": entry.precautions_text,
                }
            )
        if entry.usage_text:
            sections.append(
                {
                    "kind": "usage",
                    "title": "使用说明 / 何时就医",
                    "content": entry.usage_text,
                }
            )

        result = PipelineResult(
            status="answered",
            trace_id=state.trace_id,
            answer=_sections_to_text(sections),
            citations=[citation],
            disclaimer=self.settings.disclaimer,
            extra={
                "entry_number": entry.number,
                "entry_numbers": [entry.number],
                "entry_title": entry.title,
                "condition": entry.display_name,
                "confidence": confidence,
                "rounds": state.rounds,
                "otc_blocked": entry.otc_blocked,
                "support_entry": entry.support,
                "urgent": False,
                "sex": state.sex,
                "age_group": state.age_group,
                "llm": True,
                "model": self._client.model,
                "answer_sections": sections,
            },
        )
        self._log(state, result)
        return result

    def _finalize_uncertain(
        self, state: LLMTriageSession, numbers: list[int], summary: str
    ) -> PipelineResult:
        entries = [self.kb.by_number[n] for n in numbers if n in self.kb.by_number]
        citations = [
            self._make_citation(entry, index)
            for index, entry in enumerate(entries, start=1)
        ]
        sections: list[dict] = [
            {
                "kind": "patient",
                "title": "就诊人",
                "content": f"{state.sex} · {state.age_group}",
            }
        ]
        if len(entries) == 1:
            warning_text = (
                "当前信息仍不足以确认以下条目与您的症状相符，"
                "知识库中最接近的条目是："
            )
        else:
            warning_text = (
                "当前多轮信息仍不足以锁定单一病症。知识库中最接近的条目有以下 "
                f"{len(entries)} 个："
            )
        sections.append(
            {"kind": "warning", "title": "暂不能确定", "content": warning_text}
        )
        if summary:
            sections.append(
                {"kind": "analysis", "title": "医生分析", "content": summary}
            )
        if entries:
            sections.append(
                {
                    "kind": "options",
                    "title": "最接近的条目",
                    "content": "\n".join(
                        f"{index}. {entry.display_name}（第{entry.number}条） [E{index}]"
                        for index, entry in enumerate(entries, start=1)
                    ),
                }
            )
        sections.append(
            {
                "kind": "note",
                "title": "下一步",
                "content": (
                    "请补充更具体的症状，或直接咨询医生/药师；"
                    "确认前不要自行按其中任一方案用药。不能据此确诊。"
                    "点击对应出处可查看知识库原文。"
                ),
            }
        )
        result = PipelineResult(
            status="answered",
            trace_id=state.trace_id,
            answer=_sections_to_text(sections),
            citations=citations,
            disclaimer=self.settings.disclaimer,
            extra={
                "entry_number": entries[0].number if entries else None,
                "entry_numbers": [entry.number for entry in entries],
                "confidence": "low",
                "rounds": state.rounds,
                "urgent": False,
                "sex": state.sex,
                "age_group": state.age_group,
                "llm": True,
                "model": self._client.model,
                "answer_sections": sections,
            },
        )
        self._log(state, result)
        return result

    def _urgent_result(
        self, state: LLMTriageSession, matched_terms: list[str], advice: str
    ) -> PipelineResult:
        related = self.kb.find_red_flag_entries(matched_terms, limit=1)
        citation = None
        sections: list[dict] = [
            {
                "kind": "urgent",
                "title": "立即就医提示",
                "content": (
                    "您描述的情况包含知识库中的就医警示信号："
                    + "、".join(matched_terms)
                    + "。\n知识库提示：出现这些情况应中止自行用药，"
                    "尽快就医 / 急诊，不要用 OTC 止痛药、止泻药或退热药掩盖症状。"
                ),
            },
            {
                "kind": "patient",
                "title": "就诊人",
                "content": f"{state.sex} · {state.age_group}",
            },
        ]
        if advice:
            sections.append(
                {"kind": "advice", "title": "大模型建议", "content": advice}
            )
        entry = related[0][0] if related else None
        if entry is not None:
            citation = self._make_citation(entry, 1)
            sections.append(
                {
                    "kind": "verdict",
                    "title": "相关条目",
                    "content": f"第{entry.number}条 {entry.title} [E1]",
                }
            )
            if entry.usage_text:
                sections.append(
                    {"kind": "usage", "title": "使用说明", "content": entry.usage_text}
                )
            if entry.precautions_text:
                sections.append(
                    {
                        "kind": "precautions",
                        "title": "药物注意事项",
                        "content": entry.precautions_text,
                    }
                )
        result = PipelineResult(
            status="answered",
            trace_id=state.trace_id,
            answer=_sections_to_text(sections),
            citations=[citation] if citation else [],
            disclaimer=self.settings.disclaimer,
            extra={
                "urgent": True,
                "entry_number": entry.number if entry else None,
                "entry_numbers": [entry.number] if entry else [],
                "condition": entry.display_name if entry else None,
                "confidence": "urgent",
                "rounds": state.rounds,
                "sex": state.sex,
                "age_group": state.age_group,
                "llm": True,
                "model": self._client.model,
                "answer_sections": sections,
            },
        )
        self._log(state, result)
        return result

    def _refuse(self, state: LLMTriageSession, message: str) -> PipelineResult:
        result = PipelineResult(
            status="refused",
            trace_id=state.trace_id,
            refusal_reason="no_symptom_match",
            refusal_message=message,
        )
        self._log(state, result)
        return result

    def _llm_failure(
        self, state: LLMTriageSession, exc: Exception
    ) -> PipelineResult:
        result = PipelineResult(
            status="refused",
            trace_id=state.trace_id,
            refusal_reason="llm_error",
            refusal_message=(
                "大模型接口暂时不可用，请稍后重试或检查 API Key / 接口配置。"
                f"（{exc}）"
            ),
        )
        self._log(state, result)
        return result

    # --------------------------------------------------------------- helpers

    def _all_candidate_features(self, state: LLMTriageSession) -> list[str]:
        features: list[str] = []
        for entry in state.candidates:
            for feature in self.kb.askable_features(entry):
                if feature not in features:
                    features.append(feature)
        return features

    @staticmethod
    def _resolve_feature(feature: str, all_features: list[str]) -> str | None:
        text = (feature or "").strip()
        if not text:
            return None
        for item in all_features:
            if features_match(text, item):
                return item
        key = normalize_match(text)
        if not key:
            return None
        for item in all_features:
            normalized = normalize_match(item)
            if len(normalized) >= 2 and (
                normalized in key or key in normalized
            ):
                return item
        return None

    def _infer_checks(
        self, state: LLMTriageSession, decision: dict, question_text: str
    ) -> list[str]:
        all_features = self._all_candidate_features(state)
        checks: list[str] = []
        for raw in self._string_list(decision.get("checks"), 4):
            matched = self._resolve_feature(raw, all_features)
            if matched and matched not in checks:
                checks.append(matched)
        if not checks:
            question_key = normalize_match(question_text)
            for feature in all_features:
                normalized = normalize_match(feature)
                if len(normalized) >= 2 and normalized in question_key:
                    checks.append(feature)
                    if len(checks) >= 2:
                        break
        return checks[:2]

    def _apply_evidence(
        self, state: LLMTriageSession, feature: str, answer_kind: str
    ) -> None:
        state.evidence.append(
            {"feature": feature, "answer": answer_kind, "round": state.rounds}
        )
        scored = [
            ScoredEntry(entry, state.candidate_scores.get(entry.number, 1.0))
            for entry in state.candidates
        ]
        question = TriageQuestion(
            kind="feature",
            feature=feature,
            prompt=feature,
            options=["是", "否", "不确定"],
        )
        scored = self.kb.update_candidates(scored, question, answer_kind)
        scored.sort(key=lambda item: item.score, reverse=True)
        state.candidates = [item.entry for item in scored]
        state.candidate_scores = {
            item.entry.number: float(item.score) for item in scored
        }

    def _entry_evidence(self, state: LLMTriageSession, entry) -> tuple[int, int]:
        supported = 0
        contradicted = 0
        for item in state.evidence:
            feature = str(item.get("feature") or "")
            answer = item.get("answer")
            has_feature = any(
                features_match(feature, entry_feature)
                and not is_negative_feature(entry_feature)
                for entry_feature in entry.features
            )
            if answer == "yes":
                if has_feature:
                    supported += 1
                else:
                    contradicted += 1
            elif answer == "no" and has_feature:
                contradicted += 1
        return supported, contradicted

    def _entry_checked(self, state: LLMTriageSession, entry) -> bool:
        for item in state.evidence:
            feature = str(item.get("feature") or "")
            if any(
                features_match(feature, entry_feature)
                and not is_negative_feature(entry_feature)
                for entry_feature in entry.features
            ):
                return True
        return False

    def _checked_feature_count(
        self, state: LLMTriageSession, entry
    ) -> int:
        features: set[str] = set()
        for item in state.evidence:
            feature = str(item.get("feature") or "")
            if any(
                features_match(feature, entry_feature)
                and not is_negative_feature(entry_feature)
                for entry_feature in entry.features
            ):
                features.add(feature)
        return len(features)

    def _red_flag_terms(self) -> list[str]:
        terms = list(dict.fromkeys([*self.kb.red_flag_phrases, *_EXTRA_RED_FLAG_HINTS]))
        return terms

    def _ambiguous_red_flag_question(self, text: str) -> bool:
        """警示词只出现在括号补充里（如“腹泻（黏液脓血便）”）时，不能据此直接触发。"""
        if not self.kb.detect_red_flags(text):
            return False
        return not self.kb.detect_red_flags(_strip_parentheticals(text))

    def _clean_red_flag_question_flags(
        self, text: str, age_group: str
    ) -> list[str]:
        """只对单一、明确的警示症状问题做程序化立即就医触发。

        复合问题（含“或”“、”等）交给大模型结合患者回答判断，避免
        “是否伴有腹泻（黏液脓血便）”里患者只是回答“腹泻”却被误判为血便。
        """
        stripped = _strip_parentheticals(text)
        flags = self._red_flags_in(stripped, age_group)
        if not flags:
            return []
        if re.search(r"[、,，]|或者|或|以及|和|及", stripped):
            return []
        return flags

    def _red_flags_in(self, text: str, age_group: str) -> list[str]:
        matched = self.kb.detect_red_flags(text)
        for flag in self.kb.profile_red_flags(age_group, text):
            if flag not in matched:
                matched.append(flag)
        return matched

    @staticmethod
    def _string_list(value, limit: int = 6) -> list[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return []
        result: list[str] = []
        for item in value:
            text = str(item).strip()
            if text and text not in result:
                result.append(text)
            if len(result) >= limit:
                break
        return result

    @staticmethod
    def _as_int(value) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value.strip())
        return None

    def _int_list(self, value) -> list[int]:
        result: list[int] = []
        if not isinstance(value, (list, tuple)):
            return result
        for item in value:
            number = self._as_int(item)
            if number is not None and number not in result:
                result.append(number)
        return result

    def _log(self, state: LLMTriageSession, result: PipelineResult) -> None:
        record = {
            "trace_id": state.trace_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": result.status,
            "kb_file": self.kb.source_file,
            "original_query": state.original_query,
            "user_turns": list(state.user_turns),
            "sex": state.sex,
            "age_group": state.age_group,
            "rounds": state.rounds,
            "question": result.question,
            "options": result.options,
            "state_token": result.state_token,
            "candidates": [
                {
                    "number": entry.number,
                    "title": entry.title,
                    "score": 1.0,
                }
                for entry in state.candidates
            ],
            "asked_features": list(state.asked_features),
            "confirmed": list(state.confirmed),
            "denied": list(state.denied),
            "history": state.history,
            "llm_notes": state.llm_notes,
            "llm_model": self._client.model,
            "understanding": state.understanding,
            "answer": result.answer,
            "citations": to_jsonable(result.citations),
            "refusal_reason": result.refusal_reason,
            "refusal_message": result.refusal_message,
            "extra": result.extra,
        }
        self._audit.log(record)
