from __future__ import annotations

import json

import pytest

from medqa.factory import create_pipeline
from medqa.llm import LLMError
from medqa.medical_kb.llm_pipeline import LLMTriagePipeline
from medqa.medical_kb.triage import classify_answer


class FakeClient:
    model = "fake-llm"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def chat(self, messages, **_kwargs):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("fake client 没有更多预设响应")
        return self.responses.pop(0)


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False)


def _llm_settings(settings):
    settings.llm_api_key = "test-key"
    settings.llm_base_url = "https://example.invalid/v1"
    settings.llm_model = "fake-llm"
    return settings


def test_factory_selects_llm_pipeline_when_enabled(settings):
    _llm_settings(settings)
    assert isinstance(create_pipeline(settings), LLMTriagePipeline)


def test_factory_requires_llm_key(settings):
    settings.llm_api_key = None
    with pytest.raises(RuntimeError):
        create_pipeline(settings)


def test_classify_answer_needs_clear_affirmative():
    assert classify_answer("有时候会腹泻", ["是", "否", "不确定"]) == "unknown"
    assert classify_answer("是", ["是", "否", "不确定"]) == "yes"
    assert classify_answer("有的", ["是", "否", "不确定"]) == "yes"
    assert classify_answer("没有", ["是", "否", "不确定"]) == "no"


def test_llm_full_flow_ask_then_conclude(kb, settings):
    _llm_settings(settings)
    client = FakeClient(
        [
            _json(
                {
                    "symptoms": ["头痛"],
                    "search_queries": ["头疼"],
                    "red_flags": [],
                    "summary": "患者主诉头痛。",
                }
            ),
            _json(
                {
                    "action": "ask",
                    "question": "头痛是单侧的吗？",
                    "options": ["是", "否", "不确定"],
                    "checks": ["单侧的中重度搏动性疼痛"],
                    "reason": "区分偏头痛与紧张型头痛",
                }
            ),
            _json(
                {
                    "action": "ask",
                    "question": "是否伴有恶心或畏光？",
                    "options": ["是", "否", "不确定"],
                    "checks": ["恶心", "畏光"],
                    "reason": "核对偏头痛核心症状",
                }
            ),
            _json(
                {
                    "action": "conclude",
                    "entry_number": 4,
                    "confidence": "high",
                    "entry_numbers": [4],
                    "summary": "单侧头痛并伴恶心/畏光，符合偏头痛。",
                    "differential": [
                        {"entry_number": 3, "verdict": "排除", "reason": "非双侧紧箍样"}
                    ],
                }
            ),
        ]
    )
    pipeline = LLMTriagePipeline(kb, settings, client=client)
    first = pipeline.start("头疼", sex="男", age_group="30-44岁")
    assert first.status == "need_user_input"
    assert first.question == "头痛是单侧的吗？"
    assert first.options == ["是", "否", "不确定"]
    token = first.state_token

    second = pipeline.resume(token, "是")
    assert second.status == "need_user_input"
    assert second.question == "是否伴有恶心或畏光？"
    assert second.options == ["是", "否", "不确定"]

    final = pipeline.resume(second.state_token, "是")
    assert final.status == "answered"
    assert final.extra["entry_number"] == 4
    assert final.extra["confidence"] == "high"
    assert final.extra["llm"] is True
    assert "偏头痛急性期" in final.answer
    assert "建议用药" in final.answer
    assert "单侧头痛并伴恶心/畏光" in final.answer
    assert [citation.id for citation in final.citations] == ["E1"]
    assert final.citations[0].entry_number == 4
    assert final.disclaimer
    kinds = [section["kind"] for section in final.extra["answer_sections"]]
    assert {"verdict", "match", "analysis", "medication", "precautions", "usage"} <= set(kinds)
    assert len(client.calls) == 4


def test_llm_handles_search_kb_action(kb, settings):
    _llm_settings(settings)
    client = FakeClient(
        [
            _json(
                {
                    "symptoms": ["头痛"],
                    "search_queries": ["头疼"],
                    "red_flags": [],
                    "summary": "患者头痛。",
                }
            ),
            _json({"action": "search_kb", "query": "拉肚子"}),
            _json(
                {
                    "action": "ask",
                    "question": "是否伴有腹泻？",
                    "options": ["是", "否", "不确定"],
                    "reason": "补充检索后确认相关症状",
                }
            ),
        ]
    )
    pipeline = LLMTriagePipeline(kb, settings, client=client)
    result = pipeline.start("头疼", sex="男", age_group="30-44岁")
    assert result.status == "need_user_input"
    assert result.question == "是否伴有腹泻？"
    # 第二次决策调用的 prompt 中应出现检索补充进来的“急性腹泻”候选
    assert "急性腹泻" in client.calls[2][1]["content"]


def test_llm_requires_question_before_concluding_too_early(kb, settings):
    _llm_settings(settings)
    client = FakeClient(
        [
            _json(
                {
                    "symptoms": ["头痛"],
                    "search_queries": ["头疼"],
                    "red_flags": [],
                    "summary": "患者头痛。",
                }
            ),
            _json(
                {
                    "action": "conclude",
                    "entry_number": 4,
                    "confidence": "high",
                    "entry_numbers": [4],
                    "summary": "过早结论",
                }
            ),
            _json(
                {
                    "action": "ask",
                    "question": "头痛是单侧还是双侧？",
                    "options": ["单侧", "双侧", "不确定"],
                }
            ),
        ]
    )
    pipeline = LLMTriagePipeline(kb, settings, client=client)
    result = pipeline.start("头疼", sex="男", age_group="30-44岁")
    assert result.status == "need_user_input"
    assert "单侧还是双侧" in result.question
    assert len(client.calls) == 3


def test_llm_red_flag_short_circuits_without_model_call(kb, settings):
    _llm_settings(settings)
    client = FakeClient([])
    pipeline = LLMTriagePipeline(kb, settings, client=client)
    result = pipeline.start("肚子疼得厉害", sex="男", age_group="30-44岁")
    assert result.status == "answered"
    assert result.extra["urgent"] is True
    assert result.answer.startswith("【立即就医提示】")
    assert client.calls == []


def test_llm_urgent_action(kb, settings):
    _llm_settings(settings)
    client = FakeClient(
        [
            _json(
                {
                    "symptoms": ["头痛"],
                    "search_queries": ["头疼"],
                    "red_flags": [],
                    "summary": "患者头痛。",
                }
            ),
            _json(
                {
                    "action": "urgent",
                    "matched_terms": ["雷击样头痛"],
                    "advice": "立即急诊。",
                }
            ),
        ]
    )
    pipeline = LLMTriagePipeline(kb, settings, client=client)
    result = pipeline.start("头疼", sex="男", age_group="30-44岁")
    assert result.status == "answered"
    assert result.extra["urgent"] is True
    assert "立即就医提示" in result.answer
    assert "立即急诊" in result.answer


def test_llm_error_returns_refusal(kb, settings):
    _llm_settings(settings)

    class BrokenClient:
        model = "broken"

        def chat(self, messages, **_kwargs):
            raise LLMError("boom")

    pipeline = LLMTriagePipeline(kb, settings, client=BrokenClient())
    result = pipeline.start("头疼", sex="男", age_group="30-44岁")
    assert result.status == "refused"
    assert result.refusal_reason == "llm_error"
    assert "大模型接口暂时不可用" in result.refusal_message


def _understand_response():
    return _json(
        {
            "symptoms": ["腹痛"],
            "search_queries": ["肚子疼"],
            "red_flags": [],
            "summary": "患者经常性腹痛。",
        }
    )


def test_free_text_starting_with_you_is_not_yes_and_not_urgent(kb, settings):
    _llm_settings(settings)
    settings.min_triage_rounds = 1
    client = FakeClient(
        [
            _understand_response(),
            _json(
                {
                    "action": "ask",
                    "question": "是否伴有腹泻？",
                    "options": ["是", "否", "不确定"],
                }
            ),
            _json(
                {
                    "action": "conclude",
                    "entry_number": None,
                    "confidence": "low",
                    "entry_numbers": [5],
                    "summary": "信息不足。",
                }
            ),
        ]
    )
    pipeline = LLMTriagePipeline(kb, settings, client=client)
    first = pipeline.start("经常性肚子疼", sex="女", age_group="18-29岁")
    assert first.status == "need_user_input"
    final = pipeline.resume(first.state_token, "有时候会腹泻")
    assert final.status == "answered"
    assert final.extra.get("urgent") is not True
    assert "血便" not in (final.answer or "")
    assert len(client.calls) == 3


def test_ambiguous_red_flag_question_is_rejected(kb, settings):
    _llm_settings(settings)
    client = FakeClient(
        [
            _understand_response(),
            _json(
                {
                    "action": "ask",
                    "question": "是否伴有腹泻（黏液脓血便）？",
                    "options": ["是", "否", "不确定"],
                }
            ),
            _json(
                {
                    "action": "ask",
                    "question": "是否伴有腹泻？",
                    "options": ["是", "否", "不确定"],
                }
            ),
        ]
    )
    pipeline = LLMTriagePipeline(kb, settings, client=client)
    result = pipeline.start("经常性肚子疼", sex="女", age_group="18-29岁")
    assert result.status == "need_user_input"
    assert result.question == "是否伴有腹泻？"
    assert len(client.calls) == 3


def test_clean_red_flag_question_yes_triggers_urgent(kb, settings):
    _llm_settings(settings)
    client = FakeClient(
        [
            _understand_response(),
            _json(
                {
                    "action": "ask",
                    "question": "您是否有血便？",
                    "options": ["是", "否", "不确定"],
                }
            ),
        ]
    )
    pipeline = LLMTriagePipeline(kb, settings, client=client)
    first = pipeline.start("经常性肚子疼", sex="女", age_group="18-29岁")
    assert first.status == "need_user_input"
    result = pipeline.resume(first.state_token, "是")
    assert result.status == "answered"
    assert result.extra["urgent"] is True
    assert result.answer.startswith("【立即就医提示】")
    assert "血便" in result.answer
    assert len(client.calls) == 2
