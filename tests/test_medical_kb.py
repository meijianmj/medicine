from __future__ import annotations

from pathlib import Path

import pytest

from medqa.medical_kb import MedicalKnowledgeBase
from medqa.medical_kb.graph import build_graph


def test_parse_human_docx_format(kb):
    assert len(kb.entries) == 10
    assert len(kb.condition_entries) == 9
    assert kb.red_flag_phrases == [
        "黑便",
        "呕血",
        "剧烈腹痛",
        "呼吸困难",
        "意识改变",
        "3月龄以下发热",
        "单侧水疱伴疼痛",
    ]

    cold = kb.by_number[1]
    assert cold.condition == "普通感冒"
    assert "急性鼻咽炎" in cold.aliases
    assert "鼻塞" in cold.features and "头痛" in cold.features
    assert not cold.otc_blocked
    assert not cold.support

    tension = kb.by_number[3]
    assert "双侧压迫感或紧箍感" in tension.features
    assert tension.otc_blocked is False

    migraine = kb.by_number[4]
    assert "单侧的中重度搏动性疼痛" in migraine.features
    assert "恶心" in migraine.features

    child_diarrhea = kb.by_number[6]
    assert child_diarrhea.is_child is True
    assert not child_diarrhea.support

    pancreatitis = kb.by_number[8]
    assert pancreatitis.otc_blocked is True
    assert pancreatitis.urgent is True

    asthma = kb.by_number[9]
    assert asthma.otc_blocked is True

    ors = kb.by_number[10]
    assert ors.support is True


def test_search_candidates_and_child_context(kb):
    cleaned, candidates, child_context = kb.search("头疼")
    assert cleaned == "头痛"
    assert child_context == "unknown"
    top_titles = {item.entry.title for item in candidates[:2]}
    assert top_titles == {"紧张型头痛", "偏头痛急性期"}
    assert candidates[0].score == 1.0

    _cleaned, diarrhea_candidates, _ = kb.search("拉肚子")
    titles = [item.entry.title for item in diarrhea_candidates]
    assert titles[0].startswith("急性腹泻")
    assert any(title.startswith("儿童腹泻") for title in titles)

    _cleaned, flagged, _ = kb.search("发烧咳嗽")
    titles = [item.entry.title for item in flagged]
    assert any(title.startswith("普通感冒") for title in titles)
    assert any(title.startswith("流行性感冒") for title in titles)

    _cleaned, no_candidates, _ = kb.search("今天天气不错")
    assert no_candidates == []


def test_red_flag_detection(kb):
    assert "剧烈腹痛" in kb.detect_red_flags("肚子疼得厉害")
    assert "剧烈腹痛" in kb.detect_red_flags("腹痛难忍")
    assert "呼吸困难" in kb.detect_red_flags("胸闷喘不上气")
    assert "3月龄以下发热" in kb.detect_red_flags("3月龄以下发烧")
    assert "黑便" not in kb.detect_red_flags("没有黑便")

    related = kb.find_red_flag_entries(["剧烈腹痛"])
    assert related and related[0][0].number == 8


def test_negated_mentions_are_not_symptoms():
    from medqa.medical_kb.text import extract_features, is_negative_feature

    features = extract_features("阵发性喷嚏、清水样流涕、鼻塞。过敏性鼻炎无发热，症状以鼻痒为主。")
    assert "发热" not in features
    assert is_negative_feature("无发热")
    assert not is_negative_feature("无尿")


def test_colloquial_pain_wording_is_understood():
    from medqa.medical_kb.text import clean_query

    assert clean_query("尿疼") == "尿痛"
    assert clean_query("小便疼") == "尿痛"
    assert clean_query("撒尿疼") == "尿痛"
    assert clean_query("尿的时候疼") == "尿痛"


def test_search_adds_related_differential_for_vague_symptom(tmp_path):
    kb_path = tmp_path / "鉴别数据库.md"
    kb_path.write_text(
        """# 鉴别测试库
## 一、呼吸系统
**1. 暑湿感冒**
**疾病名称**：暑湿感冒
**常见症状**：头晕、恶心、发热。
**2. 普通感冒**
**疾病名称**：普通感冒
**常见症状**：流涕、鼻塞、发热。
**3. 偏头痛**
**疾病名称**：偏头痛
**常见症状**：头痛、单侧、恶心、畏光。
""",
        encoding="utf-8",
    )
    kb = MedicalKnowledgeBase.from_file(str(kb_path))
    _cleaned, candidates, _ = kb.search("头晕", child_context="no", sex="男")
    titles = {item.entry.title for item in candidates}
    assert "普通感冒" in titles
    assert "偏头痛" in titles


def test_merge_knowledge_bases_keeps_unique_and_newer_entries(tmp_path):
    from medqa.medical_kb.loader import load_knowledge_bases

    old = tmp_path / "旧版.md"
    new = tmp_path / "新版.md"
    old.write_text(
        """# 旧库
## 一、分类
**1. 普通感冒**
**疾病名称**：普通感冒
**常见症状**：流涕。
**2. 酒精棉片**
**疾病名称**：皮肤消毒
**常见症状**：消毒皮肤。
""",
        encoding="utf-8",
    )
    new.write_text(
        """# 新库
## 一、分类
**1. 普通感冒**
**疾病名称**：普通感冒
**常见症状**：流涕、鼻塞、打喷嚏。
**2. 晕动症（口服）**
**疾病名称**：晕动症
**常见症状**：恶心。
**3. 晕动症（贴剂）**
**疾病名称**：晕动症
**常见症状**：恶心。
""",
        encoding="utf-8",
    )
    merged = load_knowledge_bases([old, new])
    titles = [entry.title for entry in merged.entries]
    assert len(merged.entries) == 4
    assert len({entry.number for entry in merged.entries}) == 4
    assert "晕动症（口服）" in titles and "晕动症（贴剂）" in titles
    assert "酒精棉片" in titles
    cold = next(entry for entry in merged.entries if entry.condition == "普通感冒")
    assert "鼻塞" in cold.features
    alcohol = next(entry for entry in merged.entries if entry.title == "酒精棉片")
    assert alcohol.number == 2
    assert alcohol.raw_text.startswith("2.")
    oral = next(entry for entry in merged.entries if entry.title == "晕动症（口服）")
    assert oral.number == 4
    assert merged.source_files == [str(old), str(new)]


def test_entry_marks_parsed(tmp_path):
    kb_path = tmp_path / "续编.md"
    kb_path.write_text(
        """# 续编
## 一、口腔与颌面
**1. 口腔扁平苔藓** ▲
**疾病名称**：口腔扁平苔藓
**常见症状**：白色网纹、黏膜粗糙。
**2. 地图舌** ★
**疾病名称**：地图舌
**常见症状**：舌背游走性斑块。
**3. 灼口综合征** ✕
**疾病名称**：灼口综合征
**常见症状**：舌部烧灼感。
""",
        encoding="utf-8",
    )
    from medqa.medical_kb.loader import load_knowledge_base

    parsed = load_knowledge_base(kb_path)
    assert len(parsed.entries) == 3
    assert [entry.title for entry in parsed.entries] == [
        "口腔扁平苔藓",
        "地图舌",
        "灼口综合征",
    ]
    assert parsed.entries[0].otc_blocked is True
    assert parsed.entries[1].otc_blocked is False
    assert parsed.entries[2].otc_blocked is True


def test_graph_structure(kb):
    graph = kb.graph()
    meta = graph["meta"]["counts"]
    assert meta["diseases"] == 9
    assert meta["care"] == 1
    assert meta["sections"] >= 1
    assert meta["symptoms"] >= 10
    assert meta["drugs"] >= 4
    assert meta["has_symptom"] >= 1
    assert meta["treated_by"] >= 1
    assert meta["contains"] == 10

    nodes = {node["id"]: node for node in graph["nodes"]}
    disease = next(
        node
        for node in nodes.values()
        if node["type"] == "disease" and node["properties"]["number"] == 4
    )
    assert disease["label"] == "偏头痛急性期"
    assert disease["properties"]["medication_text"]
    assert disease["properties"]["precautions_text"]
    assert disease["properties"]["usage_text"]

    symptom_labels = {
        node["label"] for node in graph["nodes"] if node["type"] == "symptom"
    }
    assert "单侧的中重度搏动性疼痛" in symptom_labels

    drug_labels = {
        node["label"] for node in graph["nodes"] if node["type"] == "drug"
    }
    assert {"对乙酰氨基酚", "布洛芬", "蒙脱石散"} <= drug_labels

    assert any(node["type"] == "care" for node in graph["nodes"])
    assert {edge["type"] for edge in graph["edges"]} >= {
        "CONTAINS",
        "HAS_SYMPTOM",
        "TREATED_BY",
    }


def test_kb_from_docx(tmp_path, kb):
    pytest.importorskip("docx")
    from docx import Document
    from medqa.medical_kb.loader import load_knowledge_base

    document = Document()
    # 复用测试知识库的 markdown 行作为段落内容，模拟用户的 .docx 结构
    for line in Path(kb.source_file).read_text(encoding="utf-8").splitlines():
        if line.strip():
            document.add_paragraph(line.strip())
    path = tmp_path / "医疗测试知识库.docx"
    document.save(path)

    parsed = load_knowledge_base(path)
    assert len(parsed.entries) == len(kb.entries)
    assert parsed.red_flag_phrases == kb.red_flag_phrases
    assert parsed.entries[3].features == kb.by_number[4].features
