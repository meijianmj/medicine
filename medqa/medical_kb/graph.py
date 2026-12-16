"""把结构化知识库条目构建成可展示、可写入 Neo4j 的图谱数据。"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Iterable

from .models import KBEntry
from .text import normalize_match, strip_markdown


_DRUG_SUFFIX_RE = re.compile(
    r"^.{2,}(?:片|胶囊|颗粒|口服液|糖浆|口服溶液|溶液|散剂|散|丸|栓|凝胶|"
    r"乳膏|软膏|搽剂|滴眼液|滴耳液|滴鼻液|喷雾剂|喷雾|洗剂|贴片|贴剂|"
    r"含片|含漱液|混悬液|气雾剂|雾化液|咀嚼片|肠溶片|缓释片|控释片|"
    r"泡腾片|阴道片|阴道凝胶|阴道栓|凝胶剂|膏|酊|胶浆|膜|膜剂|绷带|"
    r"敷贴|创可贴|湿巾|棉片|露|油|吸入剂|粉雾剂|注射剂|注射液|混悬滴剂)$"
)
_DRUG_CLASS_RE = re.compile(
    r"^.{1,}(?:药|激素|泪液|益生菌|补液盐|NSAIDs|ORS|NRT|制剂)$"
)
_DRUG_INGREDIENT_RE = re.compile(
    r"(酚|芬|林|定|酮|唑|啶|嗪|碱|酸|醇|松|胺|尼|星|素|生|坦|平|昔|布|"
    r"沙星|洛韦|替芬|康唑|环素|西林|霉素|硝唑|孕酮|司他|雌醇|屈孕酮|糖|"
    r"锌|钙|铁|镁|磷|碘|铝|铋|硒|钼|锰|铬|钾|钠|氯|氟|溴|敏|德|海明|酯|醚|"
    r"汀|辛|棕|隆|呤|铵|磺|脲|胍|脒|肼|腙|酰胺|司坦|尼多|噻|哌|吡|吲|喹|"
    r"呋|噁|恶|拉唑|替丁|普利|沙坦|洛尔|地平|他汀|西泮|唑仑|可待因|吗啡|"
    r"咖啡因|伪麻黄碱|麻黄碱|对乙酰氨基|扑热息痛)"
)
_DRUG_BAD_RE = re.compile(
    r"不|的|何用|不推荐|不建议|不得|不能|不宜|禁止|避免|立即|须|需|医生|药师|处方|"
    r"年龄|体重|剂量|每日|每次|一次|疗程|首选|优先|辅助|预防|治疗|缓解|"
    r"使用|服用|含服|合并|同服|禁用|慎用|过敏|过量|风险|禁忌|冷敷|热敷|"
    r"坐浴|禁食|休息|训练|锻炼|护理|清洁|冲洗|更换|覆盖|包扎|抬高|制动|"
    r"保湿|润肤|润唇|洗发|干预|摄入|稀释|创可贴|敷料|湿巾|棉片|退热贴|"
    r"生理盐水|酒精|含铜|节育器|血压计|血糖|体温计|试纸|第一|核心|长期|"
    r"短期|二选一|之一|成分|大多|证据|有限|可靠|指南|公告|品种|规格|公示|"
    r"甲类|乙类|说明书|医保|遵医嘱|医院|科室|外科|内科|儿科|口腔科|皮肤科|"
    r"耳鼻喉科|眼科|妇科|急诊|观察|检查|评估|随访|监测|复诊|自愈|自限|"
    r"症状|疾病|感染|炎症|溃疡|出血|孕妇|哺乳|儿童|婴儿|成人|老年|"
    r"以下|以上|超过|大于|小于|以内|月龄|个月|小时|分钟|严重|轻度|重度|"
    r"明显|持续|反复|局部|全身|物理|温水|大量|少量|OTC|Agent|"
    r"mg|mL|ml|WHO|岁|天|周|"
    r"第[一二三四五六七八九十]代|是否|等于|大于|小于"
)
_DRUG_STOP = {
    "含片", "软膏", "乳膏", "凝胶", "洗剂", "颗粒", "口服液", "糖浆", "散",
    "丸", "栓", "酊", "胶囊", "片", "滴眼液", "滴耳液", "喷雾剂", "贴片",
    "贴剂", "敷料", "湿巾", "棉片", "创可贴", "生理盐水", "酒精",
    "医用退热贴", "眼睑清洁湿巾", "水胶体敷料", "无菌敷料", "润肤剂",
    "保湿剂", "水溶性润滑剂", "润唇膏", "稀释婴儿洗发水", "鼻腔冲洗器",
    "生理性海水鼻腔喷雾", "含铜宫内节育器", "人工泪液", "益生菌", "中成药",
    "抗生素", "处方药", "激素", "抗酸药", "抑酸药", "促动力药", "解痉药",
    "局部麻醉剂", "皮质类固醇", "收敛剂", "保护剂", "血管收缩剂",
    "渗透性泻药", "刺激性泻药", "鼻用激素", "鼻用糖皮质激素",
    "第二代口服抗组胺药", "抗组胺药", "鼻用减充血剂", "弱效外用激素",
    "弱效外用糖皮质激素", "复方感冒药", "感冒药", "止痛药", "退热药",
    "退烧药", "止咳药", "止泻药", "抗真菌药", "抗菌药", "消毒剂",
    "抗病毒药", "补液盐", "口服补液盐", "口服补液盐III", "维生素",
    "微量元素", "复方感冒药", "止痛药",
    "含漱液", "咀嚼片", "补液盐III", "HRT", "黏膜",
}
_DRUG_PREFIX_RE = re.compile(
    r"^(?:选|用|可|予|给予|以|为|其|的|一|1种|1|一种|若|如|合并|伴|有|存在|"
    r"并|或|和|及|与|以及|口服|外用|局部)+"
)
_DRUG_SPLIT_RE = re.compile(
    r"[、，,；;。：:/（(）)\s]+|——|—|或|和|及|与|以及|如|例如|包括|可选|"
    r"可选用|选用|选|首选|推荐|建议|使用|可用|给予|中成药|一种|等"
)


def _clean_drug_piece(piece: str) -> str:
    piece = strip_markdown(piece)
    piece = re.sub(r"[（(][^）)]*[）)]", "", piece)
    piece = piece.strip(" 　\t：:；;，,。\"“”")
    piece = _DRUG_PREFIX_RE.sub("", piece).strip()
    return piece


def _drug_token_ok(token: str, known_terms: set[str], *, bold: bool) -> bool:
    if len(token) < 2 or len(token) > 18:
        return False
    if token in _DRUG_STOP:
        return False
    if normalize_match(token) in known_terms:
        return False
    if any(ch in token for ch in "“”\"'()（）[]【】"):
        return False
    if _DRUG_BAD_RE.search(token):
        return False
    if "口服" in token and not token.endswith(("口服液", "口服溶液")):
        return False
    if _DRUG_SUFFIX_RE.fullmatch(token):
        return True
    if _DRUG_CLASS_RE.fullmatch(token):
        return True
    # 没有剂型后缀的活性成分名，按药品通用名词干识别（如“对乙酰氨基酚”“布洛芬”）
    return bold and len(token) <= 14 and bool(_DRUG_INGREDIENT_RE.search(token))


def extract_drug_names(entry: KBEntry, known_terms: set[str]) -> list[str]:
    """从建议用药文本中抽取药物名。

    规则：优先读取原文中的 **加粗** 片段，再补充带剂型后缀的普通片段。
    这是离线基线；复杂表述/新文档建议替换为 LLM 抽取后人工复核。
    """
    markup = entry.medication_markup or entry.medication_text
    found: list[str] = []

    def add(token: str, bold: bool) -> None:
        token = _clean_drug_piece(token)
        if not _drug_token_ok(token, known_terms, bold=bold):
            return
        if token not in found:
            found.append(token)

    for match in re.finditer(r"\*\*(.+?)\*\*", markup):
        for piece in _DRUG_SPLIT_RE.split(match.group(1)):
            cleaned = _clean_drug_piece(piece)
            if cleaned:
                add(cleaned, bold=True)

    plain = markup.replace("**", "")
    plain = re.sub(r"[（(][^）)]*[）)]", " ", plain)
    for piece in _DRUG_SPLIT_RE.split(plain):
        cleaned = _clean_drug_piece(piece)
        if cleaned:
            add(cleaned, bold=False)
    return found


def build_graph(kb) -> dict:
    known_terms: set[str] = set()
    for entry in kb.entries:
        for text in [entry.title, entry.condition, entry.disease_name_raw, *entry.aliases]:
            key = normalize_match(text)
            if key:
                known_terms.add(key)
        for feature in entry.features:
            key = normalize_match(feature)
            if key:
                known_terms.add(key)

    sections = list(kb.sections)
    section_ids = {section: f"section:{index}" for index, section in enumerate(sections)}
    nodes: list[dict] = []
    edges: list[dict] = []
    edge_seen: set[tuple[str, str, str]] = set()
    symptom_nodes: dict[str, dict] = {}
    drug_nodes: dict[str, dict] = {}
    drug_counts: Counter[str] = Counter()
    symptom_counts: Counter[str] = Counter()

    for section in sections:
        nodes.append(
            {
                "id": section_ids[section],
                "type": "section",
                "label": section,
                "properties": {"name": section},
            }
        )

    for entry in kb.entries:
        entry.drug_names = extract_drug_names(entry, known_terms)
        node_type = "care" if entry.support else "disease"
        node_id = f"{node_type}:{entry.number}"
        nodes.append(
            {
                "id": node_id,
                "type": node_type,
                "label": entry.display_name,
                "properties": {
                    "number": entry.number,
                    "title": entry.title,
                    "disease_name": entry.disease_name_raw,
                    "condition": entry.condition,
                    "section": entry.section,
                    "support": entry.support,
                    "is_child": entry.is_child,
                    "otc_blocked": entry.otc_blocked,
                    "urgent": entry.urgent,
                    "aliases": entry.aliases,
                    "symptom_count": len(entry.features),
                    "drug_count": len(entry.drug_names),
                    "symptoms_text": entry.symptoms_text,
                    "medication_text": entry.medication_text,
                    "precautions_text": entry.precautions_text,
                    "usage_text": entry.usage_text,
                    "source_file": entry.source_file,
                },
            }
        )
        section = section_ids.get(entry.section)
        if section:
            key = (section, node_id, "CONTAINS")
            if key not in edge_seen:
                edge_seen.add(key)
                edges.append(
                    {
                        "source": section,
                        "target": node_id,
                        "type": "CONTAINS",
                        "label": "包含",
                    }
                )

        for feature in entry.features:
            key = normalize_match(feature)
            if not key:
                continue
            symptom_counts[key] += 1
            if key not in symptom_nodes:
                node = {
                    "id": f"symptom:{len(symptom_nodes)}",
                    "type": "symptom",
                    "label": feature,
                    "properties": {"name": feature},
                }
                symptom_nodes[key] = node
                nodes.append(node)
            symptom_node = symptom_nodes[key]
            edge_key = (node_id, symptom_node["id"], "HAS_SYMPTOM")
            if edge_key not in edge_seen:
                edge_seen.add(edge_key)
                edges.append(
                    {
                        "source": node_id,
                        "target": symptom_node["id"],
                        "type": "HAS_SYMPTOM",
                        "label": "常见症状",
                    }
                )

        for drug in entry.drug_names:
            key = normalize_match(drug)
            if not key:
                continue
            drug_counts[key] += 1
            if key not in drug_nodes:
                node = {
                    "id": f"drug:{len(drug_nodes)}",
                    "type": "drug",
                    "label": drug,
                    "properties": {"name": drug},
                }
                drug_nodes[key] = node
                nodes.append(node)
            drug_node = drug_nodes[key]
            edge_key = (node_id, drug_node["id"], "TREATED_BY")
            if edge_key not in edge_seen:
                edge_seen.add(edge_key)
                edges.append(
                    {
                        "source": node_id,
                        "target": drug_node["id"],
                        "type": "TREATED_BY",
                        "label": "建议用药",
                    }
                )

    for key, node in symptom_nodes.items():
        node["properties"]["degree"] = symptom_counts[key]
    for key, node in drug_nodes.items():
        node["properties"]["degree"] = drug_counts[key]

    type_counts = Counter(node["type"] for node in nodes)
    edge_counts = Counter(edge["type"] for edge in edges)
    return {
        "meta": {
            "source_file": kb.source_file,
            "kb_title": kb.title,
            "entry_count": len(kb.entries),
            "section_count": len(sections),
            "counts": {
                "nodes": len(nodes),
                "edges": len(edges),
                "sections": type_counts.get("section", 0),
                "diseases": type_counts.get("disease", 0),
                "care": type_counts.get("care", 0),
                "symptoms": type_counts.get("symptom", 0),
                "drugs": type_counts.get("drug", 0),
                "contains": edge_counts.get("CONTAINS", 0),
                "has_symptom": edge_counts.get("HAS_SYMPTOM", 0),
                "treated_by": edge_counts.get("TREATED_BY", 0),
            },
            "built_at": datetime.now(timezone.utc).isoformat(),
        },
        "nodes": nodes,
        "edges": edges,
    }


def iter_graph_nodes(graph: dict, node_type: str | None = None) -> Iterable[dict]:
    for node in graph.get("nodes", []):
        if node_type is None or node.get("type") == node_type:
            yield node
