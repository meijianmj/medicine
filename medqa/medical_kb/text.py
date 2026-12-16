"""知识库文本清洗、口语归一化、症状特征与别名抽取。"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Iterable


def strip_markdown(text: str | None) -> str:
    return (text or "").replace("**", "").strip()


def clean_section(text: str) -> str:
    text = strip_markdown(text)
    text = re.sub(r"^[一二三四五六七八九十]+、\s*", "", text)
    text = re.sub(r"（第[^）]*）$", "", text)
    return text.strip()


def split_clauses(text: str) -> list[str]:
    """按句读切分，括号内不切；把单个字片段与相邻片段合并。"""
    text = (
        (text or "")
        .replace("——", "，")
        .replace("：", "，")
        .replace(":", "，")
        .replace("/", "，")
        .replace("／", "，")
    )
    delimiters = "、，,；;。！？!?\n"
    parts: list[str] = []
    buffer: list[str] = []
    depth = 0
    for ch in text or "":
        if ch in "（(":
            depth += 1
        elif ch in "）)":
            depth = max(0, depth - 1)
        if ch in delimiters and depth == 0:
            part = "".join(buffer).strip()
            if part:
                parts.append(part)
            buffer = []
        else:
            buffer.append(ch)
    part = "".join(buffer).strip()
    if part:
        parts.append(part)

    merged: list[str] = []
    pending = ""
    for part in parts:
        if len(part) == 1:
            if merged:
                merged[-1] += part
            else:
                pending += part
        else:
            merged.append((pending + part) if pending else part)
            pending = ""
    if pending:
        if merged:
            merged[-1] += pending
        else:
            merged.append(pending)
    return merged


# 口语 → 知识库用词的轻量归一化（只做文本对齐，不引入医学知识）
_COLLOQUIAL: list[tuple[str, str]] = [
    ("偏头疼", "偏头痛"),
    ("头疼", "头痛"),
    ("脑袋疼", "头痛"),
    ("脑袋痛", "头痛"),
    ("头不舒服", "头痛"),
    ("脑袋不舒服", "头痛"),
    ("脑袋沉", "头晕"),
    ("发烧", "发热"),
    ("拉肚子", "腹泻"),
    ("拉稀", "腹泻"),
    ("嗓子疼", "咽痛"),
    ("嗓子痛", "咽痛"),
    ("喉咙痛", "咽痛"),
    ("喉咙疼", "咽痛"),
    ("嗓子眼", "咽"),
    ("肚子疼", "腹痛"),
    ("肚子痛", "腹痛"),
    ("肚子不舒服", "腹痛"),
    ("牙疼", "牙痛"),
    ("胃疼", "胃痛"),
    ("流鼻涕", "流涕"),
    ("流鼻水", "流涕"),
    ("鼻水", "流涕"),
    ("打喷嚏", "喷嚏"),
    ("眼睛", "眼"),
    ("眼干", "眼干涩"),
    ("有痰", "痰液"),
    ("咳痰", "痰液"),
    ("气短", "气促"),
    ("胃胀", "腹胀"),
    # 常见口语部位/说法 → 知识库用词
    ("小便", "尿"),
    ("撒尿", "尿"),
    ("尿尿", "尿"),
    ("排尿", "尿"),
    ("嗓子", "咽"),
    ("喉咙", "咽"),
    ("牙齿", "牙"),
    ("耳朵", "耳"),
    ("鼻子堵", "鼻塞"),
    ("鼻子不通气", "鼻塞"),
    ("鼻子不通", "鼻塞"),
    ("鼻子", "鼻"),
    ("小肚子", "小腹"),
    ("肚子", "腹"),
    ("胸口", "胸"),
    ("膝盖", "膝"),
]

_QUERY_STOPWORDS = re.compile(
    r"我|你|他|她|有点|有些|感觉|觉得|最近|这几天|一直|总是|好像|可能|应该|"
    r"是不是|怎么办|用什么药|吃什么药|怎么回事|请问|一下|这个|那个|还有|而且|"
    r"并且|就是|的时候|时候|得厉害|很厉害|特别|严重|非常|很|太|了|的|在|是|有|和|并|都|也|还"
)


def _basic_clean(text: str) -> str:
    text = (text or "").lower()
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", text)


def _apply_colloquial(text: str) -> str:
    for source, target in _COLLOQUIAL:
        text = text.replace(source, target)
    # “疼”与“痛”是同义口语；保留“疼痛”这个词本身，避免变成“痛痛”
    text = re.sub(r"疼(?!痛)", "痛", text)
    return re.sub(r"(?<!瘙)痒", "瘙痒", text)


def normalize_match(text: str | None) -> str:
    """用于匹配的归一化形式。"""
    return _apply_colloquial(_basic_clean(text or ""))


def clean_query(text: str) -> str:
    """用户输入归一化：口语映射 + 去常见口水词。"""
    value = _apply_colloquial(_basic_clean(text or ""))
    for _ in range(2):
        value = _QUERY_STOPWORDS.sub("", value)
        value = _apply_colloquial(value)
    return value


_LEAD_PHRASES = sorted(
    [
        "可伴有", "可伴", "常伴有", "常伴", "伴有", "伴", "可有", "可出现",
        "可见", "出现", "多发生于", "好发于", "常见于", "多见于", "表现为",
        "常表现为", "多表现为", "常出现", "有时", "偶有", "偶", "早期可伴有",
        "早期可伴", "中后期", "早期", "晚期", "初起", "通常", "一般", "多",
        "常可", "常", "并", "或", "及", "且", "同时", "其中", "以", "随后",
        "依次", "然后", "此后", "继而", "首发症状", "首发", "最初", "初期",
        "可伴有", "也可", "亦可", "可能", "并常", "或同时", "通常为", "多为",
        "但", "部分患者", "多数患者", "少数患者", "有些患者", "常于", "多于",
    ],
    key=len,
    reverse=True,
)

_TAIL_CUT_RE = re.compile(
    r"(?:(?:需|须)?(?:立即)?(?:就诊|就医|急诊)|需就诊|须就诊|提示|必要时|"
    r"不自行|不要自行|应避免|排除).*$"
)
_DROP_FEATURE_RE = re.compile(
    r"就诊|就医|急诊|排除|不推荐|不得|禁止|立即|警惕|治疗|用药|服药|剂量|"
    r"月龄|孕妇|哺乳|成人|风险|辅助|可选|选用|适用|用于|首选|必要时|建议|"
    r"儿童|婴儿|婴幼儿|体检|明确病因|核心|处方|医生|药师|说明书|提示|"
    r"不自行|自行|须|需|鉴别|可分为|全程|预后|后果|潜伏期|前驱期|先兆期|"
    r"头痛期|恢复期|通常|尤其|部分患者|多数患者|少数患者|患者|服用|口服|"
    r"外用|含服|使用|替代|补充|补液|冲调|水温|不适合|长期|疗程|护理|检查|"
    r"评估|监测|住院|手术|青光眼|溃疡|尿潴留|痴呆|驾驶|酒精|加糖|加盐|"
    r"渗透压|温水|开水|牛奶|果汁|菜汤|饮食|忌|慎|不宜|避免|药|重于|轻于|"
    r"评估|摄|饮|"
    r"海拉明|拉敏|洛芬|沙芬|氨基酚|西替利嗪|氯雷他定|蒙脱石|补液盐|"
    r"退热贴|喷雾|洗剂|凝胶|乳膏|滴剂|颗粒|片剂|胶囊|软膏"
)
_DURATION_ONLY_RE = re.compile(r"^(超过|持续|每周|每月|[><≤≥]?\d)")
_STAT_ONLY_RE = re.compile(
    r"(?:\d|[<>≤≥])[^，。；;]{0,8}(?:分钟|小时|天|周|个月|月|年|岁|℃|kg|mL|毫升|秒)"
)
_SKIP_FEATURES = {
    "无特异性", "通常无症状", "无症状或非特异性", "无症状", "同晕动症",
    "辅助", "健康",
}

_GENERIC_FEATURE_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("发热", ("发热", "低热", "高热", "体温", "腋温")),
    ("咳嗽", ("咳嗽", "干咳")),
    ("流涕", ("流涕",)),
    ("鼻塞", ("鼻塞",)),
    ("喷嚏", ("喷嚏",)),
    ("咽痛", ("咽痛",)),
    ("头痛", ("头痛",)),
    ("恶心", ("恶心",)),
    ("呕吐", ("呕吐",)),
    ("腹泻", ("腹泻", "水样便", "排便次数增多", "大便次数增多")),
    ("便秘", ("便秘", "粪便干硬", "排便费力")),
    ("瘙痒", ("瘙痒",)),
    ("红斑", ("红斑",)),
    ("丘疹", ("丘疹",)),
]


def clean_feature(clause: str) -> str:
    text = strip_markdown(clause).strip(" ：:；;，,。")
    text = re.sub(r"^[^，；。]{1,10}为", "", text).strip()
    if text.startswith("以") and text.endswith("为主"):
        text = text[1:-2].strip()
    elif text.endswith("为主"):
        text = text[:-2].strip()
    changed = True
    while changed and text:
        changed = False
        for lead in _LEAD_PHRASES:
            if text.startswith(lead):
                text = text[len(lead) :].lstrip(" ：:，,")
                changed = True
                break
    return re.sub(r"\s+", "", text).strip(" ：:；;，,。").rstrip("不")


def extract_features(symptoms_text: str) -> list[str]:
    raw = strip_markdown(symptoms_text)
    # 症状字段现在也混有鉴别说明、病程和预警句；这些交给附录/其他字段处理
    raw = re.sub(
        r"[^。；;！？!?\n]*(?:鉴别|相比|并发症|缓解|重症|预后)[^。；;！？!?\n]*[。；;！？!?]?",
        "",
        raw,
    )
    # 含就医/用药提示的整句不作为“常见症状”特征（例如“牙痛或发热，口腔科就诊”）
    raw = "".join(
        sentence
        for sentence in re.split(r"(?<=[。；;！？!?\n])", raw)
        if sentence and not _WARNING_SENTENCE_RE.search(sentence)
    )
    features: list[str] = []
    for clause in split_clauses(raw):
        clause = _TAIL_CUT_RE.sub("", clause).strip()
        if not clause:
            continue
        feature = clean_feature(clause)
        if len(feature) < 2 or len(feature) > 40:
            continue
        if feature in _SKIP_FEATURES:
            continue
        if _DROP_FEATURE_RE.search(feature) or _DURATION_ONLY_RE.match(feature):
            continue
        if _STAT_ONLY_RE.search(feature):
            continue
        if feature not in features:
            features.append(feature)
    for canonical, patterns in _GENERIC_FEATURE_RULES:
        if canonical in features:
            continue
        if any(_has_unnegated(raw, pattern) for pattern in patterns):
            features.append(canonical)
    return features


_WARNING_SENTENCE_RE = re.compile(
    r"就诊|就医|急诊|须|需|建议|不推荐|禁忌|禁用|慎用|立即|尽快|排查|"
    r"自行|抗菌药|用药|服药|治疗|口服|外用|停用"
)


def _negated_before(text: str, index: int) -> bool:
    prefix = text[:index]
    prefix = re.split(r"[，,；;。！？!?\n]", prefix)[-1]
    return bool(re.search(r"(?:无|没有|未|不伴|不伴有|否认)(?!明显|特殊)", prefix))


def _has_unnegated(text: str, pattern: str) -> bool:
    start = 0
    while True:
        index = text.find(pattern, start)
        if index < 0:
            return False
        if not _negated_before(text, index):
            return True
        start = index + len(pattern)


_NEGATED_FEATURE_RE = re.compile(
    r"(?:无|没有|未|不伴|不伴有|否认|非)(?:明显)?"
    r"(?:发热|发烧|低热|高热|恶心|呕吐|畏光|畏声|头痛|咳嗽|流涕|鼻塞|"
    r"喷嚏|咽痛|腹泻|腹痛|便秘|瘙痒|乏力|气促|呼吸困难)"
)


def is_negative_feature(feature: str) -> bool:
    """判断特征是否为“无/不伴某症状”这类阴性表述。"""
    return bool(_NEGATED_FEATURE_RE.search(normalize_match(feature)))


def condition_name(disease_name_raw: str) -> str:
    text = strip_markdown(disease_name_raw)
    primary = re.split(r"[（(]", text, maxsplit=1)[0].strip()
    return primary or text


_ALIAS_BAD = re.compile(
    r"OTC|Agent|轻症|重症|须|不适用|辅助|对症|同第|可归并|非激素|需辨证|"
    r"非感染性|儿科|成人|急性期|预防|轻中度|小面积|浅表|闭合性|物理降温|"
    r"儿童|短期|一线|治疗|非慢性|非严重|用药|含|自限|^急性$|^慢性$|"
    r"急性，|慢性，|^轻|^重|^中"
)


def extract_aliases(title: str, disease_name_raw: str) -> list[str]:
    aliases: set[str] = set()
    for raw in (title, disease_name_raw):
        text = strip_markdown(raw)
        base = re.sub(r"[（(].*?[）)]", "", text)
        for part in re.split(r"[/、，,——]", base):
            part = part.strip()
            if 2 <= len(part) <= 20:
                aliases.add(part)
        for match in re.finditer(r"[（(]([^）)]+)[）)]", text):
            for part in re.split(r"[/、，,]", match.group(1)):
                part = part.strip()
                if 2 <= len(part) <= 12 and not _ALIAS_BAD.search(part):
                    aliases.add(part)
    aliases.discard(strip_markdown(title))
    aliases.discard(condition_name(disease_name_raw))
    return sorted(aliases, key=len, reverse=True)


_SUPPORT_TITLE_RE = re.compile(
    r"^(雾化吸入|戒烟|维生素|复合维生素|膳食纤维|益生菌|口服补液盐|碘伏|"
    r"创可贴|酒精棉片|生理性海水|医用退热贴|锌补充)"
)
_CHILD_RE = re.compile(r"儿童|小儿|婴幼儿|婴儿|宝宝|少儿")
_OTC_BLOCK_RE = re.compile(
    r"OTC\s*不适用|OTC\s*绝对不适用|Agent拦截|Agent红线|Agent不得|"
    r"不推荐OTC|无OTC自我药疗|OTC不对症|须医生确诊|非OTC自行诊断"
)
_URGENT_RE = re.compile(r"Agent红线|OTC绝对不适用|立即急诊")


def is_support_title(title: str) -> bool:
    return bool(_SUPPORT_TITLE_RE.search(title))


def is_child_title(title: str, condition: str) -> bool:
    return bool(_CHILD_RE.search(title) or _CHILD_RE.search(condition))


def is_otc_blocked(title: str, disease_name_raw: str) -> bool:
    return bool(_OTC_BLOCK_RE.search(f"{title} {strip_markdown(disease_name_raw)}"))


def is_urgent_entry(title: str, disease_name_raw: str, usage_text: str) -> bool:
    combined = f"{title} {strip_markdown(disease_name_raw)}"
    return bool(
        _URGENT_RE.search(combined)
        or ("立即急诊" in usage_text and ("立即急诊" in combined or "OTC" in combined))
    )


def extract_red_flag_phrases(lines: Iterable[str]) -> list[str]:
    text = "\n".join(strip_markdown(line) for line in lines if line)
    match = re.search(r"RedFlag[^\n]*?[（(]([^）)]+)[）)]", text)
    if not match:
        return []
    phrases: list[str] = []
    for part in re.split(r"[、,，;；]", match.group(1)):
        part = re.sub(r"等$", "", part.strip())
        for alternative in re.split(r"[/／]", part):
            alternative = alternative.strip()
            if alternative and alternative not in phrases:
                phrases.append(alternative)
    return phrases


_FEMALE_SCOPE_RE = re.compile(
    r"月经|痛经|阴道|白带|妊娠|产后|哺乳|乳腺炎|绝经|避孕|外阴|孕"
)
_MALE_SCOPE_RE = re.compile(r"前列腺|男性|阴茎|睾丸|勃起")


def sex_scope_for(title: str, condition: str, section: str) -> str:
    if section and "妇科" in section:
        return "female"
    text = f"{title} {condition}"
    if _MALE_SCOPE_RE.search(text):
        return "male"
    if _FEMALE_SCOPE_RE.search(text):
        return "female"
    return "any"


def lcs_length(a: str, b: str) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    best = 0
    for char_a in a:
        current = [0] * (len(b) + 1)
        for j, char_b in enumerate(b, 1):
            if char_a == char_b:
                current[j] = previous[j - 1] + 1
                if current[j] > best:
                    best = current[j]
        previous = current
    return best


def features_match(a: str, b: str) -> bool:
    left, right = normalize_match(a), normalize_match(b)
    if not left or not right:
        return False
    if left == right:
        return True
    return min(len(left), len(right)) >= 2 and (left in right or right in left)


def features_overlap(a: str, b: str) -> bool:
    """判断两个特征是否是同一症状的近义重复表述（子串或高度重合）。

    用于避免反复追问同一症状（例如“活动后加重”与“活动加重”）。
    """
    left, right = normalize_match(a), normalize_match(b)
    if not left or not right:
        return False
    if left == right or left in right or right in left:
        return True
    return SequenceMatcher(None, left, right).ratio() >= 0.8
