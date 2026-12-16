"""读取 .docx / .md / .txt 医学知识库，解析条目和附录鉴别表。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .models import DifferentialPoint, KBEntry
from .text import (
    clean_section,
    clean_feature,
    condition_name,
    extract_aliases,
    extract_features,
    extract_red_flag_phrases,
    is_child_title,
    is_otc_blocked,
    is_support_title,
    is_urgent_entry,
    normalize_match,
    sex_scope_for,
    strip_markdown,
)

# 条目标题后可能带 OTC 分级符号（★/▲/✕），例如 "**1. 口腔扁平苔藓** ▲"
_ENTRY_RE = re.compile(r"^\*\*(\d+)[.、]\s*(.+?)\*\*\s*(.*)$")
_FIELD_RE = re.compile(
    r"^\*\*(疾病名称|常见症状|建议用药|药物注意事项|使用说明)\*\*[：:]\s*(.*)$"
)
_REQUIRED_FIELDS = ("疾病名称", "常见症状")


@dataclass
class ParsedKnowledgeBase:
    source_file: str
    title: str
    entries: list[KBEntry] = field(default_factory=list)
    global_notes: list[str] = field(default_factory=list)
    red_flag_phrases: list[str] = field(default_factory=list)
    differential_points: list[DifferentialPoint] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)


def read_paragraphs(path: str | Path) -> list[str]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError(
                "读取 .docx 知识库需要 python-docx：pip install python-docx"
            ) from exc
        document = Document(str(path))
        lines: list[str] = []
        for paragraph in document.paragraphs:
            for line in (paragraph.text or "").splitlines():
                line = line.strip()
                if line:
                    lines.append(line)
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        for line in (paragraph.text or "").splitlines():
                            line = line.strip()
                            if line:
                                lines.append(line)
        return lines
    if suffix in (".md", ".markdown", ".txt"):
        text = path.read_text(encoding="utf-8-sig")
        return [line.strip() for line in text.splitlines() if line.strip()]
    raise ValueError(
        f"不支持的知识库格式：{path.suffix}（支持 .docx / .md / .txt）"
    )


_DIFF_SKIP_CUES = ("需", "须", "排查", "就诊", "就医", "治疗", "用药", "复方")


def parse_differential_points(lines: list[str]) -> list[DifferentialPoint]:
    """解析附录中的 Markdown 表格：| A vs B | A：...；B：... |"""
    points: list[DifferentialPoint] = []
    for raw in lines:
        line = strip_markdown((raw or "").strip())
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 2:
            continue
        scene, detail = cells[0], cells[1]
        if not scene or scene == "场景":
            continue
        sides = re.split(r"\s+(?:vs|VS)\s+", scene)
        if len(sides) != 2:
            continue
        left_name, right_name = sides[0].strip(), sides[1].strip()
        left_features: list[str] = []
        right_features: list[str] = []
        for segment in re.split(r"[；;]", detail):
            parts = re.split(r"[：:]", segment, maxsplit=1)
            if len(parts) != 2:
                continue
            name, feature_text = parts[0].strip(), parts[1].strip()
            if not name:
                continue
            side = None
            if name in left_name or left_name in name:
                side = "left"
            if name in right_name or right_name in name:
                side = "right" if side is None else side
            if side is None:
                continue
            tokens = left_features if side == "left" else right_features
            for token in re.split(r"[、，,+/\s]+|或", feature_text):
                token = strip_markdown(token).strip("。；;：: ")
                if not token:
                    continue
                token = clean_feature(token)
                if len(token) < 2:
                    continue
                if any(cue in token for cue in _DIFF_SKIP_CUES):
                    continue
                if token not in tokens:
                    tokens.append(token)
        if left_features or right_features:
            points.append(
                DifferentialPoint(
                    scene=scene,
                    left_name=left_name,
                    right_name=right_name,
                    left_features=left_features,
                    right_features=right_features,
                )
            )
    return points


def parse_paragraphs(lines: list[str], source_file: str = "") -> ParsedKnowledgeBase:
    title = ""
    current: dict | None = None
    raw_entries: list[dict] = []
    section = ""
    global_notes: list[str] = []

    for raw_line in lines:
        line = (raw_line or "").strip()
        if not line:
            continue
        if line.startswith("# ") and not title:
            title = strip_markdown(line[2:].strip())
            continue
        if line.startswith("## "):
            section = clean_section(line[3:].strip())
            # 章节标题之后若是附录/表格，之前的条目结束，后续行进入全局备注
            current = None
            continue
        match = _ENTRY_RE.match(line)
        if match:
            current = {
                "number": int(match.group(1)),
                "title": strip_markdown(match.group(2)),
                "mark": match.group(3).strip(),
                "section": section,
                "fields": {},
                "raw_fields": {},
                "notes": [],
                "raw_lines": [line],
            }
            raw_entries.append(current)
            continue
        match = _FIELD_RE.match(line)
        if match and current is not None:
            key = match.group(1)
            value = match.group(2).strip()
            current["fields"][key] = strip_markdown(value)
            current["raw_fields"][key] = value
            current["raw_lines"].append(line)
            continue
        cleaned = strip_markdown(line)
        if current is None:
            if cleaned:
                global_notes.append(cleaned)
        else:
            current["notes"].append(cleaned)
            current["raw_lines"].append(line)

    entries: list[KBEntry] = []
    for item in raw_entries:
        fields = item["fields"]
        if not all(key in fields for key in _REQUIRED_FIELDS):
            # 只有标题、没有疾病名称/常见症状的合并条目，不作为候选
            global_notes.extend(
                note for note in item["notes"] if note and note not in global_notes
            )
            continue
        title_clean = item["title"]
        symptoms_text = fields["常见症状"]
        disease_name_raw = fields["疾病名称"]
        entry = KBEntry(
            number=item["number"],
            title=title_clean,
            section=item["section"],
            disease_name_raw=disease_name_raw,
            symptoms_text=symptoms_text,
            medication_text=fields.get("建议用药", ""),
            precautions_text=fields.get("药物注意事项", ""),
            usage_text=fields.get("使用说明", ""),
            condition=condition_name(disease_name_raw),
            aliases=extract_aliases(title_clean, disease_name_raw),
            features=extract_features(symptoms_text),
            medication_markup=item["raw_fields"].get("建议用药", ""),
            raw_text="\n".join(
                strip_markdown(line)
                for line in item["raw_lines"]
                if line and line.strip()
            ),
            source_file=source_file,
        )
        entry.feature_keys = [normalize_match(feature) for feature in entry.features]
        entry.support = is_support_title(title_clean)
        entry.is_child = is_child_title(title_clean, entry.condition)
        entry.otc_blocked = is_otc_blocked(title_clean, disease_name_raw)
        if item.get("mark") in ("▲", "✕"):
            # 续编文档用 ▲（仅辅助/需医生确诊）和 ✕（OTC 不适用）标注
            entry.otc_blocked = True
        entry.urgent = is_urgent_entry(
            title_clean, disease_name_raw, entry.usage_text
        )
        entry.sex_scope = sex_scope_for(title_clean, entry.condition, entry.section)
        entries.append(entry)

    # “同晕动症”之类跨条目引用：尝试继承被引用条目的症状特征
    for entry in entries:
        reference = entry.symptoms_text.strip()
        if not reference.startswith("同"):
            continue
        target = reference[1:].strip()
        for other in entries:
            if other is entry or other.support:
                continue
            if target and (target in other.title or other.title in target):
                entry.features = list(other.features)
                entry.feature_keys = [normalize_match(f) for f in entry.features]
                break

    red_flags = extract_red_flag_phrases(lines)
    differential_points = parse_differential_points(lines)
    return ParsedKnowledgeBase(
        source_file=source_file,
        title=title or Path(source_file).stem,
        entries=entries,
        global_notes=global_notes,
        red_flag_phrases=red_flags,
        differential_points=differential_points,
        source_files=[source_file] if source_file else [],
    )


def load_knowledge_base(path: str | Path) -> ParsedKnowledgeBase:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"知识库文件不存在：{source}。请检查 MEDQA_KB_FILE 或 --kb-file。"
        )
    lines = read_paragraphs(source)
    return parse_paragraphs(lines, str(source))


def _base_title(entry: KBEntry) -> str:
    """去掉括号说明后的标题，用于跨文件识别同一病症。"""
    title = re.sub(r"[（(].*?[）)]", "", entry.title or "").strip()
    return normalize_match(title)


def _condition_matches(left: KBEntry, right: KBEntry) -> bool:
    left_key = normalize_match(left.condition or left.title)
    right_key = normalize_match(right.condition or right.title)
    if not left_key or not right_key:
        return False
    if left_key == right_key:
        return True
    return min(len(left_key), len(right_key)) >= 2 and (
        left_key in right_key or right_key in left_key
    )


def _is_same_entry(
    left: KBEntry, right: KBEntry, base_counts: dict[str, dict[str, int]]
) -> bool:
    left_base, right_base = _base_title(left), _base_title(right)
    if left_base and left_base == right_base:
        # 同名的条目（如“晕动症（口服）/（贴剂）”）在文件内存在多条时，
        # 只能按编号配对，避免把不同剂型合并成一条。
        left_count = base_counts.get(left.source_file, {}).get(left_base, 1)
        right_count = base_counts.get(right.source_file, {}).get(right_base, 1)
        if left_count == 1 and right_count == 1:
            return True
        return left.number == right.number
    if left.number == right.number:
        if (
            left_base
            and right_base
            and min(len(left_base), len(right_base)) >= 2
            and (left_base in right_base or right_base in left_base)
        ):
            return True
        if _condition_matches(left, right):
            return True
    return False


def _set_entry_number(entry: KBEntry, number: int) -> None:
    entry.number = number
    entry.raw_text = re.sub(
        r"^\s*\d+([.、])", f"{number}\\1", entry.raw_text, count=1
    )


def merge_parsed_knowledge_bases(
    parsed_list: list[ParsedKnowledgeBase],
) -> ParsedKnowledgeBase:
    """合并多个知识库文件：同一病症保留更详细的一条，保留各文件独有条目。"""
    if not parsed_list:
        raise ValueError("至少需要一个知识库文件。")
    if len(parsed_list) == 1:
        return parsed_list[0]

    base_counts: dict[str, dict[str, int]] = {}
    for parsed in parsed_list:
        counts: dict[str, int] = {}
        for entry in parsed.entries:
            base = _base_title(entry)
            counts[base] = counts.get(base, 0) + 1
        base_counts[parsed.source_file] = counts

    source_order = {
        parsed.source_file: index for index, parsed in enumerate(parsed_list)
    }
    merged_entries: list[KBEntry] = []
    for parsed in parsed_list:
        for entry in parsed.entries:
            duplicate_index = next(
                (
                    index
                    for index, existing in enumerate(merged_entries)
                    if _is_same_entry(existing, entry, base_counts)
                ),
                None,
            )
            if duplicate_index is None:
                merged_entries.append(entry)
            elif source_order.get(entry.source_file, -1) >= source_order.get(
                merged_entries[duplicate_index].source_file, -1
            ):
                # 保留后加载文件的内容（通常为更新/更详细的版本）
                merged_entries[duplicate_index] = entry

    # 合并后可能有两个条目使用同一个编号：优先保留后加载文件（较新版本）
    # 的编号，把冲突的另一条顺延到新的编号。
    next_number = max(entry.number for entry in merged_entries) + 1
    taken: dict[int, KBEntry] = {}
    for entry in merged_entries:
        existing = taken.get(entry.number)
        if existing is None:
            taken[entry.number] = entry
            continue
        # 保留先出现条目的编号；后出现的冲突条目顺延到新编号。
        # 这样新增一份编号从 1 开始的续编文档时，不会改写已有条目的编号。
        _set_entry_number(entry, next_number)
        next_number += 1

    source_files: list[str] = []
    for parsed in parsed_list:
        for source in parsed.source_files or (
            [parsed.source_file] if parsed.source_file else []
        ):
            if source and source not in source_files:
                source_files.append(source)
    global_notes: list[str] = []
    red_flags: list[str] = []
    differential_points: list[DifferentialPoint] = []
    seen_scenes: set[tuple[str, str, str]] = set()
    for parsed in parsed_list:
        for note in parsed.global_notes:
            if note not in global_notes:
                global_notes.append(note)
        for flag in parsed.red_flag_phrases:
            if flag not in red_flags:
                red_flags.append(flag)
        for point in parsed.differential_points:
            key = (point.scene, point.left_name, point.right_name)
            if key not in seen_scenes:
                seen_scenes.add(key)
                differential_points.append(point)
    return ParsedKnowledgeBase(
        source_file="; ".join(source_files),
        title=parsed_list[-1].title or parsed_list[0].title,
        entries=merged_entries,
        global_notes=global_notes,
        red_flag_phrases=red_flags,
        differential_points=differential_points,
        source_files=source_files,
    )


def load_knowledge_bases(paths: list[str] | list[Path]) -> ParsedKnowledgeBase:
    """读取并合并多个知识库文件。"""
    parsed_list = [load_knowledge_base(path) for path in paths]
    return merge_parsed_knowledge_bases(parsed_list)
