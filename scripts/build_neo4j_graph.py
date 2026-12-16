"""从用户的医学知识库构建图谱，并可选择写入 Neo4j。

示例：
    python scripts/build_neo4j_graph.py
    python scripts/build_neo4j_graph.py --kb-file "C:\\Users\\hasee\\Desktop\\医疗.docx"
    python scripts/build_neo4j_graph.py --write-neo4j --reset
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medqa.config import Settings  # noqa: E402
from medqa.medical_kb import MedicalKnowledgeBase  # noqa: E402
from medqa.medical_kb.neo4j_writer import MedicalKBGraphWriter  # noqa: E402


def _resolve(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从医学知识库（.docx / .md / .txt）构建图谱 JSON，并可写入 Neo4j"
    )
    parser.add_argument(
        "--kb-file",
        help="医学知识库文件或目录；不填则读取 MEDQA_KB_FILE / .env",
    )
    parser.add_argument(
        "--out",
        default="data/graph_built.json",
        help="图谱 JSON 输出路径，默认 data/graph_built.json",
    )
    parser.add_argument(
        "--write-neo4j",
        action="store_true",
        help="构建后写入 Neo4j（需要 NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD）",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="写入前清空本系统在图谱中的节点（Section/Disease/CareItem/Symptom/Drug）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.reset and not args.write_neo4j:
        print("--reset 需要与 --write-neo4j 一起使用", file=sys.stderr)
        return 1

    settings = Settings.from_env()
    if args.kb_file:
        settings.kb_file = _resolve(args.kb_file)
    files = settings.kb_files()
    if not files:
        print("未配置知识库文件：请设置 MEDQA_KB_FILE 或传入 --kb-file", file=sys.stderr)
        return 1

    try:
        kb = MedicalKnowledgeBase.from_files(files)
        graph = kb.graph()
    except Exception as exc:
        print(f"构建图谱失败：{exc}", file=sys.stderr)
        return 1

    out = _resolve(args.out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError as exc:
        print(f"写图谱 JSON 失败（{out}）：{exc}", file=sys.stderr)
        return 1

    counts = graph["meta"]["counts"]
    print(f"知识库：{'; '.join(str(path) for path in files)}")
    print(
        "图谱："
        f"{counts['sections']} 个分类、{counts['diseases']} 个病症、"
        f"{counts['care']} 个护理/支持条目、{counts['symptoms']} 个症状节点、"
        f"{counts['drugs']} 个药物节点、{counts['edges']} 条关系"
    )
    print(f"图谱 JSON 已写入：{out}")

    if args.write_neo4j:
        if not settings.neo4j_uri or settings.neo4j_password is None:
            print(
                "写入 Neo4j 需要配置 NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD",
                file=sys.stderr,
            )
            return 1
        try:
            writer = MedicalKBGraphWriter(
                settings.neo4j_uri,
                settings.neo4j_user,
                settings.neo4j_password,
            )
            try:
                if args.reset:
                    writer.reset()
                    print("已清空本系统的旧图谱节点")
                written = writer.write(graph)
            finally:
                writer.close()
        except Exception as exc:
            print(f"写入 Neo4j 失败：{exc}", file=sys.stderr)
            return 1
        print(f"已写入 Neo4j：{written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
