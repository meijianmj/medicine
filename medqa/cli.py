"""命令行入口：python -m medqa "头疼"（支持多轮是/否确认）。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .factory import create_pipeline
from .medical_kb.models import AGE_GROUPS, SEX_OPTIONS
from .medical_kb.triage import UnknownSessionError
from .models import PipelineResult


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medqa",
        description="基于医学文档的多轮问诊：缩小病症范围并给出知识库用药参考",
    )
    parser.add_argument("query", nargs="?", help="用户症状描述；省略时进入交互式输入")
    parser.add_argument("--json", action="store_true", help="以 JSON 行输出每次响应")
    parser.add_argument("--sex", choices=list(SEX_OPTIONS), help="就诊人性别：男/女")
    parser.add_argument(
        "--age-group", choices=list(AGE_GROUPS), help="就诊人年龄分组"
    )
    parser.add_argument(
        "--kb-file",
        type=Path,
        help="医学知识库文件或目录（.docx / .md / .txt）",
    )
    parser.add_argument("--audit-log", type=Path, help="审计日志路径")
    parser.add_argument("--max-triage-rounds", type=int, help="最多追问轮数")
    return parser


def _print_result(result: PipelineResult) -> None:
    if result.status == "need_user_input":
        print(f"请确认：{result.question}")
        options = " / ".join(
            f"{index}. {option}"
            for index, option in enumerate(result.options, start=1)
        )
        print(f"选项：{options}")
        print(f"会话令牌：{result.state_token}")
    elif result.status == "answered":
        print("\n" + (result.answer or ""))
        if result.citations:
            print("\n【引用】")
            for citation in result.citations:
                print(
                    f"[{citation.id}] {citation.title}"
                    f"（{citation.source}/{citation.kind}）：{citation.snippet}"
                )
        if result.disclaimer:
            print("\n【免责声明】" + result.disclaimer)
    elif result.status == "refused":
        print(
            f"\n【拒答】{result.refusal_message}"
            f"（原因：{result.refusal_reason}）"
        )
    print(f"\n[trace_id={result.trace_id}]")


def _read_reply(json_mode: bool) -> str:
    if json_mode:
        line = sys.stdin.readline()
        if line == "":
            raise EOFError
        return line.strip()
    return input("请回复编号或补充描述：").strip()


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        if args.kb_file:
            settings.kb_file = args.kb_file.expanduser().resolve()
        if args.audit_log:
            settings.audit_log_path = args.audit_log.expanduser().resolve()
        if args.max_triage_rounds is not None:
            settings.max_triage_rounds = args.max_triage_rounds
        pipeline = create_pipeline(settings)
    except Exception as exc:  # 初始化/配置错误
        print(f"初始化失败：{exc}", file=sys.stderr)
        return 1

    sex = args.sex
    if not sex:
        while sex not in SEX_OPTIONS:
            try:
                sex = input("请选择性别（男/女）：").strip()
            except EOFError:
                print("未提供性别。", file=sys.stderr)
                return 1
    age_group = args.age_group
    if not age_group:
        print("年龄选项：")
        for index, item in enumerate(AGE_GROUPS, start=1):
            print(f"  {index}. {item}")
        while age_group not in AGE_GROUPS:
            try:
                raw = input("请输入年龄编号或年龄段：").strip()
            except EOFError:
                print("未提供年龄。", file=sys.stderr)
                return 1
            if raw.isdigit() and 1 <= int(raw) <= len(AGE_GROUPS):
                age_group = AGE_GROUPS[int(raw) - 1]
            else:
                age_group = raw

    query = args.query
    if not query:
        try:
            query = input("请描述您的症状：").strip()
        except EOFError:
            print("未提供输入。", file=sys.stderr)
            return 1
        if not query:
            print("未提供输入。", file=sys.stderr)
            return 1

    try:
        result = pipeline.start(query, sex=sex, age_group=age_group)
        while True:
            if args.json:
                print(json.dumps(result.to_dict(), ensure_ascii=False))
            else:
                _print_result(result)
            if result.status != "need_user_input":
                break
            try:
                reply = _read_reply(args.json)
            except EOFError:
                if not args.json:
                    print("未收到回复，可使用 state_token 稍后继续。")
                break
            if not reply:
                continue
            result = pipeline.resume(result.state_token or "", reply)
    except UnknownSessionError as exc:
        print(f"会话已失效：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"运行失败：{exc}", file=sys.stderr)
        return 1

    if result.status == "answered" or result.status == "refused":
        return 0
    return 2  # 尚在等待用户输入（例如 stdin 已结束）


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
