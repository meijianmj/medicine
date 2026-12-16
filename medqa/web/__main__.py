"""启动前端服务：python -m medqa.web"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from ..config import Settings
from .app import create_app


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="启动症状问答助手 Web 前端")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="端口，默认 8000")
    parser.add_argument(
        "--kb-file", type=Path, help="医学知识库文件或目录（.docx / .md / .txt）"
    )
    parser.add_argument("--audit-log", type=Path, help="审计日志路径")
    parser.add_argument("--max-triage-rounds", type=int, help="最多追问轮数")
    return parser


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
        app = create_app(settings)
    except Exception as exc:
        print(f"初始化失败：{exc}", file=sys.stderr)
        return 1

    print(f"症状问答助手已启动：http://{args.host}:{args.port}")
    print(f"知识库：{settings.kb_file}")
    print("按 Ctrl+C 停止。")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
