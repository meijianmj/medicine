from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from conftest import ROOT


class FakeLLMServer:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.server = None
        self.thread = None

    def __enter__(self):
        responses = self.responses

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                self.rfile.read(length)
                content = responses.pop(0) if responses else "{}"
                body = json.dumps(
                    {"choices": [{"message": {"content": content}}]},
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self.thread.start()
        return self

    @property
    def base_url(self) -> str:
        port = self.server.server_address[1]
        return f"http://127.0.0.1:{port}/v1"

    def __exit__(self, *args):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


def _run(args, *, stdin: str | None = None, llm_url: str | None = None):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if llm_url:
        env["MEDQA_LLM_BASE_URL"] = llm_url
        env["MEDQA_LLM_API_KEY"] = "test-key"
        env["MEDQA_LLM_MODEL"] = "fake-llm"
    return subprocess.run(
        [sys.executable, "-m", "medqa", *args],
        cwd=ROOT,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=60,
    )


def test_cli_json_follow_up(tmp_path, settings):
    audit = tmp_path / "cli_audit.jsonl"
    responses = [
        json.dumps(
            {
                "symptoms": ["失眠"],
                "search_queries": ["失眠"],
                "red_flags": [],
                "summary": "患者失眠。",
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "action": "ask",
                "question": "是否有入睡困难？",
                "options": ["是", "否", "不确定"],
            },
            ensure_ascii=False,
        ),
        json.dumps(
            {
                "action": "conclude",
                "entry_number": 7,
                "confidence": "high",
                "entry_numbers": [7],
                "summary": "患者有入睡困难，符合失眠。",
            },
            ensure_ascii=False,
        ),
    ]
    with FakeLLMServer(responses) as server:
        proc = _run(
            [
                "失眠",
                "--json",
                "--sex",
                "男",
                "--age-group",
                "30-44岁",
                "--kb-file",
                str(settings.kb_file),
                "--audit-log",
                str(audit),
            ],
            stdin="1\n",
            llm_url=server.base_url,
        )
    assert proc.returncode == 0, proc.stderr
    lines = [
        json.loads(line)
        for line in proc.stdout.splitlines()
        if line.strip()
    ]
    assert [line["status"] for line in lines] == [
        "need_user_input",
        "answered",
    ]
    assert lines[0]["options"] == ["是", "否", "不确定"]
    assert lines[0]["trace_id"] == lines[1]["trace_id"]
    assert lines[1]["extra"]["entry_number"] == 7
    assert audit.exists()


def test_cli_refusal_json(tmp_path, settings):
    audit = tmp_path / "cli_audit.jsonl"
    responses = [
        json.dumps(
            {
                "symptoms": [],
                "search_queries": [],
                "red_flags": [],
                "summary": "无法识别症状。",
            },
            ensure_ascii=False,
        )
    ]
    with FakeLLMServer(responses) as server:
        proc = _run(
            [
                "今天天气不错",
                "--json",
                "--sex",
                "男",
                "--age-group",
                "30-44岁",
                "--kb-file",
                str(settings.kb_file),
                "--audit-log",
                str(audit),
            ],
            llm_url=server.base_url,
        )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[0])
    assert data["status"] == "refused"
    assert data["refusal_reason"] == "no_symptom_match"
