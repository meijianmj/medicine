from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from medqa.web.app import create_app  # noqa: E402
from medqa.config import Settings  # noqa: E402
from medqa.medical_kb import LLMTriagePipeline  # noqa: E402


class FakeClient:
    model = "fake-llm"

    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def chat(self, messages, **_kwargs):
        if not self.responses:
            raise AssertionError("fake client 没有更多预设响应")
        return self.responses.pop(0)


def _llm_settings(settings):
    settings.llm_api_key = "test-key"
    settings.llm_base_url = "https://example.invalid/v1"
    settings.llm_model = "fake-llm"
    return settings


@pytest.fixture
def client(settings, kb):
    _llm_settings(settings)
    pipeline = LLMTriagePipeline(kb, settings, client=FakeClient())
    app = create_app(settings, pipeline=pipeline)
    with TestClient(app) as test_client:
        yield test_client


def test_index_and_static_assets(client):
    index = client.get("/")
    assert index.status_code == 200
    assert "症状问答助手" in index.text
    assert "知识图谱" in index.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_meta_and_graph(client):
    meta = client.get("/api/meta").json()
    assert meta["entry_count"] == 10
    assert meta["condition_count"] == 9
    assert meta["graph"]["diseases"] == 9
    assert meta["graph"]["care"] == 1
    assert meta["max_rounds"] >= 2

    graph = client.get("/api/graph").json()
    assert graph["meta"]["entry_count"] == 10
    node_types = {node["type"] for node in graph["nodes"]}
    assert {"section", "disease", "care", "symptom", "drug"} <= node_types
    edge_types = {edge["type"] for edge in graph["edges"]}
    assert {"CONTAINS", "HAS_SYMPTOM", "TREATED_BY"} <= edge_types


def test_chat_flow_and_expired_token(settings, kb):
    _llm_settings(settings)
    client_fake = FakeClient(
        [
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
    )
    pipeline = LLMTriagePipeline(kb, settings, client=client_fake)
    app = create_app(settings, pipeline=pipeline)
    with TestClient(app) as client:
        first = client.post(
            "/api/chat",
            json={"message": "失眠", "sex": "男", "age_group": "30-44岁"},
        )
        assert first.status_code == 200
        first_data = first.json()
        assert first_data["status"] == "need_user_input"
        assert first_data["options"] == ["是", "否", "不确定"]
        token = first_data["state_token"]

        second = client.post(
            "/api/chat", json={"message": "1", "state_token": token}
        )
        assert second.status_code == 200
        final = second.json()
        assert final["status"] == "answered"
        assert final["trace_id"] == first_data["trace_id"]
        assert final["extra"]["entry_number"] == 7
        assert final["answer"]
        assert final["citations"]

        expired = client.post(
            "/api/chat", json={"message": "1", "state_token": token}
        )
        assert expired.status_code == 410


def test_red_flag_via_api(client):
    response = client.post(
        "/api/chat",
        json={"message": "肚子疼得厉害", "sex": "男", "age_group": "30-44岁"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "answered"
    assert data["extra"]["urgent"] is True
    assert data["answer"].startswith("【立即就医提示】")


def test_chat_rejects_empty_message(client):
    response = client.post("/api/chat", json={"message": "   "})
    assert response.status_code == 400


def test_chat_requires_profile(client):
    response = client.post("/api/chat", json={"message": "头疼"})
    assert response.status_code == 400
    assert "性别" in response.json()["detail"]


def test_entry_original_text_endpoint(client):
    entry = client.get("/api/entry/4").json()
    assert entry["number"] == 4
    assert entry["title"] == "偏头痛急性期"
    assert "疾病名称" in entry["raw_text"]
    assert "常见症状" in entry["raw_text"]
    assert client.get("/api/entry/99999").status_code == 404


def test_kb_upload_rebuilds_knowledge_base(tmp_path):
    pytest.importorskip("multipart")
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "基础库.md").write_text(
        """# 基础库
## 一、分类
**1. 普通感冒**
**疾病名称**：普通感冒
**常见症状**：流涕、鼻塞。
""",
        encoding="utf-8",
    )
    upload_settings = Settings()
    upload_settings.kb_file = kb_dir
    upload_settings.audit_log_path = tmp_path / "audit.jsonl"
    _llm_settings(upload_settings)
    app = create_app(upload_settings)
    with TestClient(app) as test_client:
        meta = test_client.get("/api/meta").json()
        assert meta["entry_count"] == 1
        upload_content = """# 上传库
## 一、分类
**1. 偏头痛**
**疾病名称**：偏头痛
**常见症状**：单侧搏动性头痛。
"""
        response = test_client.post(
            "/api/kb/upload",
            files=[
                (
                    "files",
                    ("新增库.md", upload_content.encode("utf-8"), "text/markdown"),
                )
            ],
        )
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["uploaded"] == ["新增库.md"]
        assert data["entry_count"] == 2
        assert (kb_dir / "新增库.md").is_file()
        meta_after = test_client.get("/api/meta").json()
        assert meta_after["entry_count"] == 2
        assert any(path.endswith("新增库.md") for path in meta_after["kb_files"])

        bad = test_client.post(
            "/api/kb/upload",
            files=[("files", ("病毒.exe", b"MZ", "application/octet-stream"))],
        )
        assert bad.status_code == 400
