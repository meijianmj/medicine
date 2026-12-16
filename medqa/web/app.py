"""Web 后端：多轮问诊、知识库原文、图谱 API，以及知识库热更新。"""

from __future__ import annotations

import threading
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import KB_SUFFIXES, Settings, is_kb_filename
from ..factory import create_pipeline
from ..medical_kb import LLMTriagePipeline, UnknownSessionError
from ..medical_kb.loader import load_knowledge_base
from ..medical_kb.models import AGE_GROUPS, SEX_OPTIONS

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    state_token: str | None = None
    sex: str | None = None
    age_group: str | None = None


class KBFileManager:
    """发现知识库文件改动时自动重建 Pipeline 和图谱。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._pipeline = create_pipeline(settings)
        self._stamp = self._file_stamp()

    def _file_stamp(self):
        path = self.settings.kb_file
        if path is None:
            return None
        files = self.settings.kb_files()
        if not files and not path.is_dir():
            return None
        parts: list[tuple[str, int, int]] = []
        for item in files:
            try:
                stat = item.stat()
            except OSError:
                continue
            parts.append((str(item), stat.st_mtime_ns, stat.st_size))
        try:
            stat = path.stat()
            parts.append((f"<path:{path}>", stat.st_mtime_ns, 0))
        except OSError:
            pass
        return tuple(parts)

    def get(self, *, refresh: bool = True) -> LLMTriagePipeline:
        with self._lock:
            if refresh:
                stamp = self._file_stamp()
                if stamp is not None and stamp != self._stamp:
                    try:
                        pipeline = create_pipeline(self.settings)
                    except Exception:
                        # 文件可能正在保存或格式暂时不完整，继续使用上一版
                        return self._pipeline
                    self._pipeline = pipeline
                    self._stamp = stamp
            return self._pipeline

    def reload(self) -> LLMTriagePipeline:
        """立即重建（上传知识库后调用），失败时抛出异常。"""
        with self._lock:
            pipeline = create_pipeline(self.settings)
            self._pipeline = pipeline
            self._stamp = self._file_stamp()
            return pipeline

    def version(self) -> str:
        with self._lock:
            if self._stamp is None:
                return ""
            return f"{self._stamp[0]}-{self._stamp[1]}"


class _StaticManager:
    def __init__(self, pipeline: LLMTriagePipeline) -> None:
        self._pipeline = pipeline

    def get(self, *, refresh: bool = True) -> LLMTriagePipeline:
        return self._pipeline

    def version(self) -> str:
        return ""


def create_app(
    settings: Settings | None = None,
    *,
    pipeline: LLMTriagePipeline | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    manager = _StaticManager(pipeline) if pipeline is not None else KBFileManager(settings)

    app = FastAPI(
        title="症状问答助手",
        description="基于用户医学文档的多轮问诊与知识图谱",
        docs_url="/api/docs",
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.manager = manager

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/api/meta")
    def meta() -> dict:
        current = manager.get(refresh=True)
        kb = current.kb
        stats = kb.stats()
        return {
            "kb_file": str(kb.source_file),
            "kb_files": list(kb.source_files),
            "kb_upload_dir": str(settings.kb_upload_dir()),
            "kb_title": kb.title,
            "entry_count": len(kb.entries),
            "condition_count": len(kb.condition_entries),
            "care_count": sum(1 for entry in kb.entries if entry.support),
            "graph": stats,
            "max_rounds": settings.max_triage_rounds,
            "min_rounds": settings.min_triage_rounds,
            "llm_model": settings.llm_model,
            "audit_log": str(settings.audit_log_path),
            "kb_version": manager.version(),
            "profile_options": {
                "sex": list(SEX_OPTIONS),
                "age_groups": list(AGE_GROUPS),
            },
        }

    @app.get("/api/graph")
    def graph() -> dict:
        return manager.get(refresh=True).kb.graph()

    @app.get("/api/entry/{number}")
    def entry(number: int) -> dict:
        kb = manager.get(refresh=True).kb
        item = kb.by_number.get(number)
        if item is None:
            raise HTTPException(status_code=404, detail="未找到该知识库条目。")
        return {
            "number": item.number,
            "title": item.title,
            "condition": item.display_name,
            "raw_text": item.raw_text,
            "fields": {
                "疾病名称": item.disease_name_raw,
                "常见症状": item.symptoms_text,
                "建议用药": item.medication_text,
                "药物注意事项": item.precautions_text,
                "使用说明": item.usage_text,
            },
        }

    @app.post("/api/chat")
    def chat(request: ChatRequest) -> dict:
        message = request.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="请输入症状描述。")
        if not request.state_token:
            if request.sex not in SEX_OPTIONS or request.age_group not in AGE_GROUPS:
                raise HTTPException(status_code=400, detail="请先选择性别和年龄。")
        try:
            if request.state_token:
                current = manager.get(refresh=False)
                result = current.resume(request.state_token, message)
            else:
                current = manager.get(refresh=True)
                result = current.start(
                    message,
                    sex=request.sex or "",
                    age_group=request.age_group or "",
                )
        except UnknownSessionError:
            raise HTTPException(
                status_code=410,
                detail="会话已失效，请重新开始问诊。",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"服务处理失败：{exc}")
        return result.to_dict()

    @app.post("/api/kb/upload")
    async def upload_kb(files: list[UploadFile] = File(...)) -> dict:
        upload_dir = settings.kb_upload_dir()
        try:
            upload_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=f"无法创建知识库目录：{exc}")

        staged: list[tuple[Path, Path, str]] = []
        uploaded: list[str] = []
        try:
            for upload in files:
                name = Path(upload.filename or "").name.strip()
                if not name or not is_kb_filename(name):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"不支持的文件：{name or '未命名文件'}"
                            f"（仅支持 {' / '.join(KB_SUFFIXES)}）"
                        ),
                    )
                data = await upload.read()
                if not data:
                    raise HTTPException(status_code=400, detail=f"文件内容为空：{name}")
                if len(data) > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"文件过大：{name}（上限 30MB）",
                    )
                suffix = Path(name).suffix.lower()
                temp = upload_dir / f".uploading-{uuid4().hex}{suffix}"
                temp.write_bytes(data)
                try:
                    load_knowledge_base(temp)
                except Exception as exc:
                    temp.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=400,
                        detail=f"文件解析失败：{name}（{exc}）",
                    )
                staged.append((temp, upload_dir / name, name))
            for temp, target, name in staged:
                temp.replace(target)
                uploaded.append(name)
        finally:
            for temp, _target, _name in staged:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass

        if isinstance(manager, KBFileManager):
            try:
                current = manager.reload()
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"知识库文件已保存，但重新加载失败：{exc}",
                )
        else:
            current = manager.get(refresh=True)
        return {
            "ok": True,
            "uploaded": uploaded,
            "kb_files": [str(item) for item in settings.kb_files()],
            "entry_count": len(current.kb.entries),
            "condition_count": len(current.kb.condition_entries),
        }

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
