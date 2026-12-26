"""FastAPI REST & SSE streaming backend for the Personal AI Assistant."""

from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from assistant.engine import AssistantEngine
from assistant.indexer import NotesWatcher
from assistant.voice import VoiceUnavailableError


STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    conversation_id: str | None = None
    allow_web: bool | None = None


class MemoryCreateRequest(BaseModel):
    content: str = Field(min_length=1)
    category: str = "fact"
    pinned: bool = False


class ForgetRequest(BaseModel):
    memory_id: int | None = None
    query: str | None = None
    source_ref: str | None = None


class TaskCreateRequest(BaseModel):
    title: str = Field(min_length=1)
    project: str | None = None
    priority: int = Field(default=2, ge=1, le=3)
    due_date: str | None = None
    recurrence: str | None = None


class TaskStatusRequest(BaseModel):
    status: str


class OfflineSettingRequest(BaseModel):
    offline_mode: bool


class ProfileUpdateRequest(BaseModel):
    content: str


class HabitCreateRequest(BaseModel):
    title: str = Field(min_length=1)
    frequency: str = "daily"
    target_time: str | None = None


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1)


def create_app(config_path: str | Path | None = None) -> FastAPI:
    cfg = Path(config_path or os.environ.get("ASSISTANT_CONFIG", "config.yaml"))
    engine = AssistantEngine(config_path=cfg)
    watcher = (
        NotesWatcher(
            roots=engine.config.resolved_allowed_roots,
            on_change=lambda: engine.index_documents(use_embeddings=True),
        )
        if engine.config.rag.auto_watch
        else None
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if watcher is not None:
            watcher.start()
        threading.Thread(target=engine.llm.warmup, daemon=True).start()
        try:
            yield
        finally:
            if watcher is not None:
                watcher.stop()
            engine.close()

    app = FastAPI(title="Personal AI Assistant API", version="0.1.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:8000",
            "http://localhost",
            "http://localhost:3000",
            "http://localhost:5173",
            "http://localhost:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.engine = engine

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="UI assets not found.")
        return FileResponse(str(index_file))

    @app.get("/api/health")
    def health() -> dict:
        return engine.status()

    @app.get("/api/doctor")
    def doctor() -> dict:
        return engine.doctor()

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict:
        return engine.chat(
            prompt=req.message,
            conversation_id=req.conversation_id,
            allow_web=req.allow_web,
        )

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        def event_stream() -> Iterator[str]:
            for event in engine.chat_stream(
                prompt=req.message,
                conversation_id=req.conversation_id,
                allow_web=req.allow_web,
            ):
                yield f"data: {json.dumps(event)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/api/profile")
    def get_profile() -> dict:
        return {"content": engine.get_profile()}

    @app.put("/api/profile")
    def put_profile(req: ProfileUpdateRequest) -> dict:
        engine.update_profile(req.content)
        return {"status": "updated"}

    @app.get("/api/memories")
    def list_memories(
        category: str | None = None,
        query: str | None = None,
    ) -> dict:
        return {"memories": engine.get_memories(category=category, query=query)}

    @app.post("/api/memories")
    def create_memory(req: MemoryCreateRequest) -> dict:
        mem_id = engine.add_memory(content=req.content, category=req.category, pinned=req.pinned)
        return {"id": mem_id, "status": "saved"}

    @app.post("/api/memories/forget")
    def request_forget_memory(
        req: ForgetRequest,
        confirm: bool = Query(default=False),
    ) -> dict:
        if req.memory_id is None and not req.query and not req.source_ref:
            raise HTTPException(status_code=400, detail="Provide memory_id, query, or source_ref.")
        if not confirm:
            pending = engine.request_forget(
                memory_id=req.memory_id,
                query=req.query,
                source_ref=req.source_ref,
            )
            return {"status": "confirmation_required", "pending_action": pending}
        return {"status": "deleted", **engine.forget_now(memory_id=req.memory_id, query=req.query, source_ref=req.source_ref)}

    @app.get("/api/tasks")
    def get_tasks(status: str | None = None, project: str | None = None) -> dict:
        return {"tasks": engine.get_tasks(status=status, project=project)}

    @app.post("/api/tasks")
    def create_task(req: TaskCreateRequest) -> dict:
        task_id = engine.add_task(
            title=req.title,
            project=req.project,
            priority=req.priority,
            due_date=req.due_date,
            recurrence=req.recurrence,
        )
        return {"id": task_id, "status": "created"}

    @app.patch("/api/tasks/{task_id}")
    def update_task(task_id: int, req: TaskStatusRequest) -> dict:
        try:
            updated = engine.set_task_status(task_id, req.status)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="Task not found.")
        return {"id": task_id, "status": req.status}

    @app.delete("/api/tasks/{task_id}")
    def delete_task(task_id: int) -> dict:
        pending = engine.request_delete_task(task_id)
        return {"status": "confirmation_required", "pending_action": pending}

    @app.get("/api/tasks/export.ics")
    def export_tasks_ics(include_habits: bool = Query(default=True)) -> Response:
        ics = engine.export_ics(include_habits=include_habits)
        return Response(
            content=ics,
            media_type="text/calendar",
            headers={"Content-Disposition": 'attachment; filename="personal_ai_schedule.ics"'},
        )

    @app.get("/api/planner/today")
    def planner_today() -> dict:
        return engine.get_daily_briefing()

    @app.get("/api/habits")
    def get_habits() -> dict:
        return {"habits": engine.get_habits()}

    @app.post("/api/habits")
    def create_habit(req: HabitCreateRequest) -> dict:
        habit_id = engine.add_habit(
            title=req.title,
            frequency=req.frequency,
            target_time=req.target_time,
        )
        return {"id": habit_id, "status": "created"}

    @app.post("/api/habits/{habit_id}/checkin")
    def checkin_habit(habit_id: int) -> dict:
        try:
            return engine.checkin_habit(habit_id=habit_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/habits/{habit_id}")
    def delete_habit(habit_id: int) -> dict:
        pending = engine.request_delete_habit(habit_id)
        return {"status": "confirmation_required", "pending_action": pending}

    @app.get("/api/documents")
    def list_docs() -> dict:
        return {"documents": engine.get_documents()}

    @app.post("/api/documents/index")
    def reindex_docs(use_embeddings: bool = True) -> dict:
        return engine.index_documents(use_embeddings=use_embeddings)

    @app.post("/api/documents/upload")
    async def upload_doc(
        file: UploadFile = File(...),
        use_embeddings: bool = Query(default=True),
    ) -> dict:
        raw = await file.read()
        try:
            return engine.save_uploaded_document(
                filename=file.filename or "",
                raw_bytes=raw,
                use_embeddings=use_embeddings,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/actions/pending")
    def pending_actions() -> dict:
        return {"pending_actions": engine.get_pending_actions()}

    @app.post("/api/actions/{action_id}/confirm")
    def confirm_action(action_id: str) -> dict:
        try:
            return engine.confirm_action(action_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/actions/{action_id}/reject")
    def reject_action(action_id: str) -> dict:
        try:
            return engine.reject_action(action_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/settings/offline")
    def toggle_offline(req: OfflineSettingRequest) -> dict:
        state = engine.set_offline_mode(req.offline_mode)
        return {"offline_mode": state}

    @app.get("/api/audit")
    def audit(limit: int = Query(default=25, ge=1, le=200)) -> dict:
        return {"events": engine.get_audit_logs(limit=limit)}

    @app.post("/api/voice/transcribe")
    async def transcribe_voice(audio: UploadFile = File(...)) -> dict:
        raw = await audio.read()
        suffix = Path(audio.filename or "recording.webm").suffix or ".webm"
        try:
            text = engine.transcribe_audio(raw, suffix=suffix)
            return {"text": text}
        except VoiceUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/voice/speak")
    def speak_voice(req: SpeakRequest) -> Response:
        try:
            wav_bytes = engine.synthesize_speech(req.text)
            return Response(content=wav_bytes, media_type="audio/wav")
        except VoiceUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
