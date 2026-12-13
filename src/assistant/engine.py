"""Core orchestration engine connecting storage, RAG, web search, tools, and Ollama."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Iterator

from assistant.config import AssistantConfig, PathSandbox, load_config, save_config
from assistant.db import init_db, list_audit_logs, log_audit
from assistant.indexer import hybrid_search, index_roots, list_documents
from assistant.llm import OllamaClient, OllamaUnavailableError
from assistant.memory import forget, list_memories, load_profile, remember, save_profile
from assistant.prompts import build_chat_messages
from assistant.router import RouteDecision, RouteMode, classify_intent
from assistant.tools import (
    add_task,
    execute_tier3_action,
    list_pending_actions,
    list_tasks,
    reject_action,
    request_confirmation,
    update_task_status,
)
from assistant.voice import LocalVoiceTranscriber
from assistant.web import OfflineModeError, QueryPrivacyError, sanitize_query, search_web


class AssistantEngine:
    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.config_path = Path(config_path).resolve()
        self.config: AssistantConfig = load_config(self.config_path)
        self.conn: sqlite3.Connection = init_db(self.config.resolved_db_path)
        self.sandbox = PathSandbox(self.config.resolved_allowed_roots)
        self.llm = OllamaClient(self.config.ollama)
        self.voice = LocalVoiceTranscriber(self.config.voice)

    def close(self) -> None:
        self.conn.close()

    def status(self) -> dict:
        ollama_info = self.llm.health()
        doc_count = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        mem_count = self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        task_count = self.conn.execute("SELECT COUNT(*) FROM tasks WHERE status != 'done'").fetchone()[0]
        return {
            "offline_mode": self.config.privacy.offline_mode,
            "confirm_web_queries": self.config.privacy.confirm_web_queries,
            "chat_model": self.config.ollama.chat_model,
            "embed_model": self.config.ollama.embed_model,
            "ollama": ollama_info,
            "counts": {
                "documents": doc_count,
                "memories": mem_count,
                "open_tasks": task_count,
            },
        }

    def set_offline_mode(self, enabled: bool) -> bool:
        self.config.privacy.offline_mode = bool(enabled)
        save_config(self.config, self.config_path)
        log_audit(self.conn, "settings_offline", f"offline_mode={enabled}", approved=True)
        return self.config.privacy.offline_mode

    def ensure_conversation(self, conversation_id: str | None = None, title: str | None = None) -> str:
        cid = conversation_id or uuid.uuid4().hex[:12]
        exists = self.conn.execute("SELECT id FROM conversations WHERE id = ?", (cid,)).fetchone()
        if not exists:
            self.conn.execute(
                "INSERT INTO conversations (id, title) VALUES (?, ?)",
                (cid, title or "New Chat"),
            )
            self.conn.commit()
        return cid

    def _get_history(self, conversation_id: str, limit: int = 6) -> list[dict[str, str]]:
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (conversation_id, limit),
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def _save_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: dict | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO messages (conversation_id, role, content, sources_json) VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, json.dumps(sources) if sources else None),
        )
        self.conn.commit()

    def prepare_context(
        self,
        prompt: str,
        conversation_id: str | None = None,
        allow_web: bool | None = None,
    ) -> dict:
        """Assemble local private context, decide routing, and optionally run sanitized web search."""
        cid = self.ensure_conversation(conversation_id, title=prompt[:60])
        route: RouteDecision = classify_intent(prompt, offline_mode=self.config.privacy.offline_mode)

        local_chunks = hybrid_search(self.conn, prompt, llm=self.llm, top_k=5)
        is_personal_query = bool(
            local_chunks
            or re.search(
                r"\b(my|me|i|mine|our|goal|goals|task|tasks|habit|habits|note|notes|file|files|project|projects|roadmap|memory|memories|remember|profile|schedule|deadline)\b",
                prompt,
                re.I,
            )
        )
        profile_text = load_profile(self.config.resolved_profile_path) if is_personal_query else ""
        memories = list_memories(self.conn, limit=12) if is_personal_query else []
        tasks = list_tasks(self.conn) if is_personal_query else []
        history = self._get_history(cid)

        web_results: list[dict] = []
        web_notice: str | None = None
        sanitized_query: str | None = None

        should_browse = (
            route.mode in {RouteMode.WEB_EXPLICIT, RouteMode.WEB_RECOMMENDED}
            and not self.config.privacy.offline_mode
        )
        if allow_web is False:
            should_browse = False

        if should_browse:
            try:
                sanitized_query = sanitize_query(prompt, self.config.privacy)
                if allow_web is True or not self.config.privacy.confirm_web_queries:
                    web_results = search_web(self.conn, sanitized_query, self.config.privacy)
                else:
                    web_notice = (
                        f"Web search recommended for sanitized query: '{sanitized_query}'. "
                        "Pass allow_web=True (or approve) to browse online."
                    )
            except (QueryPrivacyError, OfflineModeError) as exc:
                web_notice = f"Web search skipped for privacy/offline rule: {exc}"
            except Exception as exc:
                web_notice = f"Web search failed gracefully: {exc}"

        messages = build_chat_messages(
            user_message=prompt,
            profile_text=profile_text,
            memories=memories,
            local_chunks=local_chunks,
            tasks=tasks,
            web_results=web_results,
            history=history,
            persona_style=self.config.persona.style,
            assistant_name=self.config.persona.name,
        )

        sources = {
            "route": route.mode.value,
            "route_reason": route.reason,
            "sanitized_query": sanitized_query,
            "web_notice": web_notice,
            "local_files": list({c["file_path"] for c in local_chunks}),
            "web_urls": [{"title": w["title"], "url": w["url"]} for w in web_results],
        }
        return {"conversation_id": cid, "messages": messages, "sources": sources}

    def chat(
        self,
        prompt: str,
        conversation_id: str | None = None,
        allow_web: bool | None = None,
    ) -> dict:
        prepared = self.prepare_context(prompt, conversation_id=conversation_id, allow_web=allow_web)
        cid = prepared["conversation_id"]
        self._save_message(cid, "user", prompt)

        try:
            reply = self.llm.chat(prepared["messages"])
        except OllamaUnavailableError as exc:
            reply = (
                f"[Offline/LLM Notice] {exc}\n\n"
                f"Local context matched {len(prepared['sources']['local_files'])} document(s)."
            )

        self._save_message(cid, "assistant", reply, sources=prepared["sources"])
        return {
            "conversation_id": cid,
            "reply": reply,
            "sources": prepared["sources"],
        }

    def chat_stream(
        self,
        prompt: str,
        conversation_id: str | None = None,
        allow_web: bool | None = None,
    ) -> Iterator[dict]:
        prepared = self.prepare_context(prompt, conversation_id=conversation_id, allow_web=allow_web)
        cid = prepared["conversation_id"]
        self._save_message(cid, "user", prompt)
        yield {"type": "meta", "conversation_id": cid, "sources": prepared["sources"]}

        chunks: list[str] = []
        try:
            for token in self.llm.chat_stream(prepared["messages"]):
                chunks.append(token)
                yield {"type": "token", "token": token}
            full_reply = "".join(chunks).strip()
        except OllamaUnavailableError as exc:
            full_reply = f"[Offline/LLM Notice] {exc}"
            yield {"type": "token", "token": full_reply}

        self._save_message(cid, "assistant", full_reply, sources=prepared["sources"])
        yield {"type": "done", "conversation_id": cid}

    # --- Convenience wrappers exposed cleanly to CLI and FastAPI ---
    def index_documents(self, use_embeddings: bool = True) -> dict:
        return index_roots(self.conn, self.config, llm=self.llm, use_embeddings=use_embeddings)

    def get_documents(self) -> list[dict]:
        return list_documents(self.conn)

    def add_memory(self, content: str, category: str = "fact", pinned: bool = False) -> int:
        return remember(self.conn, content=content, category=category, pinned=pinned)

    def get_memories(self, category: str | None = None, query: str | None = None) -> list[dict]:
        return list_memories(self.conn, category=category, query=query)

    def request_forget(
        self,
        memory_id: int | None = None,
        query: str | None = None,
        source_ref: str | None = None,
    ) -> dict:
        return request_confirmation(
            self.conn,
            action_type="forget_memory",
            summary=f"Forget memory/documents matching id={memory_id}, query={query!r}, source={source_ref!r}",
            payload={"memory_id": memory_id, "query": query, "source_ref": source_ref},
        )

    def forget_now(
        self,
        memory_id: int | None = None,
        query: str | None = None,
        source_ref: str | None = None,
    ) -> dict:
        return forget(
            self.conn,
            memory_id=memory_id,
            query=query,
            source_ref=source_ref,
            ignore_file=self.config.resolved_ignore_file,
        )

    def add_task(
        self,
        title: str,
        project: str | None = None,
        priority: int = 2,
        due_date: str | None = None,
        recurrence: str | None = None,
    ) -> int:
        return add_task(self.conn, title=title, project=project, priority=priority, due_date=due_date, recurrence=recurrence)

    def get_tasks(self, status: str | None = None, project: str | None = None) -> list[dict]:
        return list_tasks(self.conn, status=status, project=project)

    def set_task_status(self, task_id: int, status: str) -> bool:
        return update_task_status(self.conn, task_id=task_id, status=status)

    def request_delete_task(self, task_id: int) -> dict:
        return request_confirmation(
            self.conn,
            action_type="delete_task",
            summary=f"Permanently delete task #{task_id}",
            payload={"task_id": task_id},
        )

    def request_delete_file(self, path: str) -> dict:
        safe_path = self.sandbox.validate(path)
        return request_confirmation(
            self.conn,
            action_type="delete_file",
            summary=f"Permanently delete file '{safe_path}'",
            payload={"path": str(safe_path)},
        )

    def get_pending_actions(self) -> list[dict]:
        return list_pending_actions(self.conn)

    def confirm_action(self, action_id: str) -> dict:
        return execute_tier3_action(
            self.conn,
            self.sandbox,
            action_id=action_id,
            ignore_file=self.config.resolved_ignore_file,
        )

    def reject_action(self, action_id: str) -> dict:
        return reject_action(self.conn, action_id)

    def get_audit_logs(self, limit: int = 25) -> list[dict]:
        return list_audit_logs(self.conn, limit=limit)

    def get_profile(self) -> str:
        return load_profile(self.config.resolved_profile_path)

    def update_profile(self, content: str) -> None:
        save_profile(self.config.resolved_profile_path, content)
        log_audit(self.conn, "profile_update", "Updated profile.md", approved=True)

    def transcribe_audio(self, audio_bytes: bytes, suffix: str = ".webm") -> str:
        text = self.voice.transcribe_bytes(audio_bytes, suffix=suffix)
        log_audit(self.conn, "voice_transcribe", f"chars={len(text)}", approved=True)
        return text
