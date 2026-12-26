"""Core orchestration engine connecting storage, RAG, web search, tools, and Ollama."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Iterator

from assistant.actions import ParsedAction, parse_natural_action
from assistant.config import AssistantConfig, PathSandbox, load_config, save_config
from assistant.db import (
    bump_context_version,
    check_db_health,
    cleanup_expired_web_cache,
    get_cached_response,
    get_context_version,
    init_db,
    list_audit_logs,
    log_audit,
    set_cached_response,
)
from assistant.indexer import (
    SUPPORTED_EXTENSIONS,
    has_lexical_or_title_match,
    hybrid_search,
    index_roots,
    list_documents,
)
from assistant.llm import OllamaClient, OllamaUnavailableError
from assistant.memory import forget, list_memories, load_profile, remember, save_profile
from assistant.planner import (
    add_habit,
    checkin_habit,
    daily_briefing,
    export_calendar_ics,
    list_habits,
)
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
from assistant.voice import LocalVoiceSynthesizer, LocalVoiceTranscriber
from assistant.web import OfflineModeError, QueryPrivacyError, sanitize_query, search_web


FOLLOWUP_CUES_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|above|more|else|drawbacks|advantages|disadvantages|example|examples|step\s*\d+|why|elaborate)\b",
    re.I,
)
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def rewrite_search_query(prompt: str, history: list[dict[str, str]]) -> str:
    """Expand short/anaphoric follow-ups using the previous user turn for better RAG recall."""
    clean = prompt.strip()
    if not clean or not history:
        return clean

    tokens = re.findall(r"[A-Za-z0-9_]+", clean)
    if len(tokens) > 9 or not FOLLOWUP_CUES_RE.search(clean):
        return clean

    prev_users = [m["content"].strip() for m in history if m.get("role") == "user" and m.get("content", "").strip()]
    if not prev_users:
        return clean

    prev_terms = re.findall(r"[A-Za-z0-9_]+", prev_users[-1])[:10]
    if not prev_terms:
        return clean
    return f"{' '.join(prev_terms)} {clean}".strip()


class AssistantEngine:
    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.config_path = Path(config_path).resolve()
        self.config: AssistantConfig = load_config(self.config_path)
        self.conn: sqlite3.Connection = init_db(self.config.resolved_db_path)
        self.sandbox = PathSandbox(self.config.resolved_allowed_roots)
        self.llm = OllamaClient(self.config.ollama)
        self.voice = LocalVoiceTranscriber(self.config.voice)
        self.tts = LocalVoiceSynthesizer(self.config.voice, self.config.resolved_voices_dir)
        self._index_lock = threading.RLock()
        cleanup_expired_web_cache(self.conn, self.config.privacy.web_cache_ttl_hours)

    def close(self) -> None:
        self.conn.close()

    def status(self) -> dict:
        ollama_info = self.llm.health()
        doc_count = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        mem_count = self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        task_count = self.conn.execute("SELECT COUNT(*) FROM tasks WHERE status != 'done'").fetchone()[0]
        habit_count = self.conn.execute("SELECT COUNT(*) FROM habits WHERE active = 1").fetchone()[0]
        return {
            "offline_mode": self.config.privacy.offline_mode,
            "confirm_web_queries": self.config.privacy.confirm_web_queries,
            "chat_model": self.config.ollama.chat_model,
            "embed_model": self.config.ollama.embed_model,
            "ollama": ollama_info,
            "voice": {
                "stt_enabled": self.config.voice.enabled,
                "tts_enabled": self.config.voice.tts_enabled,
                "tts_ready": self.tts.is_ready(),
                "tts_voice": self.config.voice.tts_voice,
            },
            "counts": {
                "documents": doc_count,
                "memories": mem_count,
                "open_tasks": task_count,
                "habits": habit_count,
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
        history = self._get_history(cid)
        search_query = rewrite_search_query(prompt, history)

        skip_rag = route.is_greeting or route.is_smalltalk
        should_run_rag = False
        if not skip_rag:
            should_run_rag = route.explicit_local_docs or has_lexical_or_title_match(
                self.conn, search_query
            )

        if should_run_rag:
            with self._index_lock:
                local_chunks = hybrid_search(
                    self.conn,
                    search_query,
                    llm=self.llm,
                    top_k=self.config.rag.top_k,
                    recall_k=self.config.rag.recall_k,
                    min_cosine_sim=self.config.rag.min_cosine_sim,
                )
        else:
            local_chunks = []

        is_personal_query = bool(
            local_chunks
            or route.is_greeting
            or re.search(
                r"\b(my|me|i|mine|our|goal|goals|task|tasks|habit|habits|note|notes|file|files|project|projects|roadmap|memory|memories|remember|profile|schedule|deadline)\b",
                prompt,
                re.I,
            )
        )
        profile_text = load_profile(self.config.resolved_profile_path)
        memories = list_memories(self.conn, limit=12) if is_personal_query else []
        if is_personal_query:
            all_tasks = list_tasks(self.conn)
            tasks = [t for t in all_tasks if t["status"] != "done"][:5] if route.is_greeting else all_tasks
        else:
            tasks = []
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M (%A)")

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
            current_time=now_str,
        )

        local_evidence = [
            {
                "file_path": c["file_path"],
                "filename": Path(c["file_path"]).name,
                "heading": c.get("heading", "Document"),
                "score": c.get("score", 0.0),
                "snippet": c.get("snippet") or c["content"][:240],
            }
            for c in local_chunks
        ]

        sources = {
            "route": route.mode.value,
            "route_reason": route.reason,
            "rag_used": bool(should_run_rag),
            "cached": False,
            "search_query": search_query,
            "sanitized_query": sanitized_query,
            "web_notice": web_notice,
            "local_files": list({c["file_path"] for c in local_chunks}),
            "local_evidence": local_evidence,
            "web_urls": [{"title": w["title"], "url": w["url"]} for w in web_results],
        }
        cacheable = (
            not route.is_greeting
            and not route.is_smalltalk
            and allow_web is not True
            and not web_results
            and not web_notice
        )
        cache_key = (
            self._build_cache_key(prompt, history)
            if cacheable
            else None
        )
        return {
            "conversation_id": cid,
            "messages": messages,
            "sources": sources,
            "cache_key": cache_key,
        }

    def _build_cache_key(self, prompt: str, history: list[dict[str, str]]) -> str:
        norm_prompt = " ".join(prompt.strip().lower().split())
        hist_tail = json.dumps(history[-2:], sort_keys=True) if history else ""
        ctx_ver = get_context_version(self.conn)
        raw = "|".join([
            norm_prompt,
            hist_tail,
            str(ctx_ver),
            str(self.config.privacy.offline_mode),
            self.config.ollama.chat_model,
            self.config.persona.style,
            self.config.persona.name,
        ])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _try_natural_action(self, prompt: str, conversation_id: str | None) -> dict | None:
        parsed: ParsedAction | None = parse_natural_action(prompt)
        if parsed is None:
            return None

        cid = self.ensure_conversation(conversation_id, title=prompt[:60])
        self._save_message(cid, "user", prompt)
        sources: dict = {
            "route": "local_only",
            "route_reason": f"Direct natural action: {parsed.kind}",
            "rag_used": False,
            "cached": False,
            "local_files": [],
            "local_evidence": [],
            "web_urls": [],
        }
        pending_action: dict | None = None

        if parsed.kind == "add_task":
            tid = self.add_task(
                title=parsed.title,
                priority=parsed.priority,
                due_date=parsed.due_date,
            )
            due_part = f" (due {parsed.due_date})" if parsed.due_date else ""
            reply = f"Added task **#{tid}**: {parsed.title}{due_part}."
        elif parsed.kind == "complete_task":
            ok = self.set_task_status(parsed.task_id or 0, "done")
            reply = (
                f"Marked task **#{parsed.task_id}** as done."
                if ok
                else f"Task **#{parsed.task_id}** was not found."
            )
        elif parsed.kind == "list_tasks":
            open_tasks = [t for t in self.get_tasks() if t["status"] != "done"]
            if not open_tasks:
                reply = "You have no open tasks right now."
            else:
                lines = [
                    f"- **#{t['id']}** [{t['status']}] {t['title']}"
                    + (f" *(due {t['due_date']})*" if t.get("due_date") else "")
                    for t in open_tasks[:10]
                ]
                reply = "### Open Tasks\n" + "\n".join(lines)
        elif parsed.kind == "remember":
            mid = self.add_memory(content=parsed.title, category=parsed.category)
            reply = f"Saved to memory **#{mid}** [{parsed.category}]: {parsed.title}"
        elif parsed.kind == "forget":
            pending_action = self.request_forget(query=parsed.query)
            sources["pending_action"] = pending_action
            reply = f"Confirmation required before deleting items matching `{parsed.query}`."
        elif parsed.kind == "daily_briefing":
            reply = self.get_daily_briefing()["markdown"]
        elif parsed.kind == "add_habit":
            hid = self.add_habit(title=parsed.title, frequency=parsed.frequency)
            reply = f"Added **{parsed.frequency}** habit **#{hid}**: {parsed.title}."
        elif parsed.kind == "checkin_habit":
            try:
                updated = self.checkin_habit(
                    habit_id=parsed.task_id,
                    title_query=parsed.query or None,
                )
                reply = f"Checked in **{updated['title']}** — current streak: **{updated['streak']}**."
            except KeyError:
                reply = "No matching active habit found to check in."
        elif parsed.kind == "list_habits":
            habits = self.get_habits()
            if not habits:
                reply = "You have no active habits yet."
            else:
                lines = [
                    f"- **#{h['id']}** {h['title']} [{h['frequency']}] — "
                    + ("done" if h["done_today"] else "pending")
                    + f" (streak: {h['streak']})"
                    for h in habits[:10]
                ]
                reply = "### Active Habits\n" + "\n".join(lines)
        else:
            return None

        self._save_message(cid, "assistant", reply, sources=sources)
        return {
            "conversation_id": cid,
            "reply": reply,
            "sources": sources,
            "pending_action": pending_action,
        }

    def chat(
        self,
        prompt: str,
        conversation_id: str | None = None,
        allow_web: bool | None = None,
    ) -> dict:
        if allow_web is not True:
            action_res = self._try_natural_action(prompt, conversation_id)
            if action_res is not None:
                return action_res

        prepared = self.prepare_context(prompt, conversation_id=conversation_id, allow_web=allow_web)
        cid = prepared["conversation_id"]
        self._save_message(cid, "user", prompt)

        cache_key = prepared.get("cache_key")
        ctx_ver = get_context_version(self.conn)
        if cache_key:
            hit = get_cached_response(self.conn, cache_key, ctx_ver)
            if hit is not None:
                hit_sources = {**hit["sources"], "cached": True}
                self._save_message(cid, "assistant", hit["reply"], sources=hit_sources)
                return {
                    "conversation_id": cid,
                    "reply": hit["reply"],
                    "sources": hit_sources,
                }

        try:
            reply = self.llm.chat(prepared["messages"])
            if cache_key and reply and not reply.startswith("[Offline/LLM Notice]"):
                set_cached_response(self.conn, cache_key, prompt, reply, prepared["sources"], ctx_ver)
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
        if allow_web is not True:
            action_res = self._try_natural_action(prompt, conversation_id)
            if action_res is not None:
                cid = action_res["conversation_id"]
                yield {"type": "meta", "conversation_id": cid, "sources": action_res["sources"]}
                if action_res.get("pending_action"):
                    yield {"type": "pending_action", "pending_action": action_res["pending_action"]}
                yield {"type": "token", "token": action_res["reply"]}
                yield {"type": "done", "conversation_id": cid}
                return

        prepared = self.prepare_context(prompt, conversation_id=conversation_id, allow_web=allow_web)
        cid = prepared["conversation_id"]
        self._save_message(cid, "user", prompt)

        cache_key = prepared.get("cache_key")
        ctx_ver = get_context_version(self.conn)
        if cache_key:
            hit = get_cached_response(self.conn, cache_key, ctx_ver)
            if hit is not None:
                hit_sources = {**hit["sources"], "cached": True}
                yield {"type": "meta", "conversation_id": cid, "sources": hit_sources}
                yield {"type": "token", "token": hit["reply"]}
                self._save_message(cid, "assistant", hit["reply"], sources=hit_sources)
                yield {"type": "done", "conversation_id": cid}
                return

        yield {"type": "meta", "conversation_id": cid, "sources": prepared["sources"]}

        chunks: list[str] = []
        failed = False
        try:
            for token in self.llm.chat_stream(prepared["messages"]):
                chunks.append(token)
                yield {"type": "token", "token": token}
            full_reply = "".join(chunks).strip()
        except OllamaUnavailableError as exc:
            failed = True
            full_reply = f"[Offline/LLM Notice] {exc}"
            yield {"type": "token", "token": full_reply}

        if cache_key and not failed and full_reply and not full_reply.startswith("[Offline/LLM Notice]"):
            set_cached_response(self.conn, cache_key, prompt, full_reply, prepared["sources"], ctx_ver)

        self._save_message(cid, "assistant", full_reply, sources=prepared["sources"])
        yield {"type": "done", "conversation_id": cid}

    # --- Convenience wrappers exposed cleanly to CLI and FastAPI ---
    def index_documents(self, use_embeddings: bool = True) -> dict:
        with self._index_lock:
            return index_roots(self.conn, self.config, llm=self.llm, use_embeddings=use_embeddings)

    def save_uploaded_document(self, filename: str, raw_bytes: bytes, use_embeddings: bool = True) -> dict:
        clean_name = Path(filename or "").name.strip()
        if not clean_name or clean_name in {".", ".."}:
            raise ValueError("Invalid filename.")
        if Path(clean_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{Path(clean_name).suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        if not raw_bytes:
            raise ValueError("Uploaded file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

        notes_dir = self.config.resolved_notes_dir
        notes_dir.mkdir(parents=True, exist_ok=True)
        safe_target = self.sandbox.validate(notes_dir / clean_name)
        safe_target.write_bytes(raw_bytes)

        with self._index_lock:
            idx_res = index_roots(
                self.conn,
                self.config,
                llm=self.llm,
                use_embeddings=use_embeddings,
            )
        log_audit(self.conn, "document_upload", f"file={clean_name} bytes={len(raw_bytes)}", approved=True)
        return {
            "filename": clean_name,
            "file_path": str(safe_target),
            "index_result": idx_res,
        }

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

    def add_habit(self, title: str, frequency: str = "daily", target_time: str | None = None) -> int:
        return add_habit(self.conn, title=title, frequency=frequency, target_time=target_time)

    def get_habits(self) -> list[dict]:
        return list_habits(self.conn)

    def checkin_habit(self, habit_id: int | None = None, title_query: str | None = None) -> dict:
        return checkin_habit(self.conn, habit_id=habit_id, title_query=title_query)

    def request_delete_habit(self, habit_id: int) -> dict:
        return request_confirmation(
            self.conn,
            action_type="delete_habit",
            summary=f"Permanently delete habit #{habit_id}",
            payload={"habit_id": habit_id},
        )

    def get_daily_briefing(self) -> dict:
        return daily_briefing(self.conn)

    def export_ics(self, include_habits: bool = True) -> str:
        ics = export_calendar_ics(self.conn, include_habits=include_habits)
        log_audit(self.conn, "calendar_export_ics", f"include_habits={include_habits}", approved=True)
        return ics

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
        bump_context_version(self.conn)
        log_audit(self.conn, "profile_update", "Updated profile.md", approved=True)

    def doctor(self) -> dict:
        db_info = check_db_health(self.conn)
        ollama_health = self.llm.health()
        loaded = self.llm.running_models() if ollama_health.get("running") else []
        roots_status = [
            {"path": str(r), "exists": r.exists(), "is_dir": r.is_dir()}
            for r in self.config.resolved_allowed_roots
        ]
        models_available = set(ollama_health.get("models", []))
        chat_present = any(
            m == self.config.ollama.chat_model or m.startswith(f"{self.config.ollama.chat_model}:")
            for m in models_available
        )
        embed_present = any(
            m == self.config.ollama.embed_model or m.startswith(f"{self.config.ollama.embed_model}:")
            for m in models_available
        )
        return {
            "db": db_info,
            "allowed_roots": roots_status,
            "ollama": {
                **ollama_health,
                "chat_model_ready": chat_present,
                "embed_model_ready": embed_present,
                "loaded_models": loaded,
            },
            "privacy": {
                "offline_mode": self.config.privacy.offline_mode,
                "confirm_web_queries": self.config.privacy.confirm_web_queries,
            },
            "voice": {
                "enabled": self.config.voice.enabled,
                "model": self.config.voice.model,
                "tts_enabled": self.config.voice.tts_enabled,
                "tts_ready": self.tts.is_ready(),
                "tts_voice": self.config.voice.tts_voice,
            },
        }

    def transcribe_audio(self, audio_bytes: bytes, suffix: str = ".webm") -> str:
        text = self.voice.transcribe_bytes(audio_bytes, suffix=suffix)
        log_audit(self.conn, "voice_transcribe", f"chars={len(text)}", approved=True)
        return text

    def synthesize_speech(self, text: str) -> bytes:
        wav_bytes = self.tts.synthesize_wav_bytes(text)
        log_audit(self.conn, "voice_speak", f"bytes={len(wav_bytes)}", approved=True)
        return wav_bytes
