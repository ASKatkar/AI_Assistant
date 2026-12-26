"""SQLite database initialization, schema, response caching, and audit logging."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT UNIQUE NOT NULL,
    sha256 TEXT NOT NULL,
    title TEXT,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    heading TEXT,
    content TEXT NOT NULL,
    embedding BLOB
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    content='chunks',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content) VALUES('delete', old.id, old.content);
    INSERT INTO chunks_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_ref TEXT,
    pinned INTEGER DEFAULT 0,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    project TEXT,
    status TEXT DEFAULT 'todo',
    priority INTEGER DEFAULT 2,
    due_date TEXT,
    recurrence TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS habits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    frequency TEXT DEFAULT 'daily',
    target_time TEXT,
    active INTEGER DEFAULT 1,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS habit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    habit_id INTEGER NOT NULL REFERENCES habits(id) ON DELETE CASCADE,
    done_date TEXT NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(habit_id, done_date)
);

CREATE TABLE IF NOT EXISTS web_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT,
    extracted_text TEXT NOT NULL,
    fetched_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources_json TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS pending_actions (
    id TEXT PRIMARY KEY,
    action_type TEXT NOT NULL,
    risk_tier INTEGER NOT NULL,
    summary TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT DEFAULT 'pending',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    detail TEXT NOT NULL,
    approved INTEGER,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS app_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS response_cache (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cache_key TEXT UNIQUE NOT NULL,
    prompt TEXT NOT NULL,
    reply TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    context_version INTEGER NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Performance indexes
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_tasks_status_prio ON tasks(status, priority);
CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);
CREATE INDEX IF NOT EXISTS idx_web_cache_query_fetched ON web_cache(query, fetched_at);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
CREATE INDEX IF NOT EXISTS idx_response_cache_key ON response_cache(cache_key);
"""


def _migrate_legacy_habits(conn: sqlite3.Connection) -> None:
    """Safely upgrade older habits/habit_logs schemas if present on disk."""
    habit_cols = {r["name"] for r in conn.execute("PRAGMA table_info(habits)").fetchall()}
    if habit_cols and "title" not in habit_cols:
        conn.execute("ALTER TABLE habits RENAME TO habits_legacy")
        conn.execute(
            """
            CREATE TABLE habits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                frequency TEXT DEFAULT 'daily',
                target_time TEXT,
                active INTEGER DEFAULT 1,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        src_col = "name" if "name" in habit_cols else "''"
        conn.execute(
            f"INSERT INTO habits (id, title, frequency, created_at) "
            f"SELECT id, {src_col}, COALESCE(frequency, 'daily'), created_at FROM habits_legacy"
        )
        conn.execute("DROP TABLE habits_legacy")
    elif habit_cols:
        if "target_time" not in habit_cols:
            conn.execute("ALTER TABLE habits ADD COLUMN target_time TEXT")
        if "active" not in habit_cols:
            conn.execute("ALTER TABLE habits ADD COLUMN active INTEGER DEFAULT 1")

    log_cols = {r["name"] for r in conn.execute("PRAGMA table_info(habit_logs)").fetchall()}
    if log_cols and "done_date" not in log_cols:
        conn.execute("ALTER TABLE habit_logs RENAME TO habit_logs_legacy")
        conn.execute(
            """
            CREATE TABLE habit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                habit_id INTEGER NOT NULL REFERENCES habits(id) ON DELETE CASCADE,
                done_date TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(habit_id, done_date)
            )
            """
        )
        if "completed_date" in log_cols:
            conn.execute(
                "INSERT OR IGNORE INTO habit_logs (id, habit_id, done_date, created_at) "
                "SELECT id, habit_id, completed_date, created_at FROM habit_logs_legacy"
            )
        conn.execute("DROP TABLE habit_logs_legacy")

    conn.execute("CREATE INDEX IF NOT EXISTS idx_habit_logs_habit_date ON habit_logs(habit_id, done_date)")


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(db_path: str | Path) -> sqlite3.Connection:
    conn = get_connection(db_path)
    conn.executescript(SCHEMA_SQL)
    _migrate_legacy_habits(conn)
    conn.execute("INSERT OR IGNORE INTO app_meta (key, value) VALUES ('context_version', '1')")
    conn.commit()
    return conn


def get_context_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT value FROM app_meta WHERE key = 'context_version'").fetchone()
    return int(row["value"]) if row else 1


def bump_context_version(conn: sqlite3.Connection) -> int:
    next_ver = get_context_version(conn) + 1
    conn.execute(
        "INSERT INTO app_meta (key, value) VALUES ('context_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(next_ver),),
    )
    conn.execute("DELETE FROM response_cache")
    conn.commit()
    return next_ver


def get_cached_response(
    conn: sqlite3.Connection,
    cache_key: str,
    context_version: int,
) -> dict | None:
    row = conn.execute(
        "SELECT reply, sources_json FROM response_cache WHERE cache_key = ? AND context_version = ?",
        (cache_key, context_version),
    ).fetchone()
    if not row:
        return None
    return {
        "reply": row["reply"],
        "sources": json.loads(row["sources_json"]),
    }


def set_cached_response(
    conn: sqlite3.Connection,
    cache_key: str,
    prompt: str,
    reply: str,
    sources: dict,
    context_version: int,
    max_entries: int = 200,
) -> None:
    conn.execute(
        """
        INSERT INTO response_cache (cache_key, prompt, reply, sources_json, context_version)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(cache_key) DO UPDATE SET
            reply = excluded.reply,
            sources_json = excluded.sources_json,
            context_version = excluded.context_version,
            created_at = CURRENT_TIMESTAMP
        """,
        (cache_key, prompt, reply, json.dumps(sources), context_version),
    )
    # Keep cache bounded so SQLite stays tiny
    conn.execute(
        """
        DELETE FROM response_cache
        WHERE id NOT IN (SELECT id FROM response_cache ORDER BY id DESC LIMIT ?)
        """,
        (max_entries,),
    )
    conn.commit()


def cleanup_expired_web_cache(conn: sqlite3.Connection, ttl_hours: int = 24) -> int:
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=ttl_hours)).strftime("%Y-%m-%d %H:%M:%S")
    cur = conn.execute("DELETE FROM web_cache WHERE fetched_at < ?", (cutoff,))
    conn.commit()
    return cur.rowcount


def check_db_health(conn: sqlite3.Connection) -> dict:
    integrity_row = conn.execute("PRAGMA integrity_check").fetchone()
    integrity = integrity_row[0] if integrity_row else "unknown"
    tables = ("documents", "chunks", "memories", "tasks", "habits", "habit_logs", "web_cache", "response_cache", "audit_log")
    counts = {
        tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        for tbl in tables
    }
    return {
        "integrity": integrity,
        "context_version": get_context_version(conn),
        "counts": counts,
    }


def log_audit(
    conn: sqlite3.Connection,
    event_type: str,
    detail: str,
    approved: bool | None = None,
) -> int:
    approved_val = None if approved is None else (1 if approved else 0)
    cur = conn.execute(
        "INSERT INTO audit_log (event_type, detail, approved) VALUES (?, ?, ?)",
        (event_type, detail, approved_val),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_audit_logs(conn: sqlite3.Connection, limit: int = 25) -> list[dict]:
    rows = conn.execute(
        "SELECT id, event_type, detail, approved, created_at FROM audit_log ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]
