"""Personal memory management with explicit consent and cascade forgetting."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from assistant.db import bump_context_version, log_audit


VALID_CATEGORIES = frozenset({"goal", "preference", "project", "routine", "fact"})


def load_profile(profile_path: str | Path) -> str:
    path = Path(profile_path)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def save_profile(profile_path: str | Path, content: str) -> None:
    path = Path(profile_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")


def remember(
    conn: sqlite3.Connection,
    content: str,
    category: str = "fact",
    source_type: str = "user_explicit",
    source_ref: str | None = None,
    pinned: bool = False,
) -> int:
    clean_content = content.strip()
    if not clean_content:
        raise ValueError("Memory content cannot be empty.")
    cat = category.lower().strip()
    if cat not in VALID_CATEGORIES:
        cat = "fact"

    cur = conn.execute(
        """
        INSERT INTO memories (category, content, source_type, source_ref, pinned)
        VALUES (?, ?, ?, ?, ?)
        """,
        (cat, clean_content, source_type, source_ref, 1 if pinned else 0),
    )
    mem_id = int(cur.lastrowid)
    conn.commit()
    bump_context_version(conn)
    log_audit(conn, "memory_remember", f"id={mem_id} category={cat} source={source_ref}")
    return mem_id


def list_memories(
    conn: sqlite3.Connection,
    category: str | None = None,
    query: str | None = None,
    limit: int = 50,
) -> list[dict]:
    sql = "SELECT id, category, content, source_type, source_ref, pinned, created_at FROM memories WHERE 1=1"
    params: list[object] = []

    if category:
        sql += " AND category = ?"
        params.append(category.lower().strip())
    if query:
        sql += " AND (LOWER(content) LIKE ? OR LOWER(COALESCE(source_ref, '')) LIKE ?)"
        pattern = f"%{query.lower().strip()}%"
        params.extend([pattern, pattern])

    sql += " ORDER BY pinned DESC, id DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def _append_ignore_pattern(ignore_file: Path, file_path: str) -> None:
    ignore_file.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if ignore_file.exists():
        existing = {
            line.strip()
            for line in ignore_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    normalized = file_path.replace("\\", "/")
    if normalized not in existing:
        with ignore_file.open("a", encoding="utf-8") as fh:
            fh.write(f"\n{normalized}\n")


def forget(
    conn: sqlite3.Connection,
    memory_id: int | None = None,
    query: str | None = None,
    source_ref: str | None = None,
    ignore_file: str | Path | None = None,
) -> dict:
    """Cascade-delete matching memories and linked indexed documents."""
    if memory_id is None and not query and not source_ref:
        raise ValueError("Specify memory_id, query, or source_ref to forget.")

    deleted_memories = 0
    deleted_documents = 0
    ignored_paths: list[str] = []

    if memory_id is not None:
        cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        deleted_memories += cur.rowcount

    if source_ref:
        cur = conn.execute("DELETE FROM memories WHERE source_ref = ?", (source_ref,))
        deleted_memories += cur.rowcount
        doc_rows = conn.execute(
            "SELECT id, file_path FROM documents WHERE file_path = ?", (source_ref,)
        ).fetchall()
        for row in doc_rows:
            conn.execute("DELETE FROM documents WHERE id = ?", (row["id"],))
            deleted_documents += 1
            ignored_paths.append(row["file_path"])

    if query:
        pattern = f"%{query.lower().strip()}%"
        cur = conn.execute(
            "DELETE FROM memories WHERE LOWER(content) LIKE ? OR LOWER(COALESCE(source_ref, '')) LIKE ?",
            (pattern, pattern),
        )
        deleted_memories += cur.rowcount

        doc_rows = conn.execute(
            "SELECT id, file_path FROM documents WHERE LOWER(file_path) LIKE ? OR LOWER(COALESCE(title, '')) LIKE ?",
            (pattern, pattern),
        ).fetchall()
        for row in doc_rows:
            conn.execute("DELETE FROM documents WHERE id = ?", (row["id"],))
            deleted_documents += 1
            ignored_paths.append(row["file_path"])

    conn.commit()
    if deleted_memories > 0 or deleted_documents > 0:
        bump_context_version(conn)

    if ignore_file and ignored_paths:
        ignore_path = Path(ignore_file)
        for fp in ignored_paths:
            _append_ignore_pattern(ignore_path, fp)

    log_audit(
        conn,
        "memory_forget",
        f"deleted_memories={deleted_memories}, deleted_documents={deleted_documents}, query={query!r}, id={memory_id}, source={source_ref!r}",
        approved=True,
    )
    return {
        "deleted_memories": deleted_memories,
        "deleted_documents": deleted_documents,
        "ignored_paths": ignored_paths,
    }
