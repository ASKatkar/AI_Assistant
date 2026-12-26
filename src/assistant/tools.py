"""Local task/habit management, sandboxed file tools, and confirmation gate."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path

from assistant.config import PathSandbox
from assistant.db import bump_context_version, log_audit
from assistant.memory import forget


VALID_TASK_STATUSES = frozenset({"todo", "in_progress", "done"})


class ConfirmationRequiredError(PermissionError):
    """Raised when a Tier-3 action is attempted without explicit confirmation."""


def add_task(
    conn: sqlite3.Connection,
    title: str,
    project: str | None = None,
    priority: int = 2,
    due_date: str | None = None,
    recurrence: str | None = None,
) -> int:
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Task title cannot be empty.")
    prio = max(1, min(3, int(priority)))
    cur = conn.execute(
        """
        INSERT INTO tasks (title, project, priority, due_date, recurrence)
        VALUES (?, ?, ?, ?, ?)
        """,
        (clean_title, project, prio, due_date, recurrence),
    )
    task_id = int(cur.lastrowid)
    conn.commit()
    bump_context_version(conn)
    log_audit(conn, "task_add", f"id={task_id} title={clean_title!r}")
    return task_id


def list_tasks(
    conn: sqlite3.Connection,
    status: str | None = None,
    project: str | None = None,
) -> list[dict]:
    sql = "SELECT id, title, project, status, priority, due_date, recurrence, created_at FROM tasks WHERE 1=1"
    params: list[object] = []
    if status:
        sql += " AND status = ?"
        params.append(status)
    if project:
        sql += " AND project = ?"
        params.append(project)
    sql += " ORDER BY CASE status WHEN 'in_progress' THEN 0 WHEN 'todo' THEN 1 ELSE 2 END, priority ASC, id DESC"
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def update_task_status(conn: sqlite3.Connection, task_id: int, status: str) -> bool:
    clean = status.lower().strip()
    if clean not in VALID_TASK_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Must be one of {sorted(VALID_TASK_STATUSES)}.")
    cur = conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (clean, task_id))
    conn.commit()
    if cur.rowcount > 0:
        bump_context_version(conn)
    log_audit(conn, "task_update", f"id={task_id} status={clean}")
    return cur.rowcount > 0


def read_local_file(conn: sqlite3.Connection, sandbox: PathSandbox, path: str | Path) -> str:
    safe_path = sandbox.validate(path)
    if not safe_path.exists() or not safe_path.is_file():
        raise FileNotFoundError(f"File not found: {safe_path}")
    log_audit(conn, "file_read", f"path={safe_path}")
    return safe_path.read_text(encoding="utf-8", errors="replace")


def write_local_note(
    conn: sqlite3.Connection,
    sandbox: PathSandbox,
    path: str | Path,
    content: str,
) -> Path:
    safe_path = sandbox.validate(path)
    safe_path.parent.mkdir(parents=True, exist_ok=True)
    safe_path.write_text(content, encoding="utf-8")
    log_audit(conn, "file_write", f"path={safe_path}")
    return safe_path


def request_confirmation(
    conn: sqlite3.Connection,
    action_type: str,
    summary: str,
    payload: dict,
    risk_tier: int = 3,
) -> dict:
    """Create a pending Tier-3 confirmation record."""
    action_id = uuid.uuid4().hex[:12]
    conn.execute(
        """
        INSERT INTO pending_actions (id, action_type, risk_tier, summary, payload_json, status)
        VALUES (?, ?, ?, ?, ?, 'pending')
        """,
        (action_id, action_type, risk_tier, summary, json.dumps(payload)),
    )
    conn.commit()
    log_audit(conn, "tool_confirm_requested", f"id={action_id} type={action_type} summary={summary!r}")
    return {
        "id": action_id,
        "action_type": action_type,
        "risk_tier": risk_tier,
        "summary": summary,
        "payload": payload,
        "status": "pending",
    }


def list_pending_actions(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT id, action_type, risk_tier, summary, payload_json, status, created_at FROM pending_actions WHERE status = 'pending' ORDER BY created_at DESC"
    ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["payload"] = json.loads(item.pop("payload_json"))
        result.append(item)
    return result


def execute_tier3_action(
    conn: sqlite3.Connection,
    sandbox: PathSandbox,
    action_id: str | None = None,
    ignore_file: str | Path | None = None,
    require_pending_approval: bool = True,
) -> dict:
    """Execute a confirmed Tier-3 action; refuses unconfirmed calls."""
    if require_pending_approval and not action_id:
        raise ConfirmationRequiredError("Explicit pending confirmation ID is required for Tier-3 actions.")

    row = conn.execute(
        "SELECT id, action_type, summary, payload_json, status FROM pending_actions WHERE id = ?",
        (action_id,),
    ).fetchone()
    if not row:
        raise KeyError(f"Pending action '{action_id}' not found.")
    if row["status"] != "pending":
        raise ValueError(f"Action '{action_id}' is already '{row['status']}'.")

    payload = json.loads(row["payload_json"])
    action_type = row["action_type"]

    if action_type == "delete_file":
        safe_path = sandbox.validate(payload["path"])
        if safe_path.exists():
            safe_path.unlink()
        bump_context_version(conn)
        result = {"deleted_file": str(safe_path)}
    elif action_type == "delete_task":
        cur = conn.execute("DELETE FROM tasks WHERE id = ?", (int(payload["task_id"]),))
        conn.commit()
        if cur.rowcount > 0:
            bump_context_version(conn)
        result = {"deleted_tasks": cur.rowcount}
    elif action_type == "delete_habit":
        cur = conn.execute("DELETE FROM habits WHERE id = ?", (int(payload["habit_id"]),))
        conn.commit()
        if cur.rowcount > 0:
            bump_context_version(conn)
        result = {"deleted_habits": cur.rowcount}
    elif action_type == "forget_memory":
        result = forget(
            conn,
            memory_id=payload.get("memory_id"),
            query=payload.get("query"),
            source_ref=payload.get("source_ref"),
            ignore_file=ignore_file,
        )
    else:
        raise ValueError(f"Unsupported Tier-3 action_type: {action_type}")

    conn.execute("UPDATE pending_actions SET status = 'confirmed' WHERE id = ?", (action_id,))
    conn.commit()
    log_audit(conn, "tool_confirm_executed", f"id={action_id} type={action_type}", approved=True)
    return {"id": action_id, "status": "confirmed", "result": result}


def reject_action(conn: sqlite3.Connection, action_id: str) -> dict:
    row = conn.execute("SELECT id, action_type, status FROM pending_actions WHERE id = ?", (action_id,)).fetchone()
    if not row:
        raise KeyError(f"Pending action '{action_id}' not found.")
    conn.execute("UPDATE pending_actions SET status = 'rejected' WHERE id = ?", (action_id,))
    conn.commit()
    log_audit(conn, "tool_confirm_rejected", f"id={action_id} type={row['action_type']}", approved=False)
    return {"id": action_id, "status": "rejected"}
