"""Daily planner, habit streak tracker, and RFC 5545 (.ics) calendar export."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone

from assistant.db import bump_context_version, log_audit
from assistant.tools import list_tasks


VALID_FREQUENCIES = frozenset({"daily", "weekly"})


def _parse_iso_date(value: str) -> date:
    return date.fromisoformat(value.strip())


def _compute_streak(log_dates: list[str], frequency: str, ref_date: date) -> int:
    if not log_dates:
        return 0
    unique_days = sorted({_parse_iso_date(d) for d in log_dates}, reverse=True)
    day_set = set(unique_days)

    if frequency == "weekly":
        def _week_key(d: date) -> tuple[int, int]:
            iso = d.isocalendar()
            return (iso.year, iso.week)

        weeks = {_week_key(d) for d in unique_days}
        cursor = ref_date
        if _week_key(cursor) not in weeks:
            cursor = ref_date - timedelta(days=7)
        streak = 0
        while _week_key(cursor) in weeks:
            streak += 1
            cursor -= timedelta(days=7)
        return streak

    # Daily streak: counts consecutive days ending today or yesterday
    cursor = ref_date if ref_date in day_set else (ref_date - timedelta(days=1))
    streak = 0
    while cursor in day_set:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


def add_habit(
    conn: sqlite3.Connection,
    title: str,
    frequency: str = "daily",
    target_time: str | None = None,
) -> int:
    clean_title = title.strip()
    if not clean_title:
        raise ValueError("Habit title cannot be empty.")
    freq = frequency.lower().strip()
    if freq not in VALID_FREQUENCIES:
        freq = "daily"

    cur = conn.execute(
        "INSERT INTO habits (title, frequency, target_time) VALUES (?, ?, ?)",
        (clean_title, freq, target_time),
    )
    habit_id = int(cur.lastrowid)
    conn.commit()
    bump_context_version(conn)
    log_audit(conn, "habit_add", f"id={habit_id} title={clean_title!r} freq={freq}")
    return habit_id


def list_habits(conn: sqlite3.Connection, today: date | None = None) -> list[dict]:
    ref_day = today or date.today()
    ref_str = ref_day.isoformat()
    rows = conn.execute(
        "SELECT id, title, frequency, target_time, active, created_at FROM habits WHERE active = 1 ORDER BY id DESC"
    ).fetchall()

    result: list[dict] = []
    for row in rows:
        hid = int(row["id"])
        logs = conn.execute(
            "SELECT done_date FROM habit_logs WHERE habit_id = ? ORDER BY done_date DESC",
            (hid,),
        ).fetchall()
        dates = [r["done_date"] for r in logs]
        freq = row["frequency"] or "daily"
        if freq == "weekly":
            ref_iso = ref_day.isocalendar()
            done_today = any(
                _parse_iso_date(d).isocalendar()[:2] == (ref_iso.year, ref_iso.week)
                for d in dates
            )
        else:
            done_today = ref_str in dates

        result.append(
            {
                "id": hid,
                "title": row["title"],
                "frequency": freq,
                "target_time": row["target_time"],
                "done_today": done_today,
                "streak": _compute_streak(dates, freq, ref_day),
                "total_checkins": len(dates),
                "created_at": row["created_at"],
            }
        )
    return result


def checkin_habit(
    conn: sqlite3.Connection,
    habit_id: int | None = None,
    title_query: str | None = None,
    on_date: date | None = None,
) -> dict:
    ref_day = on_date or date.today()
    ref_str = ref_day.isoformat()

    row = None
    if habit_id is not None:
        row = conn.execute(
            "SELECT id, title, frequency FROM habits WHERE id = ? AND active = 1",
            (habit_id,),
        ).fetchone()
    elif title_query:
        q = f"%{title_query.strip().lower()}%"
        row = conn.execute(
            "SELECT id, title, frequency FROM habits WHERE LOWER(title) LIKE ? AND active = 1 ORDER BY id DESC LIMIT 1",
            (q,),
        ).fetchone()

    if not row:
        raise KeyError("Matching active habit not found.")

    hid = int(row["id"])
    conn.execute(
        "INSERT OR IGNORE INTO habit_logs (habit_id, done_date) VALUES (?, ?)",
        (hid, ref_str),
    )
    conn.commit()
    bump_context_version(conn)
    log_audit(conn, "habit_checkin", f"id={hid} date={ref_str}", approved=True)

    updated = next(h for h in list_habits(conn, today=ref_day) if h["id"] == hid)
    return updated


def daily_briefing(conn: sqlite3.Connection, today: date | None = None) -> dict:
    ref_day = today or date.today()
    ref_str = ref_day.isoformat()

    open_tasks = [t for t in list_tasks(conn) if t["status"] != "done"]
    overdue = [t for t in open_tasks if t.get("due_date") and t["due_date"] < ref_str]
    due_today = [t for t in open_tasks if t.get("due_date") == ref_str]
    high_prio = [
        t for t in open_tasks if t["priority"] == 1 and t not in overdue and t not in due_today
    ]
    habits = list_habits(conn, today=ref_day)

    lines: list[str] = [f"### Daily Plan ({ref_str})"]
    if overdue:
        lines.append("**Overdue Tasks:**")
        lines.extend(f"- **#{t['id']}** {t['title']} *(due {t['due_date']})*" for t in overdue[:5])
    if due_today:
        lines.append("**Due Today:**")
        lines.extend(f"- **#{t['id']}** {t['title']}" for t in due_today[:5])
    if high_prio:
        lines.append("**High Priority:**")
        lines.extend(f"- **#{t['id']}** {t['title']}" for t in high_prio[:4])
    if not overdue and not due_today and not high_prio:
        if open_tasks:
            lines.append("**Open Tasks:**")
            lines.extend(f"- **#{t['id']}** {t['title']}" for t in open_tasks[:5])
        else:
            lines.append("No open tasks right now.")

    if habits:
        lines.append("**Habits Today:**")
        for h in habits[:8]:
            mark = "done" if h["done_today"] else "pending"
            lines.append(f"- **#{h['id']}** {h['title']} [{h['frequency']}] — {mark} (streak: {h['streak']})")

    return {
        "date": ref_str,
        "overdue": overdue,
        "due_today": due_today,
        "open_tasks_count": len(open_tasks),
        "habits": habits,
        "markdown": "\n".join(lines),
    }


def _ics_escape(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\n", "\\n")
    )


def export_calendar_ics(conn: sqlite3.Connection, include_habits: bool = True, today: date | None = None) -> str:
    """Export open tasks (with due dates) and active habits as an RFC 5545 .ics calendar."""
    ref_day = today or date.today()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Personal AI Assistant//Local Planner//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
    ]

    for task in list_tasks(conn):
        if task["status"] == "done" or not task.get("due_date"):
            continue
        try:
            due = _parse_iso_date(task["due_date"])
        except ValueError:
            continue
        dt_start = due.strftime("%Y%m%d")
        dt_end = (due + timedelta(days=1)).strftime("%Y%m%d")
        desc = f"Priority {task['priority']} | Status {task['status']}"
        lines.extend([
            "BEGIN:VEVENT",
            f"UID:task-{task['id']}@personal-ai.local",
            f"DTSTAMP:{stamp}",
            f"DTSTART;VALUE=DATE:{dt_start}",
            f"DTEND;VALUE=DATE:{dt_end}",
            f"SUMMARY:{_ics_escape(task['title'])}",
            f"DESCRIPTION:{_ics_escape(desc)}",
            "END:VEVENT",
        ])

    if include_habits:
        for habit in list_habits(conn, today=ref_day):
            rrule = "RRULE:FREQ=WEEKLY" if habit["frequency"] == "weekly" else "RRULE:FREQ=DAILY"
            dt_start = ref_day.strftime("%Y%m%d")
            dt_end = (ref_day + timedelta(days=1)).strftime("%Y%m%d")
            habit_desc = f"Frequency: {habit['frequency']}"
            lines.extend([
                "BEGIN:VEVENT",
                f"UID:habit-{habit['id']}@personal-ai.local",
                f"DTSTAMP:{stamp}",
                f"DTSTART;VALUE=DATE:{dt_start}",
                f"DTEND;VALUE=DATE:{dt_end}",
                rrule,
                f"SUMMARY:{_ics_escape('Habit: ' + habit['title'])}",
                f"DESCRIPTION:{_ics_escape(habit_desc)}",
                "END:VEVENT",
            ])

    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"
