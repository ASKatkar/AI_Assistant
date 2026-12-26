"""Deterministic (<5ms) natural-language action parser for tasks and memories."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True)
class ParsedAction:
    kind: str  # "add_task" | "complete_task" | "list_tasks" | "remember" | "forget" | "add_habit" | "checkin_habit" | "list_habits" | "daily_briefing"
    title: str = ""
    due_date: str | None = None
    priority: int = 2
    task_id: int | None = None
    query: str = ""
    category: str = "fact"
    frequency: str = "daily"


ADD_TASK_RE = re.compile(
    r"^(?:please\s+)?(?:add|create)\s+(?:a\s+)?task(?:\s+to|\s*:)?\s+(.+)$",
    re.I,
)
REMIND_RE = re.compile(r"^(?:please\s+)?remind\s+me\s+to\s+(.+)$", re.I)
DONE_TASK_RE = re.compile(
    r"^(?:please\s+)?(?:mark|set|complete|finish)\s+task\s*#?(\d+)(?:\s+(?:as\s+)?done)?[.! ]*$",
    re.I,
)
LIST_TASKS_RE = re.compile(
    r"^(?:please\s+)?(?:list|show|what\s+are)\s+(?:all\s+)?my\s+(?:open\s+)?tasks\b[?!. ]*$",
    re.I,
)
REMEMBER_RE = re.compile(
    r"^(?:please\s+)?remember\s+(?:that\s+)?(.+)$",
    re.I,
)
FORGET_RE = re.compile(
    r"^(?:please\s+)?forget\s+(?:about\s+|that\s+|everything\s+about\s+)?(.+)$",
    re.I,
)
DAILY_BRIEFING_RE = re.compile(
    r"^(?:what(?:'s|\s+is)\s+my\s+(?:plan|schedule|briefing)(?:\s+for)?\s+today|daily\s+(?:plan|briefing)|today(?:'s)?\s+plan)[?!. ]*$",
    re.I,
)
ADD_HABIT_RE = re.compile(
    r"^(?:please\s+)?(?:add|create|track)\s+(?:a\s+)?(?:(daily|weekly)\s+)?habit(?:\s+to|\s*:)?\s+(.+)$",
    re.I,
)
LIST_HABITS_RE = re.compile(
    r"^(?:please\s+)?(?:list|show|what\s+are)\s+(?:all\s+)?my\s+habits\b[?!. ]*$",
    re.I,
)
CHECKIN_HABIT_RE = re.compile(
    r"^(?:please\s+)?(?:did|completed|check\s*in|done)\s+habit\s+(.+)$",
    re.I,
)


def _extract_due_and_priority(raw_text: str) -> tuple[str, str | None, int]:
    text = raw_text.strip().rstrip(".!")
    due_date: str | None = None
    priority = 2

    if re.search(r"\b(urgent|high\s+priority)\b", text, re.I):
        priority = 1
        text = re.sub(r"\b(urgent|high\s+priority)\b", "", text, flags=re.I)
    elif re.search(r"\blow\s+priority\b", text, re.I):
        priority = 3
        text = re.sub(r"\blow\s+priority\b", "", text, flags=re.I)

    iso_match = re.search(r"\b(?:by|on|due)\s+(\d{4}-\d{2}-\d{2})\b", text, re.I)
    if iso_match:
        due_date = iso_match.group(1)
        text = text[: iso_match.start()] + text[iso_match.end() :]
    elif re.search(r"\btomorrow\b", text, re.I):
        due_date = (date.today() + timedelta(days=1)).isoformat()
        text = re.sub(r"\b(?:by\s+|for\s+)?tomorrow\b", "", text, flags=re.I)
    elif re.search(r"\btoday\b", text, re.I):
        due_date = date.today().isoformat()
        text = re.sub(r"\b(?:by\s+|for\s+)?today\b", "", text, flags=re.I)

    clean_title = " ".join(text.split()).strip(" ,:-")
    return clean_title, due_date, priority


def parse_natural_action(prompt: str) -> ParsedAction | None:
    text = prompt.strip()
    if not text or text.startswith("/"):
        return None

    if LIST_TASKS_RE.match(text):
        return ParsedAction(kind="list_tasks")

    if DAILY_BRIEFING_RE.match(text):
        return ParsedAction(kind="daily_briefing")

    if LIST_HABITS_RE.match(text):
        return ParsedAction(kind="list_habits")

    chk_m = CHECKIN_HABIT_RE.match(text)
    if chk_m:
        raw_ref = chk_m.group(1).strip().rstrip(".!")
        if raw_ref.lstrip("#").isdigit():
            return ParsedAction(kind="checkin_habit", task_id=int(raw_ref.lstrip("#")))
        return ParsedAction(kind="checkin_habit", query=raw_ref)

    hab_m = ADD_HABIT_RE.match(text)
    if hab_m:
        freq = (hab_m.group(1) or "").lower().strip()
        raw_title = hab_m.group(2).strip().rstrip(".!")
        if not freq:
            if re.search(r"\bweekly\b", raw_title, re.I):
                freq = "weekly"
            else:
                freq = "daily"
        clean_title = re.sub(r"\b(daily|weekly|every\s+day)\b", "", raw_title, flags=re.I).strip(" ,:-")
        if clean_title:
            return ParsedAction(kind="add_habit", title=clean_title, frequency=freq)

    done_m = DONE_TASK_RE.match(text)
    if done_m:
        return ParsedAction(kind="complete_task", task_id=int(done_m.group(1)))

    add_m = ADD_TASK_RE.match(text) or REMIND_RE.match(text)
    if add_m:
        title, due_date, priority = _extract_due_and_priority(add_m.group(1))
        if title:
            return ParsedAction(
                kind="add_task",
                title=title,
                due_date=due_date,
                priority=priority,
            )

    rem_m = REMEMBER_RE.match(text)
    if rem_m:
        fact = rem_m.group(1).strip().rstrip(".")
        if fact:
            cat = "goal" if re.search(r"\b(goal|target|aim)\b", fact, re.I) else (
                "preference" if re.search(r"\b(prefer|like|love|hate|favorite)\b", fact, re.I) else "fact"
            )
            return ParsedAction(kind="remember", title=fact, category=cat)

    fgt_m = FORGET_RE.match(text)
    if fgt_m:
        q = fgt_m.group(1).strip().rstrip(".?")
        if q:
            return ParsedAction(kind="forget", query=q)

    return None
