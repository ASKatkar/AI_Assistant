"""Intent, fast-path chat routing, and browse-decision router."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class RouteMode(str, Enum):
    LOCAL_ONLY = "local_only"
    WEB_RECOMMENDED = "web_recommended"
    WEB_EXPLICIT = "web_explicit"


@dataclass(frozen=True)
class RouteDecision:
    mode: RouteMode
    reason: str
    suggested_query: str | None = None
    is_greeting: bool = False
    is_smalltalk: bool = False
    explicit_local_docs: bool = False


GREETING_RE = re.compile(
    r"^(hi+|hey+|hello+|yo|sup|good\s+(morning|afternoon|evening)|how\s+are\s+you)\b[!?. ]*$",
    re.I,
)

SMALLTALK_RE = re.compile(
    r"^(thanks|thank\s+you|thx|ok+|okay|cool|nice|great|awesome|got\s+it|bye|goodbye|who\s+are\s+you|what\s+is\s+your\s+name)\b[!?. ]*$",
    re.I,
)

EXPLICIT_WEB_PATTERNS = (
    re.compile(r"\b(search online|search the web|look up online|google|browse)\b", re.I),
    re.compile(r"\b(latest news|current price|weather in|weather today)\b", re.I),
)

FRESHNESS_PATTERNS = (
    re.compile(r"\b(today|yesterday|this week|current|latest|newest|price|stock|weather|law|regulation|release notes|schedule)\b", re.I),
    re.compile(r"\b202[6-9]\b"),
)

LOCAL_ONLY_PATTERNS = (
    re.compile(r"\b(my notes|my files|my tasks|my goals|my project|my profile|remember|forget)\b", re.I),
)

EXPLICIT_DOC_RE = re.compile(
    r"\b(my\s+(notes?|files?|pdf|pdfs|docs?|documents?|code|notebook|csv)|from\s+my|uploaded|in\s+the\s+pdf|in\s+my\s+notes)\b",
    re.I,
)


def classify_intent(prompt: str, offline_mode: bool = False) -> RouteDecision:
    text = prompt.strip()
    is_greeting = bool(GREETING_RE.match(text))
    is_smalltalk = bool(SMALLTALK_RE.match(text))
    explicit_local_docs = bool(EXPLICIT_DOC_RE.search(text))

    if offline_mode:
        return RouteDecision(
            mode=RouteMode.LOCAL_ONLY,
            reason="Offline mode is enabled.",
            is_greeting=is_greeting,
            is_smalltalk=is_smalltalk,
            explicit_local_docs=explicit_local_docs,
        )

    for pat in EXPLICIT_WEB_PATTERNS:
        if pat.search(text):
            return RouteDecision(
                mode=RouteMode.WEB_EXPLICIT,
                reason="User explicitly requested online or current live information.",
                suggested_query=text,
                is_greeting=is_greeting,
                is_smalltalk=is_smalltalk,
                explicit_local_docs=explicit_local_docs,
            )

    if any(pat.search(text) for pat in LOCAL_ONLY_PATTERNS):
        if any(pat.search(text) for pat in FRESHNESS_PATTERNS):
            return RouteDecision(
                mode=RouteMode.WEB_RECOMMENDED,
                reason="Prompt mixes local context with time-sensitive external info.",
                suggested_query=text,
                is_greeting=is_greeting,
                is_smalltalk=is_smalltalk,
                explicit_local_docs=explicit_local_docs,
            )
        return RouteDecision(
            mode=RouteMode.LOCAL_ONLY,
            reason="Purely local/personal request.",
            is_greeting=is_greeting,
            is_smalltalk=is_smalltalk,
            explicit_local_docs=explicit_local_docs,
        )

    if any(pat.search(text) for pat in FRESHNESS_PATTERNS):
        return RouteDecision(
            mode=RouteMode.WEB_RECOMMENDED,
            reason="Prompt asks for time-sensitive or external factual data.",
            suggested_query=text,
            is_greeting=is_greeting,
            is_smalltalk=is_smalltalk,
            explicit_local_docs=explicit_local_docs,
        )

    return RouteDecision(
        mode=RouteMode.LOCAL_ONLY,
        reason="Defaulting to private local processing.",
        is_greeting=is_greeting,
        is_smalltalk=is_smalltalk,
        explicit_local_docs=explicit_local_docs,
    )
