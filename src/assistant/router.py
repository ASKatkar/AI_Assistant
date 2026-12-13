"""Intent and browse-decision router."""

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


def classify_intent(prompt: str, offline_mode: bool = False) -> RouteDecision:
    text = prompt.strip()
    if offline_mode:
        return RouteDecision(mode=RouteMode.LOCAL_ONLY, reason="Offline mode is enabled.")

    for pat in EXPLICIT_WEB_PATTERNS:
        if pat.search(text):
            return RouteDecision(
                mode=RouteMode.WEB_EXPLICIT,
                reason="User explicitly requested online or current live information.",
                suggested_query=text,
            )

    if any(pat.search(text) for pat in LOCAL_ONLY_PATTERNS):
        if any(pat.search(text) for pat in FRESHNESS_PATTERNS):
            return RouteDecision(
                mode=RouteMode.WEB_RECOMMENDED,
                reason="Prompt mixes local context with time-sensitive external info.",
                suggested_query=text,
            )
        return RouteDecision(mode=RouteMode.LOCAL_ONLY, reason="Purely local/personal request.")

    if any(pat.search(text) for pat in FRESHNESS_PATTERNS):
        return RouteDecision(
            mode=RouteMode.WEB_RECOMMENDED,
            reason="Prompt asks for time-sensitive or external factual data.",
            suggested_query=text,
        )

    return RouteDecision(mode=RouteMode.LOCAL_ONLY, reason="Defaulting to private local processing.")
