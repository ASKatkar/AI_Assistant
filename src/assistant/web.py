"""Privacy-sanitized internet search and untrusted content caching."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timedelta, timezone

import httpx

from assistant.config import PrivacyConfig
from assistant.db import log_audit


class OfflineModeError(RuntimeError):
    """Raised when outbound search is attempted while offline_mode is enabled."""


class QueryPrivacyError(ValueError):
    """Raised when a search query contains sensitive local or personal patterns."""


WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s]+")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
LONG_DIGITS_RE = re.compile(r"\b\d{9,19}\b")


def sanitize_query(query: str, privacy: PrivacyConfig) -> str:
    """Validate and clean outbound search queries so private info never leaks."""
    clean = " ".join(query.strip().split())
    if not clean:
        raise QueryPrivacyError("Search query cannot be empty.")

    if WINDOWS_PATH_RE.search(clean):
        raise QueryPrivacyError("Blocked outbound search containing a local file path.")
    if EMAIL_RE.search(clean):
        raise QueryPrivacyError("Blocked outbound search containing an email address.")
    if LONG_DIGITS_RE.search(clean):
        raise QueryPrivacyError("Blocked outbound search containing long numeric identifiers.")

    lowered = clean.lower()
    for pat in privacy.blocked_patterns:
        if pat.lower() in lowered:
            raise QueryPrivacyError(f"Blocked outbound search matching protected pattern: {pat!r}")

    return clean


def _extract_page_text(url: str, max_chars: int) -> str:
    try:
        with httpx.Client(timeout=5.0, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": "PersonalAI-LocalAssistant/0.1"})
            resp.raise_for_status()
            html = resp.text
    except Exception:
        return ""

    try:
        import trafilatura

        extracted = trafilatura.extract(html) or ""
        return extracted.strip()[:max_chars]
    except Exception:
        return ""


def search_web(
    conn: sqlite3.Connection,
    query: str,
    privacy: PrivacyConfig,
) -> list[dict]:
    """Run sanitized DuckDuckGo search, fetch top pages, and cache as untrusted data."""
    if privacy.offline_mode:
        raise OfflineModeError("Offline mode is active; outbound web search is disabled.")

    safe_query = sanitize_query(query, privacy)

    # Check fresh cache first
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=privacy.web_cache_ttl_hours)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    cached = conn.execute(
        """
        SELECT query, url, title, extracted_text, fetched_at
        FROM web_cache
        WHERE query = ? AND fetched_at >= ?
        ORDER BY id DESC LIMIT ?
        """,
        (safe_query, cutoff, privacy.max_web_results),
    ).fetchall()
    if cached:
        return [{**dict(r), "trusted": False, "cached": True} for r in cached]

    from ddgs import DDGS

    raw_results = list(DDGS().text(safe_query, max_results=privacy.max_web_results))
    results: list[dict] = []

    for item in raw_results:
        url = item.get("href") or item.get("url") or ""
        title = item.get("title") or url
        snippet = item.get("body") or item.get("snippet") or ""
        if not url:
            continue

        extracted = _extract_page_text(url, privacy.max_web_chars_per_page)
        content = extracted if extracted else snippet[: privacy.max_web_chars_per_page]

        conn.execute(
            "INSERT INTO web_cache (query, url, title, extracted_text) VALUES (?, ?, ?, ?)",
            (safe_query, url, title, content),
        )
        results.append(
            {
                "query": safe_query,
                "url": url,
                "title": title,
                "extracted_text": content,
                "trusted": False,
                "cached": False,
            }
        )

    conn.commit()
    log_audit(conn, "web_search", f"query={safe_query!r} results={len(results)}", approved=True)
    return results
