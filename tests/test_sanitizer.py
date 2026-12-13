import pytest

from assistant.config import PrivacyConfig
from assistant.web import QueryPrivacyError, sanitize_query


def test_sanitize_allows_clean_query():
    cfg = PrivacyConfig()
    assert sanitize_query("  python   sqlite fts5 tutorial  ", cfg) == "python sqlite fts5 tutorial"


@pytest.mark.parametrize(
    "bad_query",
    [
        r"search C:\Users\demo_user\Documents\secret.txt",
        "email me at alice.dev@gmail.com about tax",
        "check account 123456789012 balance",
        "my api_key for weather",
        "   ",
    ],
)
def test_sanitize_blocks_sensitive_queries(bad_query: str):
    cfg = PrivacyConfig()
    with pytest.raises(QueryPrivacyError):
        sanitize_query(bad_query, cfg)
