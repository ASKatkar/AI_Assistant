from datetime import date, timedelta
import yaml
from fastapi.testclient import TestClient

from assistant.actions import parse_natural_action
from assistant.api import create_app
from assistant.db import cleanup_expired_web_cache
from assistant.engine import AssistantEngine


def _make_cfg(tmp_path):
    notes = tmp_path / "data" / "notes"
    memory = tmp_path / "data" / "memory"
    notes.mkdir(parents=True)
    memory.mkdir(parents=True)
    (memory / "profile.md").write_text("- Name: AK\n", encoding="utf-8")
    (notes / "dl.md").write_text("# CNN\nConvolutional neural networks use filters.\n", encoding="utf-8")

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "storage": {
                    "db_path": "data/assistant.db",
                    "profile_path": "data/memory/profile.md",
                    "notes_dir": "data/notes",
                    "ignore_file": ".assistantignore",
                    "allowed_roots": ["data/notes", "data/memory"],
                },
                "privacy": {"offline_mode": True},
            }
        ),
        encoding="utf-8",
    )
    return cfg_path


def test_fastpath_router_and_response_cache_invalidation(tmp_path):
    cfg_path = _make_cfg(tmp_path)
    engine = AssistantEngine(config_path=cfg_path)
    try:
        engine.index_documents(use_embeddings=False)

        # Smalltalk and unrelated coding skip RAG
        prep_hi = engine.prepare_context("thanks")
        assert prep_hi["sources"]["rag_used"] is False

        prep_code = engine.prepare_context("explain quicksort in python")
        assert prep_code["sources"]["rag_used"] is False

        # Lexical/title match triggers RAG
        prep_dl = engine.prepare_context("what are CNN filters?")
        assert prep_dl["sources"]["rag_used"] is True
        assert len(prep_dl["sources"]["local_evidence"]) == 1

        # Response cache hits on repeat, invalidates on context mutation
        llm_calls = []

        def fake_chat(messages):
            llm_calls.append(len(messages))
            return "Quicksort divides and conquers."

        engine.llm.chat = fake_chat

        r1 = engine.chat("explain quicksort in python")
        assert r1["sources"]["cached"] is False
        assert len(llm_calls) == 1

        r2 = engine.chat("explain quicksort in python")
        assert r2["sources"]["cached"] is True
        assert r2["reply"] == "Quicksort divides and conquers."
        assert len(llm_calls) == 1

        # Mutating memory bumps context_version & clears cache
        engine.add_memory("Prefer concise Python examples")
        r3 = engine.chat("explain quicksort in python")
        assert r3["sources"]["cached"] is False
        assert len(llm_calls) == 2
    finally:
        engine.close()


def test_natural_language_actions_and_safe_forget(tmp_path):
    parsed = parse_natural_action("add a task to practice binary trees tomorrow urgent")
    assert parsed is not None
    assert parsed.kind == "add_task"
    assert parsed.title == "practice binary trees"
    assert parsed.priority == 1
    assert parsed.due_date == (date.today() + timedelta(days=1)).isoformat()

    cfg_path = _make_cfg(tmp_path)
    engine = AssistantEngine(config_path=cfg_path)
    try:
        res_add = engine.chat("add task solve DP sheet tomorrow")
        assert "Added task **#1**" in res_add["reply"]

        res_list = engine.chat("show my open tasks")
        assert "solve DP sheet" in res_list["reply"]

        res_done = engine.chat("mark task 1 done")
        assert "Marked task **#1** as done" in res_done["reply"]

        res_rem = engine.chat("remember that I prefer PyTorch over TensorFlow")
        assert "Saved to memory" in res_rem["reply"]
        assert len(engine.get_memories(query="PyTorch")) == 1

        # Forget must require confirmation and NOT delete yet
        res_fgt = engine.chat("forget PyTorch")
        assert res_fgt["pending_action"] is not None
        assert len(engine.get_memories(query="PyTorch")) == 1

        engine.confirm_action(res_fgt["pending_action"]["id"])
        assert engine.get_memories(query="PyTorch") == []
    finally:
        engine.close()


def test_doctor_endpoint_and_web_cache_cleanup(tmp_path):
    cfg_path = _make_cfg(tmp_path)
    app = create_app(config_path=cfg_path)
    with TestClient(app) as client:
        conn = app.state.engine.conn
        conn.execute(
            "INSERT INTO web_cache (query, url, title, extracted_text, fetched_at) VALUES (?, ?, ?, ?, ?)",
            ("old", "https://example.com", "Old", "stale", "2020-01-01 00:00:00"),
        )
        conn.commit()
        cleaned = cleanup_expired_web_cache(conn, ttl_hours=24)
        assert cleaned == 1

        doc_resp = client.get("/api/doctor")
        assert doc_resp.status_code == 200
        body = doc_resp.json()
        assert body["db"]["integrity"] == "ok"
        assert body["db"]["context_version"] >= 1
        assert len(body["allowed_roots"]) == 2
