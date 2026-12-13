from assistant.config import AssistantConfig, StorageConfig
from assistant.db import init_db
from assistant.indexer import hybrid_search, index_roots
from assistant.tools import add_task, list_tasks, update_task_status


def test_incremental_indexing_and_tasks(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    note_file = notes / "roadmap.md"
    note_file.write_text("# Goals\nBuild FastAPI backend with SQLite FTS5.", encoding="utf-8")

    cfg = AssistantConfig(
        base_dir=tmp_path,
        storage=StorageConfig(
            db_path="test.db",
            notes_dir="notes",
            allowed_roots=["notes"],
        ),
    )
    conn = init_db(cfg.resolved_db_path)

    first = index_roots(conn, cfg, llm=None, use_embeddings=False)
    assert first["indexed"] == 1
    assert first["skipped"] == 0

    second = index_roots(conn, cfg, llm=None, use_embeddings=False)
    assert second["indexed"] == 0
    assert second["skipped"] == 1

    hits = hybrid_search(conn, "FastAPI SQLite", llm=None)
    assert len(hits) == 1
    assert "Goals" == hits[0]["heading"]

    # Stopwords like "what" / "is" should not match unrelated notes
    unrelated = hybrid_search(conn, "what is html", llm=None)
    assert unrelated == []

    tid = add_task(conn, "Write unit tests", project="PersonalAI", priority=1, due_date="2026-12-15")
    assert len(list_tasks(conn, status="todo")) == 1
    assert update_task_status(conn, tid, "done")
    assert len(list_tasks(conn, status="done")) == 1
    conn.close()
