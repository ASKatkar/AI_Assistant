from assistant.config import AssistantConfig, StorageConfig
from assistant.db import init_db
from assistant.indexer import hybrid_search, index_roots
from assistant.memory import forget, list_memories, remember


def test_forget_cascades_memories_chunks_fts_and_ignore(tmp_path):
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    doc_path = notes_dir / "insurance_2025.md"
    doc_path.write_text("# Health Insurance\nPolicy number alpha-9988 coverage details.", encoding="utf-8")

    ignore_file = tmp_path / ".assistantignore"
    cfg = AssistantConfig(
        base_dir=tmp_path,
        storage=StorageConfig(
            db_path="assistant.db",
            notes_dir="notes",
            ignore_file=".assistantignore",
            allowed_roots=["notes"],
        ),
    )
    conn = init_db(cfg.resolved_db_path)

    idx_res = index_roots(conn, cfg, llm=None, use_embeddings=False)
    assert idx_res["indexed"] == 1
    assert len(hybrid_search(conn, "coverage", llm=None)) == 1

    remember(conn, "Policy alpha-9988 renews in May", category="fact", source_ref=str(doc_path.resolve()))
    assert len(list_memories(conn, query="alpha-9988")) == 1

    res = forget(conn, query="insurance_2025", source_ref=str(doc_path.resolve()), ignore_file=ignore_file)
    assert res["deleted_documents"] == 1
    assert res["deleted_memories"] >= 1
    assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 0
    assert list_memories(conn, query="alpha-9988") == []
    assert "insurance_2025.md" in ignore_file.read_text(encoding="utf-8")

    # Re-indexing should ignore the forgotten file
    idx_res_after = index_roots(conn, cfg, llm=None, use_embeddings=False)
    assert idx_res_after["indexed"] == 0
    conn.close()
