import json

from assistant.config import AssistantConfig, StorageConfig
from assistant.db import init_db
from assistant.engine import rewrite_search_query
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


def test_rag_parsers_rerank_and_query_rewrite(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()

    (notes / "dsa.py").write_text(
        "def binary_search(nums, target):\n    return -1\n",
        encoding="utf-8",
    )
    (notes / "experiments.ipynb").write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "markdown", "source": ["# Attention Study\n", "Transformer drawbacks include quadratic memory."]},
                    {"cell_type": "code", "source": ["loss = 0.12\n"]},
                ]
            }
        ),
        encoding="utf-8",
    )
    (notes / "metrics.csv").write_text("model,accuracy\nqwen,0.91\n", encoding="utf-8")

    cfg = AssistantConfig(
        base_dir=tmp_path,
        storage=StorageConfig(db_path="test.db", notes_dir="notes", allowed_roots=["notes"]),
    )
    conn = init_db(cfg.resolved_db_path)

    res = index_roots(conn, cfg, llm=None, use_embeddings=False)
    assert res["indexed"] == 3

    py_hits = hybrid_search(conn, "binary_search target", llm=None)
    assert py_hits[0]["heading"] == "Python: binary_search"
    assert "snippet" in py_hits[0]

    nb_hits = hybrid_search(conn, "Transformer drawbacks", llm=None)
    assert nb_hits[0]["heading"] == "Cell 1 (Markdown)"

    csv_hits = hybrid_search(conn, "accuracy qwen", llm=None)
    assert "CSV Rows" in csv_hits[0]["heading"]

    rewritten = rewrite_search_query(
        "what are its drawbacks?",
        [{"role": "user", "content": "Explain Transformer attention mechanism"}],
    )
    assert "Transformer" in rewritten
    assert "drawbacks" in rewritten
    conn.close()


def test_index_roots_uses_batch_embeddings(tmp_path):
    import numpy as np

    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "multi.md").write_text("# A\nFirst block.\n# B\nSecond block.\n", encoding="utf-8")

    cfg = AssistantConfig(
        base_dir=tmp_path,
        storage=StorageConfig(db_path="test.db", notes_dir="notes", allowed_roots=["notes"]),
    )
    conn = init_db(cfg.resolved_db_path)

    calls = []

    class FakeLLM:
        def embed_batch(self, texts, keep_alive=None, batch_size=32):
            calls.append(len(texts))
            return [np.ones(4, dtype=np.float32) * 0.5 for _ in texts]

        def embed(self, text):
            return np.ones(4, dtype=np.float32) * 0.5

    res = index_roots(conn, cfg, llm=FakeLLM(), use_embeddings=True)
    assert res["indexed"] == 1
    assert calls == [2]
    conn.close()
