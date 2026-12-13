"""Incremental local document indexer and hybrid (FTS5 + cosine) search."""

from __future__ import annotations

import fnmatch
import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np

from assistant.config import AssistantConfig, PathSandbox
from assistant.db import log_audit
from assistant.llm import OllamaClient, OllamaUnavailableError


SUPPORTED_EXTENSIONS = frozenset({".md", ".txt", ".pdf", ".docx"})


def _load_ignore_patterns(ignore_file: Path) -> list[str]:
    if not ignore_file.exists():
        return []
    return [
        line.strip().replace("\\", "/")
        for line in ignore_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _is_ignored(path: Path, base_dir: Path, patterns: list[str]) -> bool:
    norm_abs = str(path.resolve()).replace("\\", "/")
    try:
        norm_rel = str(path.resolve().relative_to(base_dir.resolve())).replace("\\", "/")
    except ValueError:
        norm_rel = norm_abs

    for pat in patterns:
        clean_pat = pat.rstrip("/")
        if (
            fnmatch.fnmatch(norm_abs, pat)
            or fnmatch.fnmatch(norm_rel, pat)
            or fnmatch.fnmatch(path.name, pat)
            or clean_pat in norm_rel.split("/")
            or norm_abs == clean_pat
        ):
            return True
    return False


def _extract_text(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    if ext in {".md", ".txt"}:
        return file_path.read_text(encoding="utf-8", errors="replace")
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if ext == ".docx":
        from docx import Document

        doc = Document(str(file_path))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return ""


def chunk_text(text: str, chunk_size: int = 1600, overlap: int = 200) -> list[tuple[str, str]]:
    """Split text by Markdown headings first, then overlapping character windows."""
    if not text.strip():
        return []

    sections: list[tuple[str, str]] = []
    current_heading = "Document"
    buffer: list[str] = []

    for line in text.splitlines():
        if re.match(r"^#{1,3}\s+", line):
            if buffer:
                sections.append((current_heading, "\n".join(buffer).strip()))
                buffer = []
            current_heading = line.lstrip("#").strip()
        else:
            buffer.append(line)
    if buffer:
        sections.append((current_heading, "\n".join(buffer).strip()))

    chunks: list[tuple[str, str]] = []
    step = max(200, chunk_size - overlap)
    for heading, sec_text in sections:
        if not sec_text:
            continue
        if len(sec_text) <= chunk_size:
            chunks.append((heading, sec_text))
            continue
        start = 0
        while start < len(sec_text):
            piece = sec_text[start : start + chunk_size].strip()
            if piece:
                chunks.append((heading, piece))
            if start + chunk_size >= len(sec_text):
                break
            start += step
    return chunks


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index_roots(
    conn: sqlite3.Connection,
    config: AssistantConfig,
    llm: OllamaClient | None = None,
    roots: Iterable[Path] | None = None,
    use_embeddings: bool = True,
) -> dict:
    """Incrementally index supported files inside allowed_roots."""
    sandbox = PathSandbox(config.resolved_allowed_roots)
    target_roots = list(roots) if roots is not None else config.resolved_allowed_roots
    ignore_patterns = _load_ignore_patterns(config.resolved_ignore_file)

    indexed = 0
    skipped = 0
    removed = 0
    errors: list[str] = []
    seen_paths: set[str] = set()
    embeddings_available = use_embeddings and llm is not None

    for root in target_roots:
        if not root.exists():
            continue
        for file_path in root.rglob("*"):
            if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if _is_ignored(file_path, config.base_dir, ignore_patterns):
                continue
            try:
                safe_path = sandbox.validate(file_path)
            except PermissionError:
                continue

            path_str = str(safe_path)
            seen_paths.add(path_str)

            try:
                raw_bytes = safe_path.read_bytes()
                digest = _sha256_bytes(raw_bytes)
                existing = conn.execute(
                    "SELECT id, sha256 FROM documents WHERE file_path = ?", (path_str,)
                ).fetchone()
                if existing and existing["sha256"] == digest:
                    skipped += 1
                    continue

                text = _extract_text(safe_path)
                pieces = chunk_text(text)

                if existing:
                    doc_id = existing["id"]
                    conn.execute(
                        "UPDATE documents SET sha256 = ?, title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (digest, safe_path.stem, doc_id),
                    )
                    conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
                else:
                    cur = conn.execute(
                        "INSERT INTO documents (file_path, sha256, title) VALUES (?, ?, ?)",
                        (path_str, digest, safe_path.stem),
                    )
                    doc_id = int(cur.lastrowid)

                for idx, (heading, content) in enumerate(pieces):
                    emb_blob = None
                    if embeddings_available and llm is not None:
                        try:
                            vec = llm.embed(content, keep_alive="0")
                            emb_blob = vec.astype(np.float32).tobytes()
                        except OllamaUnavailableError:
                            embeddings_available = False
                    conn.execute(
                        "INSERT INTO chunks (document_id, chunk_index, heading, content, embedding) VALUES (?, ?, ?, ?, ?)",
                        (doc_id, idx, heading, content, emb_blob),
                    )
                indexed += 1
            except Exception as exc:
                errors.append(f"{path_str}: {exc}")

    # Remove documents that no longer exist on disk or were added to ignore list
    existing_docs = conn.execute("SELECT id, file_path FROM documents").fetchall()
    for doc in existing_docs:
        if doc["file_path"] not in seen_paths:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc["id"],))
            removed += 1

    conn.commit()
    log_audit(
        conn,
        "documents_index",
        f"indexed={indexed}, skipped={skipped}, removed={removed}, errors={len(errors)}",
    )
    return {"indexed": indexed, "skipped": skipped, "removed": removed, "errors": errors}


STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "explain", "for", "from", "how", "i", "in", "is", "it",
    "me", "my", "of", "on", "or", "should", "tell", "that", "the", "this",
    "to", "what", "when", "where", "which", "who", "why", "with", "would",
})


def _fts_query_string(query: str) -> str:
    tokens = [
        tok
        for tok in re.findall(r"[A-Za-z0-9_]+", query)
        if len(tok) > 1 and tok.lower() not in STOPWORDS
    ]
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens[:12])


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    llm: OllamaClient | None = None,
    top_k: int = 5,
) -> list[dict]:
    """Combine FTS5 keyword matches and vector cosine similarity using RRF."""
    scores: dict[int, float] = {}
    records: dict[int, dict] = {}
    rrf_k = 60.0

    # 1. Keyword search (FTS5)
    fts_expr = _fts_query_string(query)
    if fts_expr:
        try:
            fts_rows = conn.execute(
                """
                SELECT c.id, c.heading, c.content, d.file_path, d.title
                FROM chunks_fts f
                JOIN chunks c ON c.id = f.rowid
                JOIN documents d ON d.id = c.document_id
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts)
                LIMIT 10
                """,
                (fts_expr,),
            ).fetchall()
            for rank, row in enumerate(fts_rows):
                cid = int(row["id"])
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
                records[cid] = dict(row)
        except sqlite3.OperationalError:
            pass

    # 2. Vector similarity search (when Ollama embeddings are available)
    if llm is not None:
        try:
            q_vec = llm.embed(query)
            vec_rows = conn.execute(
                """
                SELECT c.id, c.heading, c.content, c.embedding, d.file_path, d.title
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.embedding IS NOT NULL
                """
            ).fetchall()
            scored_vecs: list[tuple[float, dict]] = []
            for row in vec_rows:
                vec = np.frombuffer(row["embedding"], dtype=np.float32)
                if vec.shape == q_vec.shape:
                    sim = float(np.dot(q_vec, vec))
                    if sim >= 0.32:
                        scored_vecs.append(
                            (sim, {k: row[k] for k in ("id", "heading", "content", "file_path", "title")})
                        )
            scored_vecs.sort(key=lambda item: item[0], reverse=True)
            for rank, (_, rec) in enumerate(scored_vecs[:10]):
                cid = int(rec["id"])
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
                records[cid] = rec
        except OllamaUnavailableError:
            pass

    ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:top_k]
    results = []
    for cid in ranked_ids:
        rec = records[cid]
        rec["score"] = round(scores[cid], 4)
        results.append(rec)
    return results


def list_documents(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT d.id, d.file_path, d.title, d.updated_at, COUNT(c.id) AS chunk_count
        FROM documents d
        LEFT JOIN chunks c ON c.document_id = d.id
        GROUP BY d.id
        ORDER BY d.updated_at DESC
        """
    ).fetchall()
    return [dict(r) for r in rows]
