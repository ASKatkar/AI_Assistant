"""Incremental local document indexer, 2-stage hybrid RAG, and live file watcher."""

from __future__ import annotations

import csv
import fnmatch
import hashlib
import io
import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from assistant.config import AssistantConfig, PathSandbox
from assistant.db import bump_context_version, log_audit
from assistant.llm import OllamaClient, OllamaUnavailableError


SUPPORTED_EXTENSIONS = frozenset({".md", ".txt", ".pdf", ".docx", ".py", ".ipynb", ".json", ".csv"})

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did",
    "do", "does", "explain", "for", "from", "how", "i", "in", "is", "it",
    "me", "my", "of", "on", "or", "should", "tell", "that", "the", "this",
    "to", "what", "when", "where", "which", "who", "why", "with", "would",
})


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


def _split_markdown_sections(text: str, default_heading: str = "Document") -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_heading = default_heading
    buffer: list[str] = []

    for line in text.splitlines():
        if re.match(r"^#{1,3}\s+", line):
            if buffer:
                content = "\n".join(buffer).strip()
                if content:
                    sections.append((current_heading, content))
                buffer = []
            current_heading = line.lstrip("#").strip() or default_heading
        else:
            buffer.append(line)

    if buffer:
        content = "\n".join(buffer).strip()
        if content:
            sections.append((current_heading, content))
    return sections


def _extract_python_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_heading = "Module"
    buffer: list[str] = []

    for line in text.splitlines():
        match = re.match(r"^(async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
        if match:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_heading, body))
                buffer = []
            current_heading = f"Python: {match.group(2)}"
        buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_heading, body))
    return sections


def _extract_notebook_sections(text: str) -> list[tuple[str, str]]:
    try:
        nb = json.loads(text)
    except json.JSONDecodeError:
        return [("Notebook", text.strip())] if text.strip() else []

    sections: list[tuple[str, str]] = []
    for idx, cell in enumerate(nb.get("cells", []), start=1):
        ctype = cell.get("cell_type", "code")
        if ctype not in {"markdown", "code"}:
            continue
        source = cell.get("source", "")
        cell_text = "".join(source) if isinstance(source, list) else str(source)
        cell_text = cell_text.strip()
        if cell_text:
            sections.append((f"Cell {idx} ({ctype.title()})", cell_text))
    return sections


def _extract_csv_sections(text: str, max_rows_per_section: int = 20) -> list[tuple[str, str]]:
    reader = list(csv.reader(io.StringIO(text)))
    if not reader:
        return []
    header = reader[0]
    header_line = ", ".join(header)
    rows = reader[1:]
    if not rows:
        return [("CSV Header", header_line)]

    sections: list[tuple[str, str]] = []
    for start in range(0, len(rows), max_rows_per_section):
        batch = rows[start : start + max_rows_per_section]
        formatted = "\n".join(", ".join(row) for row in batch)
        end = start + len(batch)
        sections.append((f"CSV Rows {start + 1}-{end}", f"Columns: {header_line}\n{formatted}"))
    return sections


def extract_sections(file_path: Path) -> list[tuple[str, str]]:
    """Extract location-tagged sections from supported document/code formats."""
    ext = file_path.suffix.lower()
    if ext in {".md", ".txt"}:
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return _split_markdown_sections(text, default_heading="Document")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        sections: list[tuple[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                sections.append((f"Page {idx}", page_text))
        return sections

    if ext == ".docx":
        from docx import Document

        doc = Document(str(file_path))
        sections = []
        current_heading = "Document"
        buffer: list[str] = []
        for para in doc.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if style_name.startswith("heading"):
                if buffer:
                    sections.append((current_heading, "\n\n".join(buffer)))
                    buffer = []
                current_heading = txt
            else:
                buffer.append(txt)
        if buffer:
            sections.append((current_heading, "\n\n".join(buffer)))
        return sections

    if ext == ".py":
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return _extract_python_sections(text)

    if ext == ".ipynb":
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return _extract_notebook_sections(text)

    if ext == ".json":
        text = file_path.read_text(encoding="utf-8", errors="replace")
        try:
            pretty = json.dumps(json.loads(text), indent=2)
        except json.JSONDecodeError:
            pretty = text
        return [("JSON", pretty.strip())] if pretty.strip() else []

    if ext == ".csv":
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return _extract_csv_sections(text)

    return []


def _split_long_block(block: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a long section on paragraph/line boundaries before character fallback."""
    if len(block) <= chunk_size:
        return [block.strip()] if block.strip() else []

    units = [u.strip() for u in re.split(r"\n{2,}|\n", block) if u.strip()]
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        if len(unit) > chunk_size:
            if current:
                pieces.append("\n".join(current))
                current = []
                current_len = 0
            step = max(200, chunk_size - overlap)
            start = 0
            while start < len(unit):
                sub = unit[start : start + chunk_size].strip()
                if sub:
                    pieces.append(sub)
                if start + chunk_size >= len(unit):
                    break
                start += step
            continue

        added_len = len(unit) + (1 if current else 0)
        if current and current_len + added_len > chunk_size:
            joined = "\n".join(current)
            pieces.append(joined)
            # Carry trailing overlap text into next chunk for continuity
            tail = joined[-overlap:].strip() if overlap > 0 else ""
            if tail and len(tail) + len(unit) + 1 <= chunk_size:
                current = [tail, unit]
                current_len = len(tail) + 1 + len(unit)
            else:
                current = [unit]
                current_len = len(unit)
        else:
            current.append(unit)
            current_len += added_len

    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_sections(
    sections: list[tuple[str, str]],
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    for heading, sec_text in sections:
        if not sec_text.strip():
            continue
        for piece in _split_long_block(sec_text.strip(), chunk_size=chunk_size, overlap=overlap):
            chunks.append((heading, piece))
    return chunks


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[tuple[str, str]]:
    """Split raw Markdown/plain text by headings and paragraph-aware chunks."""
    if not text.strip():
        return []
    return chunk_sections(_split_markdown_sections(text), chunk_size=chunk_size, overlap=overlap)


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

                sections = extract_sections(safe_path)
                pieces = chunk_sections(
                    sections,
                    chunk_size=config.rag.chunk_size,
                    overlap=config.rag.chunk_overlap,
                )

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

                embeddings: list[np.ndarray] | None = None
                if embeddings_available and llm is not None and pieces:
                    try:
                        embeddings = llm.embed_batch(
                            [content for _, content in pieces],
                            keep_alive="30s",
                            batch_size=32,
                        )
                    except OllamaUnavailableError:
                        embeddings_available = False

                for idx, (heading, content) in enumerate(pieces):
                    emb_blob = (
                        embeddings[idx].astype(np.float32).tobytes()
                        if embeddings is not None and idx < len(embeddings)
                        else None
                    )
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
    if indexed > 0 or removed > 0:
        bump_context_version(conn)
    log_audit(
        conn,
        "documents_index",
        f"indexed={indexed}, skipped={skipped}, removed={removed}, errors={len(errors)}",
    )
    return {"indexed": indexed, "skipped": skipped, "removed": removed, "errors": errors}


def _query_terms(query: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[A-Za-z0-9_]+", query)
        if len(tok) > 1 and tok.lower() not in STOPWORDS
    ]


def _fts_query_string(query: str) -> str:
    tokens = _query_terms(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens[:12])


def has_lexical_or_title_match(conn: sqlite3.Connection, query: str) -> bool:
    """Fast (<1ms) SQLite check to see if indexed docs share any query terms or title words."""
    terms = [t.lower() for t in _query_terms(query)]
    if not terms:
        return False

    titles = conn.execute("SELECT LOWER(COALESCE(title, '')) AS title FROM documents").fetchall()
    for row in titles:
        title = row["title"]
        if any(t in title for t in terms):
            return True

    fts_expr = _fts_query_string(query)
    if not fts_expr:
        return False
    try:
        hit = conn.execute(
            "SELECT 1 FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT 1",
            (fts_expr,),
        ).fetchone()
        return hit is not None
    except sqlite3.OperationalError:
        return False


def _make_snippet(content: str, max_chars: int = 240) -> str:
    compact = " ".join(content.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _rerank_candidates(
    query: str,
    candidates: dict[int, dict],
    rrf_scores: dict[int, float],
    vec_sims: dict[int, float],
    top_k: int,
) -> list[dict]:
    """Stage-2 precision reranker combining RRF, semantic similarity, and lexical match."""
    terms = [t.lower() for t in _query_terms(query)]
    clean_phrase = " ".join(terms)
    ranked: list[tuple[float, dict]] = []

    for cid, rec in candidates.items():
        haystack = f"{rec.get('title', '')} {rec.get('heading', '')} {rec['content']}".lower()
        kw_hits = sum(1 for t in terms if t in haystack)
        kw_ratio = (kw_hits / len(terms)) if terms else 0.0
        phrase_bonus = 0.22 if (len(terms) >= 2 and clean_phrase in haystack) else 0.0
        cos_sim = vec_sims.get(cid, 0.0)
        rrf = rrf_scores.get(cid, 0.0)

        final_score = (rrf * 20.0) + (0.55 * cos_sim) + (0.35 * kw_ratio) + phrase_bonus
        item = dict(rec)
        item["score"] = round(final_score, 4)
        item["snippet"] = _make_snippet(rec["content"])
        ranked.append((final_score, item))

    ranked.sort(key=lambda pair: pair[0], reverse=True)
    selected: list[dict] = []
    seen_sections: set[tuple[str, str]] = set()
    for _, item in ranked:
        sec_key = (item["file_path"], item.get("heading", ""))
        if sec_key in seen_sections:
            continue
        seen_sections.add(sec_key)
        selected.append(item)
        if len(selected) >= top_k:
            break
    return selected


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    llm: OllamaClient | None = None,
    top_k: int = 3,
    recall_k: int = 15,
    min_cosine_sim: float = 0.34,
) -> list[dict]:
    """2-stage RAG: recall via FTS5 + vectors (RRF), then precision rerank to top_k."""
    rrf_scores: dict[int, float] = {}
    vec_sims: dict[int, float] = {}
    records: dict[int, dict] = {}
    rrf_k = 60.0

    # Stage 1A: Keyword search (FTS5)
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
                LIMIT ?
                """,
                (fts_expr, recall_k),
            ).fetchall()
            for rank, row in enumerate(fts_rows):
                cid = int(row["id"])
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
                records[cid] = dict(row)
        except sqlite3.OperationalError:
            pass

    # Stage 1B: Vectorized similarity search (fetches full text only for top recall_k)
    if llm is not None:
        try:
            q_vec = llm.embed(query)
            vec_rows = conn.execute(
                "SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL"
            ).fetchall()
            valid_ids: list[int] = []
            valid_vecs: list[np.ndarray] = []
            for row in vec_rows:
                vec = np.frombuffer(row["embedding"], dtype=np.float32)
                if vec.shape == q_vec.shape:
                    valid_ids.append(int(row["id"]))
                    valid_vecs.append(vec)

            if valid_vecs:
                matrix = np.vstack(valid_vecs)
                sims = matrix @ q_vec
                top_indices = np.argsort(sims)[::-1][:recall_k]
                matched: list[tuple[int, float]] = [
                    (valid_ids[i], float(sims[i]))
                    for i in top_indices
                    if float(sims[i]) >= min_cosine_sim
                ]
                if matched:
                    placeholders = ",".join("?" for _ in matched)
                    meta_rows = conn.execute(
                        f"""
                        SELECT c.id, c.heading, c.content, d.file_path, d.title
                        FROM chunks c
                        JOIN documents d ON d.id = c.document_id
                        WHERE c.id IN ({placeholders})
                        """,
                        [cid for cid, _ in matched],
                    ).fetchall()
                    by_id = {int(r["id"]): dict(r) for r in meta_rows}
                    for rank, (cid, sim) in enumerate(matched):
                        if cid in by_id:
                            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
                            vec_sims[cid] = sim
                            records[cid] = by_id[cid]
        except OllamaUnavailableError:
            pass

    if not records:
        return []

    return _rerank_candidates(query, records, rrf_scores, vec_sims, top_k=top_k)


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


class NotesWatcher:
    """Debounced watchdog observer that triggers re-indexing on allowed_roots changes."""

    def __init__(
        self,
        roots: Iterable[Path],
        on_change: Callable[[], object],
        debounce_seconds: float = 1.2,
    ) -> None:
        self.roots = [r.resolve() for r in roots if r.exists()]
        self.on_change = on_change
        self.debounce_seconds = debounce_seconds
        self._observer = None
        self._timer: threading.Timer | None = None
        self._lock = threading.Lock()

    def _schedule(self, path_str: str) -> None:
        if Path(path_str).suffix.lower() not in SUPPORTED_EXTENSIONS:
            return
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self.debounce_seconds, self._run_callback)
            self._timer.daemon = True
            self._timer.start()

    def _run_callback(self) -> None:
        try:
            self.on_change()
        except Exception:
            pass

    def start(self) -> None:
        if not self.roots:
            return
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer
        except ImportError:
            return

        watcher = self

        class _Handler(FileSystemEventHandler):
            def on_any_event(self, event) -> None:
                if event.is_directory:
                    return
                watcher._schedule(getattr(event, "dest_path", None) or event.src_path)

        observer = Observer()
        handler = _Handler()
        for root in self.roots:
            observer.schedule(handler, str(root), recursive=True)
        observer.daemon = True
        observer.start()
        self._observer = observer

    def stop(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=2.0)
            self._observer = None
