# Personal AI Assistant

Privacy-first, local-first personal AI assistant for Windows powered by **Ollama (`qwen2.5:3b`)**, **SQLite (`FTS5` + vectors)**, **FastAPI**, and an animated **6-Emotion Glass Orb UI** with offline **Spacebar voice input (`faster-whisper`)**.

## Features
- **100% Local LLM & Embeddings:** Runs locally via Ollama (`qwen2.5:3b` + `all-minilm`), with hard **Offline Lock** mode.
- **Explicit Memory & Cascade Forgetting:** Save facts/preferences (`remember`) and cleanly purge memories + linked document chunks (`forget`).
- **Hybrid Local RAG:** Incremental SHA-256 indexing for `.md`, `.txt`, `.pdf`, and `.docx` files inside `allowed_roots`.
- **Privacy-Sanitized Web Search:** Optional DuckDuckGo + `trafilatura` browsing that blocks private paths/emails/secrets and isolates untrusted web text with clickable citations.
- **Confirmation Gate & Audit Log:** Requires explicit confirmation before deleting files, tasks, or memories, and logs actions locally.
- **Orb UI + Offline Voice:** Minimal dark UI with 6 character states (`STANDBY`, `LISTENING`, `THINKING`, `SPEAKING`, `HELPFUL`, `CONFUSED`), streaming text answers, Stop button, and Push-to-Talk Spacebar voice.

## Setup (After Cloning)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Copy local config & starter templates (gitignored so your personal data stays private)
Copy-Item config.example.yaml config.yaml
Copy-Item .assistantignore.example .assistantignore
Copy-Item data\memory\profile.example.md data\memory\profile.md
Copy-Item data\notes\welcome.example.md data\notes\welcome.md

# Pull lightweight local models in Ollama
ollama pull qwen2.5:3b
ollama pull all-minilm

# Initialize DB and start the UI server
.\.venv\Scripts\python.exe -m assistant.main init
.\.venv\Scripts\python.exe -m assistant.main serve
```
Then open `http://127.0.0.1:8000` in your browser.

## Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
