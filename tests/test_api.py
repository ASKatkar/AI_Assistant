import yaml
from fastapi.testclient import TestClient

from assistant.api import create_app


def test_fastapi_endpoints_flow(tmp_path):
    notes = tmp_path / "data" / "notes"
    memory = tmp_path / "data" / "memory"
    notes.mkdir(parents=True)
    memory.mkdir(parents=True)
    (memory / "profile.md").write_text("# Profile\nRole: Developer\n", encoding="utf-8")
    (notes / "plan.md").write_text("# Plan\nBuild local backend first.\n", encoding="utf-8")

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

    app = create_app(config_path=cfg_path)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["offline_mode"] is True

        idx = client.post("/api/documents/index?use_embeddings=false")
        assert idx.status_code == 200
        assert idx.json()["indexed"] == 2

        mem = client.post("/api/memories", json={"content": "Prefer concise code", "category": "preference"})
        assert mem.status_code == 200
        mem_id = mem.json()["id"]

        task = client.post("/api/tasks", json={"title": "Design UI", "priority": 1})
        assert task.status_code == 200
        task_id = task.json()["id"]

        # Forget requires confirmation unless confirm=true
        pending = client.post("/api/memories/forget", json={"memory_id": mem_id}).json()
        assert pending["status"] == "confirmation_required"
        action_id = pending["pending_action"]["id"]

        confirmed = client.post(f"/api/actions/{action_id}/confirm").json()
        assert confirmed["status"] == "confirmed"
        assert client.get("/api/memories").json()["memories"] == []

        # Task delete also requires confirmation
        del_task = client.delete(f"/api/tasks/{task_id}").json()
        assert del_task["status"] == "confirmation_required"

        audit = client.get("/api/audit?limit=10").json()["events"]
        assert len(audit) >= 3

        ui_page = client.get("/")
        assert ui_page.status_code == 200
        assert "orb-face" in ui_page.text
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        # Voice endpoint test with mocked offline transcriber
        app.state.engine.voice.transcribe_bytes = lambda _raw, suffix=".webm": "hello from spacebar"
        voice_resp = client.post(
            "/api/voice/transcribe",
            files={"audio": ("test.webm", b"fake-webm-bytes", "audio/webm")},
        )
        assert voice_resp.status_code == 200
        assert voice_resp.json()["text"] == "hello from spacebar"

        # Document upload endpoint + local_evidence RAG output
        up_ok = client.post(
            "/api/documents/upload?use_embeddings=false",
            files={"file": ("ml_notes.py", b"def gradient_descent():\n    return 'converged'\n", "text/plain")},
        )
        assert up_ok.status_code == 200
        assert up_ok.json()["filename"] == "ml_notes.py"

        up_bad = client.post(
            "/api/documents/upload?use_embeddings=false",
            files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
        )
        assert up_bad.status_code == 400

        prep = app.state.engine.prepare_context("How does gradient_descent work?")
        assert any(ev["filename"] == "ml_notes.py" for ev in prep["sources"]["local_evidence"])
