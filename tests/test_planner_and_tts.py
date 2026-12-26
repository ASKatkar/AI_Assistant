from datetime import date, timedelta
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from assistant.api import create_app
from assistant.config import VoiceConfig
from assistant.db import init_db
from assistant.engine import AssistantEngine
from assistant.planner import add_habit, checkin_habit, daily_briefing, export_calendar_ics
from assistant.tools import add_task
from assistant.voice import LocalVoiceSynthesizer, VoiceUnavailableError, clean_text_for_speech


def _make_cfg(tmp_path):
    notes = tmp_path / "data" / "notes"
    memory = tmp_path / "data" / "memory"
    notes.mkdir(parents=True)
    memory.mkdir(parents=True)
    (memory / "profile.md").write_text("- Name: AK\n", encoding="utf-8")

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


def test_habits_streaks_briefing_and_ics_export(tmp_path):
    conn = init_db(tmp_path / "planner.db")
    today = date(2026, 12, 26)

    hid = add_habit(conn, "DSA Practice", frequency="daily")
    checkin_habit(conn, habit_id=hid, on_date=today - timedelta(days=2))
    checkin_habit(conn, habit_id=hid, on_date=today - timedelta(days=1))
    updated = checkin_habit(conn, habit_id=hid, on_date=today)
    assert updated["streak"] == 3
    assert updated["done_today"] is True

    add_task(conn, "Review ML Notes", priority=1, due_date=today.isoformat())
    add_task(conn, "Overdue item", priority=2, due_date=(today - timedelta(days=1)).isoformat())

    brief = daily_briefing(conn, today=today)
    assert "Review ML Notes" in brief["markdown"]
    assert "Overdue item" in brief["markdown"]
    assert "DSA Practice" in brief["markdown"]

    ics = export_calendar_ics(conn, include_habits=True, today=today)
    assert "BEGIN:VCALENDAR" in ics
    assert "SUMMARY:Review ML Notes" in ics
    assert "SUMMARY:Habit: DSA Practice" in ics
    assert "RRULE:FREQ=DAILY" in ics
    assert "END:VCALENDAR" in ics
    conn.close()


def test_nl_planner_habits_and_api_endpoints(tmp_path):
    cfg_path = _make_cfg(tmp_path)
    app = create_app(config_path=cfg_path)
    with TestClient(app) as client:
        engine: AssistantEngine = app.state.engine

        # NL habit add, check-in, list, and daily briefing
        r_add = engine.chat("add daily habit practice DSA")
        assert "Added **daily** habit" in r_add["reply"]

        r_chk = engine.chat("did habit practice DSA")
        assert "current streak: **1**" in r_chk["reply"]

        r_list = engine.chat("show my habits")
        assert "practice DSA" in r_list["reply"]

        r_plan = engine.chat("what's my plan today?")
        assert "Daily Plan" in r_plan["reply"]
        assert "practice DSA" in r_plan["reply"]

        # REST planner, habits, and .ics endpoints
        h_resp = client.post("/api/habits", json={"title": "Read AI Paper", "frequency": "weekly"})
        assert h_resp.status_code == 200
        hid = h_resp.json()["id"]

        chk_resp = client.post(f"/api/habits/{hid}/checkin")
        assert chk_resp.status_code == 200
        assert chk_resp.json()["streak"] == 1

        plan_resp = client.get("/api/planner/today")
        assert plan_resp.status_code == 200
        assert len(plan_resp.json()["habits"]) == 2

        ics_resp = client.get("/api/tasks/export.ics")
        assert ics_resp.status_code == 200
        assert "text/calendar" in ics_resp.headers["content-type"]
        assert "Habit: Read AI Paper" in ics_resp.text

        # Habit deletion requires Tier-3 confirmation
        del_resp = client.delete(f"/api/habits/{hid}").json()
        assert del_resp["status"] == "confirmation_required"
        client.post(f"/api/actions/{del_resp['pending_action']['id']}/confirm")
        assert len(client.get("/api/habits").json()["habits"]) == 1

        # /api/voice/speak with mocked synthesizer
        app.state.engine.tts.synthesize_wav_bytes = lambda text: b"RIFFfakewav"
        spk = client.post("/api/voice/speak", json={"text": "Hello AK"})
        assert spk.status_code == 200
        assert spk.headers["content-type"] == "audio/wav"
        assert spk.content.startswith(b"RIFF")


def test_clean_text_and_piper_voice_synthesis(tmp_path):
    cleaned = clean_text_for_speech("### Heading\nCheck **PyTorch** [docs](https://pytorch.org) ```print(1)```")
    assert "PyTorch" in cleaned
    assert "https://" not in cleaned
    assert "**" not in cleaned

    missing_synth = LocalVoiceSynthesizer(VoiceConfig(tts_voice="missing_voice"), tmp_path)
    assert missing_synth.is_ready() is False

    # Verify real Piper synthesis if en_US-lessac-medium is present in project data/voices
    real_voices = Path(__file__).resolve().parent.parent / "data" / "voices"
    if (real_voices / "en_US-lessac-medium.onnx").is_file():
        real_synth = LocalVoiceSynthesizer(VoiceConfig(), real_voices)
        assert real_synth.is_ready() is True
        wav_bytes = real_synth.synthesize_wav_bytes("Hey AK, your local neural voice is ready.")
        assert wav_bytes[:4] == b"RIFF"
        assert len(wav_bytes) > 1000
    else:
        try:
            missing_synth.synthesize_wav_bytes("hello")
            assert False, "Expected VoiceUnavailableError"
        except VoiceUnavailableError:
            pass
