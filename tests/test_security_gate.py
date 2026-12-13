import pytest

from assistant.config import PathSandbox
from assistant.db import init_db, list_audit_logs
from assistant.tools import (
    ConfirmationRequiredError,
    execute_tier3_action,
    read_local_file,
    request_confirmation,
    write_local_note,
)


def test_sandbox_blocks_outside_and_system_paths(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    sandbox = PathSandbox([notes])

    with pytest.raises(PermissionError):
        sandbox.validate(tmp_path / "outside.txt")

    with pytest.raises(PermissionError):
        sandbox.validate(r"C:\Windows\System32\drivers\etc\hosts")

    with pytest.raises(PermissionError):
        sandbox.validate(r"C:\Users\demo_user\AppData\Roaming\secret.txt")


def test_tier3_delete_requires_pending_confirmation(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    sandbox = PathSandbox([notes])
    conn = init_db(tmp_path / "test.db")

    target = write_local_note(conn, sandbox, notes / "draft.md", "hello")
    assert "hello" in read_local_file(conn, sandbox, target)

    with pytest.raises(ConfirmationRequiredError):
        execute_tier3_action(conn, sandbox, action_id=None)

    pending = request_confirmation(
        conn,
        action_type="delete_file",
        summary=f"Delete {target}",
        payload={"path": str(target)},
    )
    assert target.exists()

    done = execute_tier3_action(conn, sandbox, action_id=pending["id"])
    assert done["status"] == "confirmed"
    assert not target.exists()

    logs = list_audit_logs(conn, limit=5)
    assert any(ev["event_type"] == "tool_confirm_executed" for ev in logs)
    conn.close()
