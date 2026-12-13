"""Tests for the FastAPI SSE server and HTTP tool confirmation flow."""

import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from mini_harness.llm import MockLLM
from mini_harness.models import AgentDecision, ToolCall
from mini_harness.server import create_app


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_json = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:].strip()
            elif line.startswith("data: "):
                data_json = line[6:].strip()
        events.append((event_name, json.loads(data_json)))
    return events


def test_sessions_crud_and_workspace_validation(tmp_path: Path) -> None:
    app = create_app(
        default_workspace=tmp_path,
        db_path=tmp_path / "sessions.db",
        llm_factory=lambda: MockLLM([]),
    )
    client = TestClient(app)

    assert client.get("/api/health").json() == {"status": "ok"}

    bad = client.post(
        "/api/sessions", json={"workspace_root": str(tmp_path / "missing_dir")}
    )
    assert bad.status_code == 400

    created = client.post("/api/sessions", json={"workspace_root": str(tmp_path)})
    assert created.status_code == 200
    sid = created.json()["id"]

    listed = client.get("/api/sessions").json()
    assert len(listed) == 1
    assert listed[0]["id"] == sid

    detail = client.get(f"/api/sessions/{sid}").json()
    assert detail["session"]["workspace_root"] == str(tmp_path.resolve())
    assert detail["messages"] == []

    (tmp_path / "subdir").mkdir()
    fs_data = client.get("/api/fs", params={"path": str(tmp_path)}).json()
    assert fs_data["current"] == str(tmp_path.resolve())
    assert "subdir" in fs_data["dirs"]


def test_chat_sse_streams_steps_and_handles_http_confirm(tmp_path: Path) -> None:
    llm = MockLLM(
        [
            AgentDecision(
                thought="Write design spec",
                type="tool_call",
                tool_call=ToolCall(
                    name="write_file",
                    arguments={"path": "spec.md", "content": "# Design"},
                ),
            ),
            AgentDecision(
                thought="Finished writing",
                type="final_answer",
                final_answer="Saved spec.md.",
            ),
        ]
    )
    app = create_app(
        default_workspace=tmp_path,
        db_path=tmp_path / "sessions.db",
        llm_factory=lambda: llm,
    )
    client = TestClient(app)
    sid = client.post("/api/sessions", json={}).json()["id"]

    # Confirm in a background thread once the server pauses for write_file approval.
    def approve_when_ready() -> None:
        for _ in range(50):
            resp = client.post(f"/api/sessions/{sid}/confirm", json={"allow": True})
            if resp.status_code == 200:
                return
            time.sleep(0.02)

    threading.Thread(target=approve_when_ready, daemon=True).start()

    chat_resp = client.post(
        f"/api/sessions/{sid}/chat",
        json={"goal": "Write a design spec"},
    )
    assert chat_resp.status_code == 200
    events = _parse_sse(chat_resp.text)
    names = [name for name, _ in events]

    assert "confirm_required" in names
    assert "step" in names
    assert names[-1] == "done"
    assert events[-1][1]["final_answer"] == "Saved spec.md."
    assert (tmp_path / "spec.md").read_text(encoding="utf-8") == "# Design"
