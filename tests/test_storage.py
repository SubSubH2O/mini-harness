"""Tests for SQLite SessionStore persistence and audit logs."""

from pathlib import Path

import pytest

from mini_harness.agent import StepLog
from mini_harness.models import Message, TokenUsage
from mini_harness.storage import SessionStore


def test_session_store_create_save_load_and_audit(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.db"
    with SessionStore(db_path) as store:
        sid = store.create_session(tmp_path, model="openrouter/free")
        msgs = [
            Message(role="system", content="sys"),
            Message(role="user", content="Design a cache"),
            Message(role="assistant", content="Use Redis."),
        ]
        steps = [
            StepLog(
                step=1,
                thought="Answer directly",
                decision_type="final_answer",
                latency_ms=12.5,
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )
        ]
        store.save_turn(sid, msgs, steps)

        loaded = store.load_messages(sid)
        assert loaded == msgs

        summaries = store.list_sessions()
        assert len(summaries) == 1
        assert summaries[0].id == sid
        assert summaries[0].message_count == 3
        assert summaries[0].total_tokens == 15

        audit = store.get_audit_log(sid)
        assert len(audit) == 1
        assert audit[0]["decision_type"] == "final_answer"
        assert audit[0]["total_tokens"] == 15


def test_session_store_raises_on_missing_session(tmp_path: Path) -> None:
    with SessionStore(tmp_path / "sessions.db") as store:
        with pytest.raises(KeyError, match="Session not found"):
            store.load_messages("missing1")
