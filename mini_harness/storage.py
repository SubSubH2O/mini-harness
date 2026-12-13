"""SQLite session persistence and step/token audit trail."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mini_harness.agent import StepLog
from mini_harness.models import Message


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionSummary(BaseModel):
    """Metadata summary for a persisted CLI session."""

    id: str
    title: str = "New conversation"
    workspace_root: str
    model: str
    created_at: str
    updated_at: str
    message_count: int
    total_tokens: int


def _extract_title(raw_messages: list[dict[str, Any]]) -> str:
    for msg in raw_messages:
        if msg.get("role") == "user":
            text = " ".join(str(msg.get("content", "")).split())
            if text:
                return text[:42] + ("..." if len(text) > 42 else "")
    return "New conversation"


class SessionStore:
    """SQLite-backed store for conversation history and step/token audit logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                workspace_root TEXT NOT NULL,
                model TEXT NOT NULL,
                messages_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS step_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                decision_type TEXT NOT NULL,
                tool_name TEXT,
                error TEXT,
                latency_ms REAL NOT NULL,
                total_tokens INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );
            """
        )
        self._conn.commit()

    def create_session(self, workspace_root: Path, model: str) -> str:
        session_id = uuid.uuid4().hex[:8]
        now = _utc_now()
        self._conn.execute(
            """
            INSERT INTO sessions (id, workspace_root, model, messages_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, str(workspace_root.resolve()), model, "[]", now, now),
        )
        self._conn.commit()
        return session_id

    def save_turn(
        self,
        session_id: str,
        messages: list[Message],
        steps: list[StepLog],
    ) -> None:
        now = _utc_now()
        payload = json.dumps([m.model_dump() for m in messages])
        cur = self._conn.execute(
            "UPDATE sessions SET messages_json = ?, updated_at = ? WHERE id = ?",
            (payload, now, session_id),
        )
        if cur.rowcount == 0:
            raise KeyError(f"Session not found: {session_id}")

        for s in steps:
            tokens = s.usage.total_tokens if s.usage else 0
            self._conn.execute(
                """
                INSERT INTO step_logs
                    (session_id, step, decision_type, tool_name, error, latency_ms, total_tokens, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    s.step,
                    s.decision_type,
                    s.tool_name,
                    s.error,
                    s.latency_ms,
                    tokens,
                    now,
                ),
            )
        self._conn.commit()

    def load_messages(self, session_id: str) -> list[Message]:
        row = self._conn.execute(
            "SELECT messages_json FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Session not found: {session_id}")
        raw = json.loads(row["messages_json"])
        return [Message.model_validate(item) for item in raw]

    def get_session(self, session_id: str) -> SessionSummary:
        row = self._conn.execute(
            """
            SELECT
                s.id,
                s.workspace_root,
                s.model,
                s.messages_json,
                s.created_at,
                s.updated_at,
                COALESCE(SUM(l.total_tokens), 0) AS total_tokens
            FROM sessions s
            LEFT JOIN step_logs l ON l.session_id = s.id
            WHERE s.id = ?
            GROUP BY s.id
            """,
            (session_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Session not found: {session_id}")
        raw_msgs = json.loads(row["messages_json"])
        return SessionSummary(
            id=row["id"],
            title=_extract_title(raw_msgs),
            workspace_root=row["workspace_root"],
            model=row["model"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=len(raw_msgs),
            total_tokens=row["total_tokens"],
        )

    def list_sessions(self, limit: int = 20) -> list[SessionSummary]:
        rows = self._conn.execute(
            """
            SELECT
                s.id,
                s.workspace_root,
                s.model,
                s.messages_json,
                s.created_at,
                s.updated_at,
                COALESCE(SUM(l.total_tokens), 0) AS total_tokens
            FROM sessions s
            LEFT JOIN step_logs l ON l.session_id = s.id
            GROUP BY s.id
            ORDER BY s.updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        summaries: list[SessionSummary] = []
        for row in rows:
            raw_msgs = json.loads(row["messages_json"])
            summaries.append(
                SessionSummary(
                    id=row["id"],
                    title=_extract_title(raw_msgs),
                    workspace_root=row["workspace_root"],
                    model=row["model"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                    message_count=len(raw_msgs),
                    total_tokens=row["total_tokens"],
                )
            )
        return summaries

    def get_audit_log(self, session_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT step, decision_type, tool_name, error, latency_ms, total_tokens, created_at
            FROM step_logs
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SessionStore":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
