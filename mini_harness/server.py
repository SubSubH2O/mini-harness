"""FastAPI backend with SSE streaming and HTTP human-in-the-loop tool approval."""

import argparse
import json
import queue
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mini_harness.agent import StepLog, run_agent
from mini_harness.config import DEFAULT_MODEL, LlmConfig
from mini_harness.context import compact_messages, estimate_tokens
from mini_harness.llm import LlmClient, OpenAILlmClient
from mini_harness.prompts import build_system_prompt
from mini_harness.storage import SessionStore, SessionSummary


class CreateSessionRequest(BaseModel):
    workspace_root: str | None = None


class ChatRequest(BaseModel):
    goal: str = Field(min_length=1)
    max_steps: int = Field(default=15, ge=1, le=50)
    max_context_tokens: int = Field(default=16000, ge=500)


class ConfirmRequest(BaseModel):
    allow: bool


def _default_llm_factory() -> LlmClient:
    cfg = LlmConfig.from_env()
    return OpenAILlmClient(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        model=cfg.model,
        native_tools=True,
    )


def _default_model_name() -> str:
    try:
        return LlmConfig.from_env().model
    except ValueError:
        return DEFAULT_MODEL


def create_app(
    default_workspace: Path | None = None,
    db_path: Path | None = None,
    llm_factory: Callable[[], LlmClient] | None = None,
    frontend_dist: Path | None = None,
) -> FastAPI:
    """Create the FastAPI application for mini-harness."""
    base_ws = (default_workspace or Path.cwd()).resolve()
    resolved_db = db_path or (base_ws / ".mini_harness" / "sessions.db")
    make_llm = llm_factory or _default_llm_factory
    dist_dir = (
        frontend_dist
        if frontend_dist is not None
        else Path(__file__).resolve().parent.parent / "frontend" / "dist"
    )

    app = FastAPI(title="mini-harness API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    pending_confirms: dict[str, dict[str, Any]] = {}
    confirm_lock = threading.Lock()

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/fs")
    def list_directories(path: str | None = None) -> dict[str, Any]:
        target = Path(path).expanduser().resolve() if path else base_ws
        if not target.exists() or not target.is_dir():
            raise HTTPException(
                status_code=400, detail=f"Directory not found: {target}"
            )
        dirs = sorted(
            p.name
            for p in target.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        parent = str(target.parent) if target.parent != target else None
        return {"current": str(target), "parent": parent, "dirs": dirs}

    @app.get("/api/sessions", response_model=list[SessionSummary])
    def list_sessions() -> list[SessionSummary]:
        with SessionStore(resolved_db) as store:
            return store.list_sessions()

    @app.post("/api/sessions", response_model=SessionSummary)
    def create_session(body: CreateSessionRequest) -> SessionSummary:
        raw_ws = body.workspace_root.strip() if body.workspace_root else ""
        ws = Path(raw_ws).expanduser().resolve() if raw_ws else base_ws
        if not ws.exists() or not ws.is_dir():
            raise HTTPException(
                status_code=400, detail=f"Workspace directory not found: {ws}"
            )
        with SessionStore(resolved_db) as store:
            sid = store.create_session(ws, model=_default_model_name())
            return store.get_session(sid)

    @app.get("/api/sessions/{session_id}")
    def get_session_detail(session_id: str) -> dict[str, Any]:
        with SessionStore(resolved_db) as store:
            try:
                summary = store.get_session(session_id)
                messages = store.load_messages(session_id)
                audit = store.get_audit_log(session_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "session": summary.model_dump(),
            "messages": [m.model_dump() for m in messages],
            "audit_log": audit,
        }

    @app.post("/api/sessions/{session_id}/confirm")
    def confirm_tool(session_id: str, body: ConfirmRequest) -> dict[str, Any]:
        with confirm_lock:
            pending = pending_confirms.get(session_id)
        if pending is None:
            raise HTTPException(
                status_code=404, detail=f"No pending confirmation for {session_id}"
            )
        pending["allow"] = body.allow
        pending["event"].set()
        return {"ok": True, "allow": body.allow}

    @app.post("/api/sessions/{session_id}/compact")
    def compact_session(session_id: str) -> dict[str, Any]:
        with SessionStore(resolved_db) as store:
            try:
                history = store.load_messages(session_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            before = estimate_tokens(history)
            compacted = compact_messages(
                history, max_tokens=8000, trigger_ratio=0.01
            )
            after = estimate_tokens(compacted)
            store.save_turn(session_id, compacted, [])
        return {
            "before_tokens": before,
            "after_tokens": after,
            "messages": [m.model_dump() for m in compacted],
        }

    @app.post("/api/sessions/{session_id}/chat")
    def chat(session_id: str, body: ChatRequest) -> StreamingResponse:
        with SessionStore(resolved_db) as store:
            try:
                summary = store.get_session(session_id)
                history = store.load_messages(session_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

        ws = Path(summary.workspace_root)
        events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def on_step(step_log: StepLog) -> None:
            events.put(("step", step_log.model_dump()))

        def on_tool_start(tool_name: str, arguments: dict[str, Any]) -> None:
            events.put(
                ("tool_start", {"tool_name": tool_name, "arguments": arguments})
            )

        def confirm(tool_name: str, arguments: dict[str, Any]) -> bool:
            ev = threading.Event()
            state: dict[str, Any] = {"event": ev, "allow": False}
            with confirm_lock:
                pending_confirms[session_id] = state
            events.put(
                ("confirm_required", {"tool_name": tool_name, "arguments": arguments})
            )
            ev.wait(timeout=300)
            with confirm_lock:
                pending_confirms.pop(session_id, None)
            return bool(state["allow"])

        def worker() -> None:
            try:
                llm = make_llm()
                result = run_agent(
                    goal=body.goal,
                    llm=llm,
                    workspace_root=ws,
                    max_steps=body.max_steps,
                    system_prompt=build_system_prompt(native_tools=True),
                    on_step=on_step,
                    on_tool_start=on_tool_start,
                    confirm=confirm,
                    history=history or None,
                    max_context_tokens=body.max_context_tokens,
                )
                with SessionStore(resolved_db) as store:
                    store.save_turn(session_id, result.messages, result.steps)
                events.put(
                    (
                        "done",
                        {
                            "final_answer": result.final_answer,
                            "stopped_reason": result.stopped_reason,
                            "total_tokens": result.total_tokens,
                            "messages": [m.model_dump() for m in result.messages],
                        },
                    )
                )
            except Exception as exc:
                events.put(("error", {"message": str(exc)}))
            finally:
                events.put(None)

        threading.Thread(target=worker, daemon=True).start()

        def stream_events():
            while True:
                item = events.get()
                if item is None:
                    break
                event_name, payload = item
                yield f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"

        return StreamingResponse(stream_events(), media_type="text/event-stream")

    if dist_dir.is_dir() and (dist_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run mini-harness FastAPI UI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    args = parser.parse_args()

    app = create_app(default_workspace=args.workspace)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
