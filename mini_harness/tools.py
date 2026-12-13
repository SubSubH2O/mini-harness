"""Workspace-sandboxed tools, safe command runner, and capacity calculator."""

import shlex
import subprocess
from pathlib import Path

SECONDS_PER_DAY = 86_400
MAX_READ_CHARS = 8_000
MAX_SEARCH_MATCHES = 50
ALLOWED_COMMANDS: frozenset[str] = frozenset({"ls", "pwd", "wc", "pytest"})


def resolve_workspace_path(workspace_root: Path, user_path: str) -> Path:
    """Resolve user_path and reject any traversal outside workspace_root."""
    root = workspace_root.resolve()
    target = (root / user_path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path '{user_path}' escapes workspace root")
    return target


def list_files(workspace_root: Path, path: str = ".") -> str:
    """List files and subdirectories inside a workspace directory."""
    target = resolve_workspace_path(workspace_root, path)
    if not target.exists():
        raise ValueError(f"Path not found: {path}")
    if not target.is_dir():
        raise ValueError(f"Not a directory: {path}")

    entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
    lines = [f"{entry.name}/" if entry.is_dir() else entry.name for entry in entries]
    return "\n".join(lines) if lines else "(empty directory)"


def read_file(
    workspace_root: Path, path: str, max_chars: int = MAX_READ_CHARS
) -> str:
    """Read a UTF-8 text file inside the workspace, truncating if too large."""
    target = resolve_workspace_path(workspace_root, path)
    if not target.exists():
        raise ValueError(f"File not found: {path}")
    if not target.is_file():
        raise ValueError(f"Not a file: {path}")

    content = target.read_text(encoding="utf-8")
    if len(content) <= max_chars:
        return content
    return f"{content[:max_chars]}\n\n... [truncated at {max_chars} chars]"


def search_text(workspace_root: Path, query: str, path: str = ".") -> str:
    """Case-insensitive substring search across text files in a workspace path."""
    if not query:
        raise ValueError("Search query must not be empty")

    root = workspace_root.resolve()
    target = resolve_workspace_path(workspace_root, path)
    if not target.exists():
        raise ValueError(f"Path not found: {path}")

    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    needle = query.lower()
    matches: list[str] = []

    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        rel_path = file_path.relative_to(root)
        for line_no, line in enumerate(text.splitlines(), start=1):
            if needle in line.lower():
                matches.append(f"{rel_path}:{line_no}: {line.strip()}")
                if len(matches) >= MAX_SEARCH_MATCHES:
                    matches.append(f"... [truncated at {MAX_SEARCH_MATCHES} matches]")
                    return "\n".join(matches)

    return "\n".join(matches) if matches else "No matches found."


def _format_bytes(num_bytes: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{value:.2f} PB"


def calculate_capacity(
    dau: int,
    requests_per_user_per_day: float,
    avg_payload_bytes: int,
    peak_multiplier: float = 2.0,
    retention_days: int = 365,
) -> str:
    """Compute exact QPS, storage, and bandwidth estimates for system design."""
    if dau <= 0 or requests_per_user_per_day <= 0 or avg_payload_bytes <= 0:
        raise ValueError("dau, requests_per_user_per_day, and avg_payload_bytes must be positive")
    if peak_multiplier < 1.0 or retention_days <= 0:
        raise ValueError("peak_multiplier must be >= 1.0 and retention_days must be positive")

    daily_requests = dau * requests_per_user_per_day
    avg_qps = daily_requests / SECONDS_PER_DAY
    peak_qps = avg_qps * peak_multiplier

    daily_storage = daily_requests * avg_payload_bytes
    total_storage = daily_storage * retention_days
    avg_bandwidth = avg_qps * avg_payload_bytes
    peak_bandwidth = peak_qps * avg_payload_bytes

    return "\n".join(
        [
            f"Daily requests: {daily_requests:,.0f}",
            f"Average QPS: {avg_qps:,.2f}",
            f"Peak QPS ({peak_multiplier}x): {peak_qps:,.2f}",
            f"Daily storage: {_format_bytes(daily_storage)}",
            f"Total storage ({retention_days} days): {_format_bytes(total_storage)}",
            f"Average bandwidth: {_format_bytes(avg_bandwidth)}/s",
            f"Peak bandwidth: {_format_bytes(peak_bandwidth)}/s",
        ]
    )


def write_file(workspace_root: Path, path: str, content: str) -> str:
    """Write UTF-8 text to a file inside the workspace."""
    target = resolve_workspace_path(workspace_root, path)
    if target.exists() and target.is_dir():
        raise ValueError(f"Cannot overwrite directory: {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {path}"


def edit_file(
    workspace_root: Path, path: str, target: str, replacement: str
) -> str:
    """Replace one exact text block inside an existing workspace file."""
    if not target:
        raise ValueError("Target text must not be empty")
    file_path = resolve_workspace_path(workspace_root, path)
    if not file_path.exists():
        raise ValueError(f"File not found: {path}")
    if not file_path.is_file():
        raise ValueError(f"Not a file: {path}")

    content = file_path.read_text(encoding="utf-8")
    matches = content.count(target)
    if matches == 0:
        raise ValueError(f"Target text not found in {path}")
    if matches > 1:
        raise ValueError(
            f"Target text matched {matches} times in {path}; include more context"
        )

    updated = content.replace(target, replacement, 1)
    file_path.write_text(updated, encoding="utf-8")
    return f"Edited {path} (replaced 1 occurrence)"


def run_safe_command(workspace_root: Path, command: str) -> str:
    """Run an explicitly allowlisted command inside the workspace without shell=True."""
    parts = shlex.split(command)
    if not parts:
        raise ValueError("Command must not be empty")

    executable = parts[0]
    if executable not in ALLOWED_COMMANDS:
        allowed = ", ".join(sorted(ALLOWED_COMMANDS))
        raise ValueError(
            f"Command '{executable}' is not allowlisted. Allowed: {allowed}"
        )

    proc = subprocess.run(
        parts,
        cwd=workspace_root.resolve(),
        capture_output=True,
        text=True,
        timeout=10,
        shell=False,
    )
    output = (proc.stdout + proc.stderr).strip()
    if len(output) > MAX_READ_CHARS:
        output = f"{output[:MAX_READ_CHARS]}\n\n... [truncated at {MAX_READ_CHARS} chars]"
    return f"Exit code: {proc.returncode}\n{output}" if output else f"Exit code: {proc.returncode}"
