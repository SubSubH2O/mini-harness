"""Tests for workspace-sandboxed tools and capacity math."""

from pathlib import Path

import pytest

from mini_harness.tools import (
    calculate_capacity,
    edit_file,
    list_files,
    read_file,
    resolve_workspace_path,
    run_safe_command,
    search_text,
    write_file,
)


def test_resolve_workspace_path_blocks_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes workspace root"):
        resolve_workspace_path(tmp_path, "../outside.txt")


def test_resolve_workspace_path_blocks_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = tmp_path / "escape_link"
    link.symlink_to(outside)

    try:
        with pytest.raises(ValueError, match="escapes workspace root"):
            resolve_workspace_path(tmp_path, "escape_link")
    finally:
        outside.unlink(missing_ok=True)


def test_list_files_sorts_dirs_first(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "a_dir").mkdir()

    result = list_files(tmp_path)
    assert result == "a_dir/\nb.txt"


def test_read_file_and_truncation(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("abcdefghij", encoding="utf-8")

    assert read_file(tmp_path, "note.txt") == "abcdefghij"
    truncated = read_file(tmp_path, "note.txt", max_chars=4)
    assert truncated.startswith("abcd")
    assert "truncated at 4 chars" in truncated


def test_search_text_finds_matches_and_skips_binary(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def handle_request():\n    pass\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\xff\xfe\x00\x01")

    result = search_text(tmp_path, "HANDLE_REQUEST")
    assert result == "app.py:1: def handle_request():"


def test_calculate_capacity_exact_numbers() -> None:
    result = calculate_capacity(
        dau=86_400,
        requests_per_user_per_day=10,
        avg_payload_bytes=1024,
        peak_multiplier=2.0,
        retention_days=1,
    )
    assert "Daily requests: 864,000" in result
    assert "Average QPS: 10.00" in result
    assert "Peak QPS (2.0x): 20.00" in result
    assert "Average bandwidth: 10.00 KB/s" in result
    assert "Peak bandwidth: 20.00 KB/s" in result


def test_write_file_creates_inside_workspace_and_blocks_escape(tmp_path: Path) -> None:
    msg = write_file(tmp_path, "docs/spec.md", "# Spec\n")
    assert "Wrote 7 chars" in msg
    assert (tmp_path / "docs/spec.md").read_text(encoding="utf-8") == "# Spec\n"

    with pytest.raises(ValueError, match="escapes workspace root"):
        write_file(tmp_path, "../outside.md", "nope")


def test_run_safe_command_allowlist(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hi", encoding="utf-8")
    out = run_safe_command(tmp_path, "ls")
    assert "Exit code: 0" in out
    assert "hello.txt" in out

    with pytest.raises(ValueError, match="not allowlisted"):
        run_safe_command(tmp_path, "rm -rf /")


def test_edit_file_replaces_unique_target(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    msg = edit_file(tmp_path, "app.py", "y = 2", "y = 42")
    assert "replaced 1 occurrence" in msg
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "x = 1\ny = 42\n"


def test_edit_file_rejects_missing_or_ambiguous_target(tmp_path: Path) -> None:
    (tmp_path / "dup.py").write_text("a = 1\na = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="not found"):
        edit_file(tmp_path, "dup.py", "b = 2", "b = 3")

    with pytest.raises(ValueError, match="matched 2 times"):
        edit_file(tmp_path, "dup.py", "a = 1", "a = 2")
