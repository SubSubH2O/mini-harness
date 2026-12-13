"""Tests for workspace chunking, BM25, embedding cosine similarity, and RRF."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from mini_harness.rag import (
    Chunk,
    OpenAIEmbedder,
    chunk_text,
    format_retrieved_chunks,
    index_workspace,
    retrieve_chunks,
)


def test_chunk_text_respects_line_size_and_overlap() -> None:
    content = "\n".join(f"line {i}" for i in range(1, 11))
    chunks = chunk_text("doc.md", content, chunk_lines=6, overlap_lines=2)

    assert len(chunks) == 2
    assert (chunks[0].start_line, chunks[0].end_line) == (1, 6)
    assert (chunks[1].start_line, chunks[1].end_line) == (5, 10)
    assert "line 5" in chunks[0].text
    assert "line 5" in chunks[1].text


def test_index_workspace_skips_hidden_dirs_and_rejects_escape(tmp_path: Path) -> None:
    (tmp_path / "arch.md").write_text("Token bucket rate limiter\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret git config", encoding="utf-8")

    chunks = index_workspace(tmp_path)
    assert len(chunks) == 1
    assert chunks[0].path == "arch.md"

    with pytest.raises(ValueError, match="escapes workspace"):
        index_workspace(tmp_path, path="../outside")


def test_retrieve_chunks_bm25_ranks_exact_matches() -> None:
    chunks = [
        Chunk(path="a.md", start_line=1, end_line=2, text="Postgres primary replica setup"),
        Chunk(path="b.md", start_line=1, end_line=2, text="HttpLlmClient retry and backoff logic"),
        Chunk(path="c.md", start_line=1, end_line=2, text="Redis cache eviction policy"),
    ]
    results = retrieve_chunks("HttpLlmClient backoff", chunks, top_k=2)
    assert len(results) == 1
    assert results[0][0].path == "b.md"


class _FakeEmbedder:
    """Deterministic embedder mapping concepts to 2D vectors [rate_limit, storage]."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if "throttle" in lower or "rate limit" in lower or "token bucket" in lower:
                vectors.append([0.95, 0.05])
            elif "postgres" in lower or "storage" in lower:
                vectors.append([0.05, 0.95])
            else:
                vectors.append([0.1, 0.1])
        return vectors


def test_retrieve_chunks_hybrid_rrf_finds_semantic_match() -> None:
    chunks = [
        Chunk(path="db.md", start_line=1, end_line=3, text="Postgres storage partitioning"),
        Chunk(path="api.md", start_line=1, end_line=3, text="Token bucket algorithm for API"),
    ]
    # Query uses "rate limit" while api.md says "Token bucket" — no exact word overlap!
    results = retrieve_chunks("rate limit", chunks, top_k=1, embedder=_FakeEmbedder())
    assert len(results) == 1
    assert results[0][0].path == "api.md"

    formatted = format_retrieved_chunks(results)
    assert "[api.md:1-3]" in formatted
    assert "Token bucket" in formatted


def test_openai_embedder_orders_by_index() -> None:
    fake_client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=lambda **_kw: SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.2, 0.8]),
                    SimpleNamespace(index=0, embedding=[0.9, 0.1]),
                ]
            )
        )
    )
    embedder = OpenAIEmbedder(
        base_url="https://example.com/v1",
        api_key="test-key",
        client=fake_client,
    )
    assert embedder.embed(["first", "second"]) == [[0.9, 0.1], [0.2, 0.8]]
