"""Hybrid RAG: workspace chunking, BM25, embedding cosine similarity, and RRF."""

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

from openai import OpenAI
from pydantic import BaseModel

from mini_harness.tools import resolve_workspace_path

_IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}
)


class Chunk(BaseModel):
    """A line-bounded text chunk from a workspace file."""

    path: str
    start_line: int
    end_line: int
    text: str


class Embedder(Protocol):
    """Minimal interface for turning text batches into embedding vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string."""
        ...


class OpenAIEmbedder:
    """OpenAI-compatible embeddings adapter."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "text-embedding-3-small",
        timeout: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self._client = (
            client
            if client is not None
            else OpenAI(base_url=base_url.rstrip("/"), api_key=api_key, timeout=timeout)
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(model=self.model, input=texts)
        ordered = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]


def chunk_text(
    path: str,
    content: str,
    chunk_lines: int = 45,
    overlap_lines: int = 8,
) -> list[Chunk]:
    """Split file content into overlapping line-bounded chunks."""
    if chunk_lines <= 0:
        raise ValueError("chunk_lines must be positive")
    if overlap_lines < 0 or overlap_lines >= chunk_lines:
        raise ValueError("overlap_lines must be in [0, chunk_lines)")

    lines = content.splitlines()
    if not lines:
        return []

    step = chunk_lines - overlap_lines
    chunks: list[Chunk] = []
    for start_idx in range(0, len(lines), step):
        end_idx = min(start_idx + chunk_lines, len(lines))
        chunks.append(
            Chunk(
                path=path,
                start_line=start_idx + 1,
                end_line=end_idx,
                text="\n".join(lines[start_idx:end_idx]),
            )
        )
        if end_idx == len(lines):
            break
    return chunks


def _is_ignored(rel_path: Path) -> bool:
    return any(part in _IGNORED_DIRS or part.startswith(".") for part in rel_path.parts[:-1])


def index_workspace(
    workspace_root: Path,
    path: str = ".",
    chunk_lines: int = 45,
    overlap_lines: int = 8,
) -> list[Chunk]:
    """Walk a sandboxed workspace path and chunk all UTF-8 text files."""
    root = workspace_root.resolve()
    target = resolve_workspace_path(workspace_root, path)
    if not target.exists():
        raise ValueError(f"Path not found: {path}")

    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    chunks: list[Chunk] = []
    for file_path in files:
        rel_path = file_path.relative_to(root)
        if _is_ignored(rel_path):
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        chunks.extend(chunk_text(str(rel_path), text, chunk_lines, overlap_lines))
    return chunks


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _bm25_scores(
    query: str,
    chunks: list[Chunk],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    query_terms = _tokenize(query)
    if not query_terms or not chunks:
        return [0.0] * len(chunks)

    docs = [_tokenize(c.text) for c in chunks]
    avg_len = sum(len(d) for d in docs) / len(docs) or 1.0
    doc_freqs = Counter(term for doc in docs for term in set(doc))
    num_docs = len(docs)

    scores: list[float] = []
    for doc in docs:
        tf_map = Counter(doc)
        doc_len = len(doc)
        score = 0.0
        for term in query_terms:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs[term]
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
            score += idf * (tf * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _positive_ranks(scores: list[float]) -> dict[int, int]:
    ordered = sorted(
        (idx for idx, score in enumerate(scores) if score > 0.0),
        key=lambda idx: scores[idx],
        reverse=True,
    )
    return {idx: rank for rank, idx in enumerate(ordered, start=1)}


def retrieve_chunks(
    query: str,
    chunks: list[Chunk],
    top_k: int = 5,
    embedder: Embedder | None = None,
    chunk_embeddings: list[list[float]] | None = None,
) -> list[tuple[Chunk, float]]:
    """Rank chunks via BM25, or hybrid BM25 + embeddings fused with RRF."""
    if not query.strip():
        raise ValueError("Query must not be empty")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not chunks:
        return []

    bm25 = _bm25_scores(query, chunks)
    if embedder is None:
        ranked = [
            (chunks[idx], score)
            for idx, score in sorted(
                enumerate(bm25), key=lambda item: item[1], reverse=True
            )
            if score > 0.0
        ]
        return ranked[:top_k]

    vectors = chunk_embeddings if chunk_embeddings is not None else embedder.embed([c.text for c in chunks])
    query_vec = embedder.embed([query])[0]
    cosine = [_cosine_similarity(query_vec, vec) for vec in vectors]

    bm25_ranks = _positive_ranks(bm25)
    cosine_ranks = _positive_ranks(cosine)
    rrf_k = 60
    fused = [
        (
            chunks[idx],
            (1.0 / (rrf_k + bm25_ranks[idx]) if idx in bm25_ranks else 0.0)
            + (1.0 / (rrf_k + cosine_ranks[idx]) if idx in cosine_ranks else 0.0),
        )
        for idx in range(len(chunks))
    ]
    fused.sort(key=lambda item: item[1], reverse=True)
    return fused[:top_k]


def format_retrieved_chunks(results: list[tuple[Chunk, float]]) -> str:
    """Format retrieved chunks with file:line citations for the agent."""
    if not results:
        return "No relevant chunks found."
    sections = [
        f"[{chunk.path}:{chunk.start_line}-{chunk.end_line}] (score={score:.4f})\n{chunk.text}"
        for chunk, score in results
    ]
    return "\n\n---\n\n".join(sections)
