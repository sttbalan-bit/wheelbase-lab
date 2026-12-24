#!/usr/bin/env python3
"""Mock AI / RAG Search Pipeline instrumented with wheelbase.stallfinder.

Runs a real local SQLite FTS5 search index inside a simulated AI agent / RAG loop
with configurable network search round-trip latency (--search-rtt-ms) and LLM
generation latency (--llm-ms). Zero GPU, zero external APIs, pure Python stdlib.

Stages:
  1. init     : build/open local FTS5 knowledge base (cold one-time cost)
  2. embed    : tokenize & hash incoming queries into lightweight feature vectors
  3. search   : launch-driven loop executing N_queries in batches of `lp.m`
                (1 simulated network RTT per batch + real SQLite FTS5 BM25 retrieval)
  4. rerank   : score & deduplicate retrieved passages per query
  5. generate : assemble prompt context and simulate LLM generation latency

Usage:
  # Scenario A: Search-bound multi-query agent (batching search pays off big)
  python -m wheelbase.stallfinder run examples/mock_ai_search_stalls.py \
    --repeats 5 --sweep-m 1 2 4 8 --holdout 6 --loop search \
    --out results/stalls_mock_ai_search_bound.json \
    -- --queries 24 --search-rtt-ms 8 --llm-ms 20

  # Scenario B: LLM-bound chat turn (stallfinder proves search batching barely matters)
  python -m wheelbase.stallfinder run examples/mock_ai_search_stalls.py \
    --repeats 5 --sweep-m 1 2 4 8 --holdout 6 --loop search \
    --out results/stalls_mock_ai_llm_bound.json \
    -- --queries 8 --search-rtt-ms 8 --llm-ms 200
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sqlite3
from pathlib import Path

import wheelbase.stallfinder as sf
from wheelbase.stallfinder.core import _spin

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DB = REPO / "build" / "mock_ai_search" / "kb.db"

_TOPICS = [
    "wheelbase", "latency", "throughput", "cache", "pipeline", "scheduler",
    "retrieval", "rerank", "embedding", "vector", "database", "transaction",
    "prefetch", "bandwidth", "memory", "kernel", "compiler", "batching",
    "streaming", "checkpoint", "index", "sharding", "replica", "telemetry",
]

_KB_READY: set[str] = set()


def _ensure_kb(db_path: Path, n_docs: int, seed: int) -> sqlite3.Connection:
    """Create and populate the FTS5 knowledge base once per process (cold = build, warm = open)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    key = f"{db_path}:{n_docs}:{seed}"
    conn = sqlite3.connect(str(db_path))
    if key not in _KB_READY:
        conn.execute("DROP TABLE IF EXISTS kb_fts")
        conn.execute("CREATE VIRTUAL TABLE kb_fts USING fts5(doc_id UNINDEXED, body)")
        rng = random.Random(seed)
        rows = []
        for i in range(n_docs):
            words = [rng.choice(_TOPICS) for _ in range(48)]
            rows.append((f"kb_{i:04d}", " ".join(words)))
        conn.executemany("INSERT INTO kb_fts (doc_id, body) VALUES (?, ?)", rows)
        conn.commit()
        _KB_READY.add(key)
    return conn


def _make_queries(n_queries: int, seed: int) -> list[str]:
    rng = random.Random(seed + 100)
    return [f"{rng.choice(_TOPICS)} AND {rng.choice(_TOPICS)}" for _ in range(n_queries)]


def _mock_embed(queries: list[str]) -> list[tuple[str, int]]:
    """Lightweight deterministic query normalization + hash signature."""
    out: list[tuple[str, int]] = []
    for q in queries:
        sig = int.from_bytes(hashlib.blake2b(q.encode("utf-8"), digest_size=4).digest(), "little")
        out.append((q, sig))
    return out


def _rerank(hits_by_query: list[list[tuple[str, float]]], top_k: int = 3) -> list[list[str]]:
    """Deterministic BM25 rerank + top-K selection."""
    ranked: list[list[str]] = []
    for hits in hits_by_query:
        best = sorted(hits, key=lambda x: (x[1], x[0]))[:top_k]
        ranked.append([doc_id for doc_id, _ in best])
    return ranked


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Mock AI / RAG search stallfinder harness")
    ap.add_argument("--docs", type=int, default=400, help="knowledge base document count")
    ap.add_argument("--queries", type=int, default=24, help="number of search sub-queries")
    ap.add_argument("--batch-size", type=int, default=1, help="default queries per search batch")
    ap.add_argument("--search-rtt-ms", type=float, default=8.0, help="simulated search API RTT per batch (ms)")
    ap.add_argument("--search-work-ms", type=float, default=0.5, help="extra per-query server work (ms)")
    ap.add_argument("--llm-ms", type=float, default=20.0, help="simulated LLM generation time (ms)")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    tag = f"mock_ai_q{a.queries}_m{a.batch_size}_llm{int(a.llm_ms)}ms"
    with sf.session(tag, device="cpu") as s:
        with s.stage("init"):
            conn = _ensure_kb(Path(a.db), a.docs, a.seed)
            raw_queries = _make_queries(a.queries, a.seed)

        with s.stage("embed"):
            embedded = _mock_embed(raw_queries)

        hits_by_query: list[list[tuple[str, float]]] = []
        with s.loop("search", cycles=len(embedded), m=a.batch_size) as lp:
            rtt_s = a.search_rtt_ms / 1000.0
            work_s = a.search_work_ms / 1000.0
            for i in range(0, len(embedded), lp.m):
                batch = embedded[i : i + lp.m]
                # One network round-trip per batch (the launch overhead s)
                if rtt_s > 0:
                    _spin(rtt_s)
                for q_text, _ in batch:
                    if work_s > 0:
                        _spin(work_s)
                    rows = conn.execute(
                        "SELECT doc_id, bm25(kb_fts) FROM kb_fts "
                        "WHERE kb_fts MATCH ? ORDER BY bm25(kb_fts), doc_id LIMIT 8",
                        (q_text,),
                    ).fetchall()
                    hits_by_query.append([(r[0], float(r[1])) for r in rows])

        with s.stage("rerank"):
            top_docs = _rerank(hits_by_query, top_k=3)

        with s.stage("generate"):
            # Build deterministic prompt summary + simulate LLM decode latency
            prompt_ctx = "|".join(",".join(docs) for docs in top_docs)
            if a.llm_ms > 0:
                _spin(a.llm_ms / 1000.0)
            answer_sig = hashlib.sha256(prompt_ctx.encode("utf-8")).hexdigest()[:16]

        conn.close()
        # Hash the retrieved top-K doc IDs + answer signature so stallfinder proves
        # batching search queries never alters retrieval or final output.
        s.output((top_docs, answer_sig))


if __name__ == "__main__":
    main()
