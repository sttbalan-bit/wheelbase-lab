#!/usr/bin/env python3
"""SQLite + FTS5 document/RAG ingestion pipeline instrumented with wheelbase.stallfinder.

Tests whether the wheelbase launch-cost formula (time/item = c * (1 + N_rec / M))
holds on real disk/database transaction I/O — zero GPU, zero PyTorch, pure stdlib.

Stages:
  1. init        : open SQLite file on disk, set PRAGMAs, create schema + FTS5 index
  2. parse_chunk : parse raw JSONL records and split documents into searchable chunks
  3. upsert      : launch-driven loop inserting chunks in transactions of `lp.m` rows
  4. verify      : run deterministic FTS5 search queries + hash results via s.output()

A/B optimization flags (outputs verified identical by SHA-256 digest):
  --batch-size M : default transaction batch size (default 1 = worst-case 1 commit/row)
  --wal          : enable WAL journal mode + synchronous=NORMAL
  --pool         : reuse a persistent SQLite connection across warm runs (eliminates
                   per-request connect overhead and WAL auto-checkpoint fsync on close)
  --defer-index  : bulk-populate FTS5 index once after inserts instead of per-row

Usage:
  # Step 1: Baseline + M-sweep
  python -m wheelbase.stallfinder run examples/sqlite_ingest_stalls.py \
    --repeats 5 --sweep-m 1 5 25 100 --holdout 50 --loop upsert \
    --out results/stalls_sqlite_base.json -- --docs 100 --batch-size 1

  # Step 2: Fix #1 stall (upsert) -> batching + WAL
  python -m wheelbase.stallfinder run examples/sqlite_ingest_stalls.py \
    --repeats 5 --out results/stalls_sqlite_wal.json \
    -- --docs 100 --batch-size 300 --wal

  # Step 3: Fix #2 stall (verify WAL-checkpoint on close + init reconnect) -> connection pooling
  python -m wheelbase.stallfinder run examples/sqlite_ingest_stalls.py \
    --repeats 5 --out results/stalls_sqlite_wal_pool.json \
    -- --docs 100 --batch-size 300 --wal --pool
"""

from __future__ import annotations

import argparse
import atexit
import json
import random
import sqlite3
from pathlib import Path

import wheelbase.stallfinder as sf

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DB = REPO / "build" / "sqlite_ingest" / "ingest.db"

_VOCAB = [
    "wheelbase", "latency", "throughput", "pipeline", "transaction", "checkpoint",
    "index", "cache", "storage", "journal", "kernel", "memory", "bandwidth",
    "scheduler", "batch", "recovery", "budget", "stall", "profiler", "query",
    "vector", "token", "document", "passage", "archive", "replica", "snapshot",
    "compaction", "buffer", "flushing", "parallel", "streaming", "checksum",
    "telemetry", "metric", "baseline", "overhead", "amortize", "verify", "search",
]

_QUERIES = [
    "wheelbase",
    "latency AND batch",
    "transaction OR journal",
    "stall AND recovery",
    "index AND query",
    "cache AND bandwidth",
    "profiler AND baseline",
    "checksum AND verify",
]

_CORPUS_CACHE: dict[tuple[int, int], list[str]] = {}
_INIT_DONE: set[str] = set()
_CONN_POOL: dict[str, sqlite3.Connection] = {}


def _close_pool() -> None:
    for conn in _CONN_POOL.values():
        try:
            conn.close()
        except Exception:
            pass
    _CONN_POOL.clear()


atexit.register(_close_pool)


def _make_raw_jsonl(n_docs: int, seed: int) -> list[str]:
    """Deterministic raw JSONL records (cached per process so cold vs warm is clean)."""
    key = (n_docs, seed)
    if key in _CORPUS_CACHE:
        return _CORPUS_CACHE[key]
    rng = random.Random(seed)
    lines: list[str] = []
    for i in range(n_docs):
        words = [rng.choice(_VOCAB) for _ in range(96)]
        rec = {
            "doc_id": f"doc_{i:05d}",
            "title": f"Note {i}: {words[0]} {words[1]}",
            "body": " ".join(words),
        }
        lines.append(json.dumps(rec))
    _CORPUS_CACHE[key] = lines
    return lines


def _chunk_records(raw_lines: list[str], chunk_words: int = 32) -> list[tuple[str, str, str]]:
    """Parse JSONL records and split each document body into fixed-size word chunks."""
    chunks: list[tuple[str, str, str]] = []
    for line in raw_lines:
        rec = json.loads(line)
        words = rec["body"].split()
        for part, start in enumerate(range(0, len(words), chunk_words)):
            cid = f"{rec['doc_id']}_p{part}"
            text = " ".join(words[start : start + chunk_words])
            chunks.append((cid, rec["title"], text))
    return chunks


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="SQLite + FTS5 ingestion stallfinder harness")
    ap.add_argument("--docs", type=int, default=100, help="number of source documents (3 chunks/doc)")
    ap.add_argument("--batch-size", type=int, default=1, help="default rows per SQLite commit")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="path to SQLite database file")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wal", action="store_true", help="use WAL journal mode + synchronous=NORMAL")
    ap.add_argument(
        "--pool",
        action="store_true",
        help="reuse a persistent SQLite connection across warm runs (avoids close-time WAL checkpoint fsync)",
    )
    ap.add_argument(
        "--defer-index",
        action="store_true",
        help="insert into base table first, then bulk-populate FTS5 index once",
    )
    a = ap.parse_args(argv)

    db_path = Path(a.db)
    db_key = str(db_path.resolve())
    tag = f"sqlite_ingest_d{a.docs}_m{a.batch_size}"
    if a.wal:
        tag += "_wal"
    if a.pool:
        tag += "_pool"
    if a.defer_index:
        tag += "_defer"

    with sf.session(tag, device="cpu") as s:
        with s.stage("init"):
            db_path.parent.mkdir(parents=True, exist_ok=True)
            is_cold = db_key not in _INIT_DONE
            if is_cold:
                # Close any stale pooled handle and start from a clean DB file on cold run
                old = _CONN_POOL.pop(db_key, None)
                if old is not None:
                    old.close()
                for suffix in ("", "-wal", "-shm", "-journal"):
                    p = Path(str(db_path) + suffix)
                    if p.exists():
                        p.unlink()

            if a.pool and db_key in _CONN_POOL:
                conn = _CONN_POOL[db_key]
            else:
                conn = sqlite3.connect(str(db_path), isolation_level=None)
                if a.wal:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA synchronous=NORMAL")
                else:
                    conn.execute("PRAGMA journal_mode=DELETE")
                    conn.execute("PRAGMA synchronous=FULL")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS chunks ("
                    "  id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL)"
                )
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts "
                    "USING fts5(id UNINDEXED, title, body)"
                )
                if a.pool:
                    _CONN_POOL[db_key] = conn

            # Clear prior run's rows so repeats measure identical work
            conn.execute("BEGIN")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("COMMIT")
            _INIT_DONE.add(db_key)

        with s.stage("parse_chunk"):
            raw_lines = _make_raw_jsonl(a.docs, a.seed)
            chunks = _chunk_records(raw_lines, chunk_words=32)

        with s.loop("upsert", cycles=len(chunks), m=a.batch_size) as lp:
            n = len(chunks)
            for i in range(0, n, lp.m):
                batch = chunks[i : i + lp.m]
                conn.execute("BEGIN")
                conn.executemany(
                    "INSERT INTO chunks (id, title, body) VALUES (?, ?, ?)", batch
                )
                if not a.defer_index:
                    conn.executemany(
                        "INSERT INTO chunks_fts (id, title, body) VALUES (?, ?, ?)", batch
                    )
                conn.execute("COMMIT")

        if a.defer_index:
            with s.stage("index_build"):
                conn.execute("BEGIN")
                conn.execute(
                    "INSERT INTO chunks_fts (id, title, body) "
                    "SELECT id, title, body FROM chunks"
                )
                conn.execute("COMMIT")

        with s.stage("verify"):
            results: list[tuple[str, int, list[str]]] = []
            for q in _QUERIES:
                rows = conn.execute(
                    "SELECT id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY id",
                    (q,),
                ).fetchall()
                ids = [r[0] for r in rows]
                results.append((q, len(ids), ids[:5]))
            if not a.pool:
                conn.close()

        s.output(results)


if __name__ == "__main__":
    main()
