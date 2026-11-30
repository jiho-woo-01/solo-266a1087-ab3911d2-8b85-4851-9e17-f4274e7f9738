"""SQLite storage layer for the sampler service.

The database file path is read from the ``DB_PATH`` environment variable at
connection time, so tests and operators can relocate it without touching code.
"""

from __future__ import annotations

import os
import sqlite3

DEFAULT_DB_PATH = "sampler.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS rounds (
    round_id      TEXT PRIMARY KEY,
    batch_size    INTEGER NOT NULL,          -- initial per-rank batch size
    total_samples INTEGER NOT NULL,
    created_at    TEXT NOT NULL
);

-- Ordered, non-repeating sample ids. idx is the global position in the round.
CREATE TABLE IF NOT EXISTS samples (
    round_id    TEXT NOT NULL,
    idx         INTEGER NOT NULL,
    sample_json TEXT NOT NULL,               -- JSON-encoded sample id (type-preserving)
    PRIMARY KEY (round_id, idx)
);
CREATE UNIQUE INDEX IF NOT EXISTS samples_unique
    ON samples (round_id, sample_json);

-- One row per rank-list ("group") registration. A group change appends a new
-- generation whose base_offset is the number of samples already consumed, so
-- regrouping is O(1) in the number of remaining samples.
CREATE TABLE IF NOT EXISTS generations (
    round_id        TEXT NOT NULL,
    seq             INTEGER NOT NULL,        -- 0, 1, 2, ... increases per regroup
    base_offset     INTEGER NOT NULL,        -- samples consumed before this generation
    batch_size      INTEGER NOT NULL,        -- per-rank batch size for this generation
    ranks_json      TEXT NOT NULL,           -- JSON array of ranks, in assignment order
    step_size       INTEGER NOT NULL,        -- batch_size * len(ranks)
    completed_steps INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    PRIMARY KEY (round_id, seq)
);

-- Persisted per-(generation, step, rank) confirmations. Survives restarts;
-- rows from superseded generations are simply never consulted again.
CREATE TABLE IF NOT EXISTS confirmations (
    round_id   TEXT NOT NULL,
    gen_seq    INTEGER NOT NULL,
    step       INTEGER NOT NULL,
    rank_json  TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (round_id, gen_seq, step, rank_json)
);
"""


def db_path() -> str:
    return os.environ.get("DB_PATH", DEFAULT_DB_PATH)


def connect() -> sqlite3.Connection:
    """Open a connection in autocommit mode; callers manage transactions."""
    path = db_path()
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db() -> None:
    conn = connect()
    try:
        conn.executescript(SCHEMA)
    finally:
        conn.close()
