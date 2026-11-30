"""SQLite storage layer for the sampler service.

The database file path is read from the ``DB_PATH`` environment variable at
connection time, so tests and operators can relocate it without touching code.

Schema versions (tracked with ``PRAGMA user_version``):

* v1 -- the original layout: ``confirmations`` held one row per
  (generation, step, rank) and advancing progress meant re-counting every
  subsequent step inside the write transaction.
* v2 -- adds ``step_counts`` (how many distinct ranks have confirmed each
  step) and ``step_islands`` (contiguous runs of fully-confirmed steps).
  Confirming a step is then a fixed number of primary-key lookups regardless
  of how many already-collected steps get released at once. Upgrading a v1
  database backfills both tables with set-based SQL in one pass; later
  restarts never scan the confirmation history again.
"""

from __future__ import annotations

import os
import sqlite3

DEFAULT_DB_PATH = "sampler.db"

SCHEMA_VERSION = 2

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

-- Persisted per-(generation, step, rank) confirmations. Survives restarts and
-- remains the source of truth for the duplicate-confirmation rule; rows from
-- superseded generations are simply never consulted again.
CREATE TABLE IF NOT EXISTS confirmations (
    round_id   TEXT NOT NULL,
    gen_seq    INTEGER NOT NULL,
    step       INTEGER NOT NULL,
    rank_json  TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (round_id, gen_seq, step, rank_json)
);

-- v2: number of distinct ranks that have confirmed each step. Maintained with
-- an UPSERT that only fires when the confirmation INSERT actually inserted, so
-- the count always equals the number of rows in ``confirmations`` for the key.
CREATE TABLE IF NOT EXISTS step_counts (
    round_id TEXT NOT NULL,
    gen_seq  INTEGER NOT NULL,
    step     INTEGER NOT NULL,
    n        INTEGER NOT NULL,
    PRIMARY KEY (round_id, gen_seq, step)
);

-- v2: maximal contiguous runs of steps whose confirmation count already
-- equals the group size. A confirmation only touches the rows adjacent to the
-- confirmed step, so keeping the high-water mark current costs O(1) per
-- confirmation instead of rescanning every pending step.
CREATE TABLE IF NOT EXISTS step_islands (
    round_id TEXT NOT NULL,
    gen_seq  INTEGER NOT NULL,
    lo       INTEGER NOT NULL,               -- first fully-confirmed step of the run
    hi       INTEGER NOT NULL,               -- last fully-confirmed step (inclusive)
    PRIMARY KEY (round_id, gen_seq, lo)
);
CREATE INDEX IF NOT EXISTS step_islands_hi
    ON step_islands (round_id, gen_seq, hi);
"""

# One-off upgrade path for databases created by the v1 service. Every
# statement below is set-based: its cost is paid once at upgrade time and
# never again on later restarts. The statements are executed one by one inside
# a caller-managed transaction (``executescript`` would force an autocommit).
MIGRATION_1_TO_2 = [
    """
INSERT OR IGNORE INTO step_counts (round_id, gen_seq, step, n)
SELECT round_id, gen_seq, step, COUNT(*)
FROM confirmations
GROUP BY round_id, gen_seq, step
""",
    """
CREATE TEMP TABLE IF NOT EXISTS _full_steps (
    round_id TEXT NOT NULL,
    gen_seq  INTEGER NOT NULL,
    step     INTEGER NOT NULL)
""",
    """
INSERT INTO _full_steps (round_id, gen_seq, step)
SELECT sc.round_id, sc.gen_seq, sc.step
FROM step_counts AS sc
JOIN generations AS g
  ON g.round_id = sc.round_id AND g.seq = sc.gen_seq
WHERE sc.n >= g.step_size / g.batch_size
""",
    # The difference between the step and its row number stays constant inside
    # a contiguous run and jumps at every gap, so grouping by it yields the
    # maximal contiguous fully-confirmed intervals.
    """
INSERT OR IGNORE INTO step_islands (round_id, gen_seq, lo, hi)
SELECT round_id, gen_seq, MIN(step), MAX(step)
FROM (
    SELECT round_id,
           gen_seq,
           step,
           step - ROW_NUMBER() OVER (
               PARTITION BY round_id, gen_seq ORDER BY step
           ) AS grp
    FROM _full_steps
)
GROUP BY round_id, gen_seq, grp
""",
    "DROP TABLE _full_steps",
    # Recompute each generation's high-water mark from the island starting at 0.
    """
UPDATE generations
SET completed_steps = (
    SELECT COALESCE(MAX(si.hi) + 1, 0)
    FROM step_islands AS si
    WHERE si.round_id = generations.round_id
      AND si.gen_seq = generations.seq
      AND si.lo = 0
)
""",
]


def db_path() -> str:
    return os.environ.get("DB_PATH", DEFAULT_DB_PATH)


def connect() -> sqlite3.Connection:
    """Open a connection in autocommit mode; callers manage transactions.

    ``check_same_thread`` is disabled because FastAPI runs sync endpoints in a
    worker thread pool: the dependency that opens the connection and the
    endpoint that consumes it may land on different pool threads. Each request
    still gets its own connection, and all writers serialize through
    ``BEGIN IMMEDIATE``, so no connection is ever shared concurrently.
    """
    path = db_path()
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(
        path, timeout=30, isolation_level=None, check_same_thread=False
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db() -> None:
    """Create missing objects and run at-most-once data migrations.

    A v1 volume is upgraded exactly once: afterwards ``user_version`` pins the
    schema level and restarts only execute ``CREATE TABLE IF NOT EXISTS``,
    without touching the confirmation history.
    """
    conn = connect()
    try:
        conn.executescript(SCHEMA)
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version < SCHEMA_VERSION:
            if version < 2:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for statement in MIGRATION_1_TO_2:
                        conn.execute(statement)
                    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            else:  # future versions: just pin the level
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    finally:
        conn.close()
