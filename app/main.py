"""Distributed data-loader sampling API.

One *round* of training is an ordered, duplicate-free list of sample ids plus a
per-rank batch size and an ordered rank list (the *group*). Ranks fetch batches
step by step; within a step the samples are sliced in rank-list order so no two
ranks ever receive the same sample. Confirmations may arrive out of order, but
the committed progress only advances across steps that are contiguously
confirmed by the whole group. Submitting a new rank list starts a new
*generation* that re-slices from the last completed position in O(1); batches
and confirmations of superseded generations are void.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import db


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def canon(value: Any) -> str:
    """Canonical JSON encoding; distinguishes 1 from "1"."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_conn() -> Iterator[sqlite3.Connection]:
    conn = db.connect()
    try:
        yield conn
    finally:
        conn.close()


def load_round(conn: sqlite3.Connection, round_id: str) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM rounds WHERE round_id = ?", (round_id,)
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"round {round_id!r} not found")
    return row


def current_generation(conn: sqlite3.Connection, round_id: str) -> sqlite3.Row:
    return conn.execute(
        "SELECT * FROM generations WHERE round_id = ? ORDER BY seq DESC LIMIT 1",
        (round_id,),
    ).fetchone()


def total_steps_of(gen: sqlite3.Row, total_samples: int) -> int:
    remaining = total_samples - gen["base_offset"]
    if remaining <= 0:
        return 0
    return -(-remaining // gen["step_size"])  # ceil division


def rank_index(ranks: list[Any], rank: Any) -> int | None:
    key = canon(rank)
    for i, r in enumerate(ranks):
        if canon(r) == key:
            return i
    return None


def ensure_unique(values: list[Any], what: str) -> None:
    seen: set[str] = set()
    for v in values:
        key = canon(v)
        if key in seen:
            raise HTTPException(status_code=400, detail=f"duplicate {what}: {v!r}")
        seen.add(key)


def generation_state(round_row: sqlite3.Row, gen: sqlite3.Row) -> dict[str, Any]:
    total_samples = round_row["total_samples"]
    total_steps = total_steps_of(gen, total_samples)
    completed = gen["completed_steps"]
    consumed = min(gen["base_offset"] + completed * gen["step_size"], total_samples)
    return {
        "round_id": round_row["round_id"],
        "generation": gen["seq"],
        "ranks": json.loads(gen["ranks_json"]),
        "batch_size": gen["batch_size"],
        "step_size": gen["step_size"],
        "base_offset": gen["base_offset"],
        "total_samples": total_samples,
        "total_steps": total_steps,
        "completed_steps": completed,
        "last_completed_step": completed - 1 if completed > 0 else None,
        "consumed_samples": consumed,
        "remaining_samples": total_samples - consumed,
        "completed": completed >= total_steps,
    }


# --------------------------------------------------------------------------- #
# request models
# --------------------------------------------------------------------------- #

class CreateRoundRequest(BaseModel):
    round_id: str | None = None
    samples: list[Any] = Field(min_length=1)
    batch_size: int = Field(ge=1)
    ranks: list[Any] = Field(min_length=1)


class FetchRequest(BaseModel):
    rank: Any


class ConfirmRequest(BaseModel):
    rank: Any
    generation: int  # echo of the generation returned by fetch; stale ones are void


class ChangeGroupRequest(BaseModel):
    ranks: list[Any] = Field(min_length=1)
    batch_size: int | None = Field(default=None, ge=1)


# --------------------------------------------------------------------------- #
# application
# --------------------------------------------------------------------------- #

@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="sampler", version="1.0.0", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict[str, bool]:
    return {"ok": True}


@app.post("/rounds", status_code=201)
def create_round(
    req: CreateRoundRequest, conn: sqlite3.Connection = Depends(get_conn)
) -> dict[str, Any]:
    """Register a training round: ordered unique sample ids, per-rank batch
    size and the initial rank list (generation 0)."""
    ensure_unique(req.samples, "sample id")
    ensure_unique(req.ranks, "rank")
    round_id = req.round_id or uuid.uuid4().hex
    step_size = req.batch_size * len(req.ranks)
    ts = utcnow()

    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            "INSERT INTO rounds (round_id, batch_size, total_samples, created_at)"
            " VALUES (?, ?, ?, ?)",
            (round_id, req.batch_size, len(req.samples), ts),
        )
        conn.execute(
            "INSERT INTO generations (round_id, seq, base_offset, batch_size,"
            " ranks_json, step_size, completed_steps, created_at)"
            " VALUES (?, 0, 0, ?, ?, ?, 0, ?)",
            (round_id, req.batch_size, json.dumps(req.ranks, ensure_ascii=False),
             step_size, ts),
        )
        conn.executemany(
            "INSERT INTO samples (round_id, idx, sample_json) VALUES (?, ?, ?)",
            [(round_id, i, canon(s)) for i, s in enumerate(req.samples)],
        )
        conn.execute("COMMIT")
    except sqlite3.IntegrityError:
        conn.execute("ROLLBACK")
        if conn.execute(
            "SELECT 1 FROM rounds WHERE round_id = ?", (round_id,)
        ).fetchone():
            raise HTTPException(409, f"round {round_id!r} already exists")
        raise HTTPException(400, "duplicate sample id")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return generation_state(load_round(conn, round_id), current_generation(conn, round_id))


@app.get("/rounds/{round_id}")
def get_round(
    round_id: str, conn: sqlite3.Connection = Depends(get_conn)
) -> dict[str, Any]:
    """Progress of the round: current generation, last completed step, etc."""
    round_row = load_round(conn, round_id)
    return generation_state(round_row, current_generation(conn, round_id))


@app.post("/rounds/{round_id}/steps/{step}/fetch")
def fetch_batch(
    round_id: str,
    step: int,
    req: FetchRequest,
    conn: sqlite3.Connection = Depends(get_conn),
) -> dict[str, Any]:
    """Fetch the batch of ``rank`` at ``step`` in the current generation.

    The assignment is a deterministic slice of the sample list, so re-fetching
    within the same group returns the identical batch (also after a restart),
    and any not-yet-completed step can be prefetched. The last step may yield
    short or empty batches.
    """
    round_row = load_round(conn, round_id)
    gen = current_generation(conn, round_id)
    total_samples = round_row["total_samples"]
    total_steps = total_steps_of(gen, total_samples)
    if step < 0 or step >= total_steps:
        raise HTTPException(
            404, f"step {step} out of range [0, {total_steps}) for generation {gen['seq']}"
        )
    ranks = json.loads(gen["ranks_json"])
    idx = rank_index(ranks, req.rank)
    if idx is None:
        raise HTTPException(403, f"rank {req.rank!r} is not in the current group")

    start = gen["base_offset"] + step * gen["step_size"] + idx * gen["batch_size"]
    end = min(start + gen["batch_size"], total_samples)
    if start >= total_samples:
        samples: list[Any] = []
    else:
        rows = conn.execute(
            "SELECT sample_json FROM samples"
            " WHERE round_id = ? AND idx >= ? AND idx < ? ORDER BY idx",
            (round_id, start, end),
        ).fetchall()
        samples = [json.loads(r["sample_json"]) for r in rows]

    return {
        "round_id": round_id,
        "generation": gen["seq"],
        "step": step,
        "rank": req.rank,
        "rank_index": idx,
        "batch_size": gen["batch_size"],
        "samples": samples,
        "is_last_step": step == total_steps - 1,
        "total_steps": total_steps,
        "completed_steps": gen["completed_steps"],
    }


@app.post("/rounds/{round_id}/steps/{step}/confirm")
def confirm_step(
    round_id: str,
    step: int,
    req: ConfirmRequest,
    conn: sqlite3.Connection = Depends(get_conn),
) -> dict[str, Any]:
    """Confirm that ``rank`` finished ``step`` of ``generation``.

    Confirmations are idempotent and may arrive out of order; committed
    progress only advances across contiguously fully-confirmed steps.
    Confirmations carrying a superseded generation are void and not counted.

    The high-water mark is maintained with a per-step counter and contiguous
    "islands" of fully-confirmed steps, so filling an early gap that releases
    many already-collected steps costs a fixed number of primary-key lookups
    rather than one COUNT per released step.
    """
    round_row = load_round(conn, round_id)
    conn.execute("BEGIN IMMEDIATE")
    try:
        gen = current_generation(conn, round_id)
        if req.generation != gen["seq"]:
            conn.execute("ROLLBACK")
            return {
                "counted": False,
                "reason": "stale_generation",
                "round_id": round_id,
                "generation": req.generation,
                "current_generation": gen["seq"],
                "step": step,
            }
        total_steps = total_steps_of(gen, round_row["total_samples"])
        if step < 0 or step >= total_steps:
            conn.execute("ROLLBACK")
            raise HTTPException(404, f"step {step} out of range [0, {total_steps})")
        ranks = json.loads(gen["ranks_json"])
        if rank_index(ranks, req.rank) is None:
            conn.execute("ROLLBACK")
            raise HTTPException(403, f"rank {req.rank!r} is not in the current group")

        cur = conn.execute(
            "INSERT OR IGNORE INTO confirmations"
            " (round_id, gen_seq, step, rank_json, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (round_id, gen["seq"], step, canon(req.rank), utcnow()),
        )
        duplicate = cur.rowcount == 0
        completed = gen["completed_steps"]
        group_size = len(ranks)

        if not duplicate:
            # First confirmation for this rank: bump the step counter. The
            # UPSERT only runs for real inserts, so n never double-counts.
            row = conn.execute(
                "INSERT INTO step_counts (round_id, gen_seq, step, n)"
                " VALUES (?, ?, ?, 1)"
                " ON CONFLICT (round_id, gen_seq, step)"
                " DO UPDATE SET n = n + 1"
                " RETURNING n",
                (round_id, gen["seq"], step),
            ).fetchone()
            step_full = row["n"] >= group_size

            if step_full:
                # Merge with the islands directly adjacent to this step.
                # Each lookup is a primary-key / indexed point query and at
                # most two neighbour rows can ever touch the new island.
                lo = hi = step
                prev_row = conn.execute(
                    "SELECT lo FROM step_islands"
                    " WHERE round_id = ? AND gen_seq = ? AND hi = ?",
                    (round_id, gen["seq"], step - 1),
                ).fetchone()
                if prev_row is not None:
                    lo = prev_row["lo"]
                    conn.execute(
                        "DELETE FROM step_islands"
                        " WHERE round_id = ? AND gen_seq = ? AND lo = ?",
                        (round_id, gen["seq"], lo),
                    )
                next_row = conn.execute(
                    "SELECT hi FROM step_islands"
                    " WHERE round_id = ? AND gen_seq = ? AND lo = ?",
                    (round_id, gen["seq"], step + 1),
                ).fetchone()
                if next_row is not None:
                    hi = next_row["hi"]
                    conn.execute(
                        "DELETE FROM step_islands"
                        " WHERE round_id = ? AND gen_seq = ? AND lo = ?",
                        (round_id, gen["seq"], step + 1),
                    )
                conn.execute(
                    "INSERT INTO step_islands (round_id, gen_seq, lo, hi)"
                    " VALUES (?, ?, ?, ?)",
                    (round_id, gen["seq"], lo, hi),
                )
                # The high-water mark is exactly the island rooted at step 0.
                # Re-reading it (one primary-key lookup) also handles islands
                # that were built out of order behind an earlier gap.
                if lo <= completed:
                    root = conn.execute(
                        "SELECT hi FROM step_islands"
                        " WHERE round_id = ? AND gen_seq = ? AND lo = 0",
                        (round_id, gen["seq"]),
                    ).fetchone()
                    if root is not None:
                        completed = root["hi"] + 1

        if completed != gen["completed_steps"]:
            conn.execute(
                "UPDATE generations SET completed_steps = ?"
                " WHERE round_id = ? AND seq = ?",
                (completed, round_id, gen["seq"]),
            )
        conn.execute("COMMIT")
    except HTTPException:
        raise
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return {
        "counted": True,
        "duplicate": duplicate,
        "round_id": round_id,
        "generation": gen["seq"],
        "step": step,
        "completed_steps": completed,
        "last_completed_step": completed - 1 if completed > 0 else None,
        "round_completed": completed >= total_steps,
    }


@app.put("/rounds/{round_id}/group", status_code=201)
def change_group(
    round_id: str,
    req: ChangeGroupRequest,
    conn: sqlite3.Connection = Depends(get_conn),
) -> dict[str, Any]:
    """Register a new rank list (optionally a new per-rank batch size).

    The new generation re-slices from the last completed position. This is a
    single row insert — its cost does not grow with the number of remaining
    samples. Unfinished and prefetched batches of the old group are void, and
    its late confirmations are not counted.
    """
    ensure_unique(req.ranks, "rank")
    round_row = load_round(conn, round_id)
    total_samples = round_row["total_samples"]

    conn.execute("BEGIN IMMEDIATE")
    try:
        gen = current_generation(conn, round_id)
        consumed = min(
            gen["base_offset"] + gen["completed_steps"] * gen["step_size"],
            total_samples,
        )
        if consumed >= total_samples:
            conn.execute("ROLLBACK")
            raise HTTPException(409, "round already completed; nothing left to redistribute")
        batch_size = req.batch_size if req.batch_size is not None else gen["batch_size"]
        conn.execute(
            "INSERT INTO generations (round_id, seq, base_offset, batch_size,"
            " ranks_json, step_size, completed_steps, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
            (round_id, gen["seq"] + 1, consumed, batch_size,
             json.dumps(req.ranks, ensure_ascii=False),
             batch_size * len(req.ranks), utcnow()),
        )
        conn.execute("COMMIT")
    except HTTPException:
        raise
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return generation_state(round_row, current_generation(conn, round_id))
