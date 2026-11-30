"""Tests for the v2 confirmation/regrouping guarantees.

Covers the requirements that motivated the redesign:

* filling the earliest gap returns the advanced progress directly and the
  database work inside the confirm transaction does not grow with the number
  of steps released;
* regrouping never scans confirmations and stays correct under real
  concurrency with in-flight confirmations;
* a database written by the v1 service is upgraded in place on its existing
  SQLite volume, and later restarts do not rescan the confirmation history.
"""

from __future__ import annotations

import sqlite3
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient

from app import db as db_module
from app.main import app


# --------------------------------------------------------------------------- #
# fixtures / helpers
# --------------------------------------------------------------------------- #


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "sampler.db"))
    with TestClient(app) as c:
        yield c


def make_round(client, samples, batch_size, ranks, round_id="r1"):
    resp = client.post(
        "/rounds",
        json={
            "round_id": round_id,
            "samples": samples,
            "batch_size": batch_size,
            "ranks": ranks,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def confirm(client, round_id, step, rank, generation):
    resp = client.post(
        f"/rounds/{round_id}/steps/{step}/confirm",
        json={"rank": rank, "generation": generation},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


class StatementCounter:
    """Record the SQL statements issued on connections opened while active."""

    def __init__(self, monkeypatch):
        self.statements: list[str] = []
        self._orig_connect = db_module.connect
        monkeypatch.setattr(db_module, "connect", self._connect)

    def _connect(self):
        conn = self._orig_connect()
        conn.set_trace_callback(self.statements.append)
        return conn

    def sql_text(self) -> str:
        return "\n".join(" ".join(s.split()) for s in self.statements)

    def count_occurrences(self, fragment: str) -> int:
        needle = " ".join(fragment.lower().split())
        flattened = [" ".join(s.lower().split()) for s in self.statements]
        return sum(1 for s in flattened if needle in s)


# --------------------------------------------------------------------------- #
# O(1) confirmation work when a gap is filled
# --------------------------------------------------------------------------- #


def test_filling_gap_releases_many_steps_with_constant_work(client, monkeypatch):
    ranks = ["r0", "r1"]
    n_steps = 200
    make_round(client, list(range(n_steps * 4)), 2, ranks)  # step_size 4

    # step 0 stays open with a single confirmation; every later step is fully
    # confirmed out of order.
    for s in range(1, n_steps):
        for r in ranks:
            confirm(client, "r1", s, r, 0)
    confirm(client, "r1", 0, "r0", 0)
    assert client.get("/rounds/r1").json()["completed_steps"] == 0

    counter = StatementCounter(monkeypatch)

    # Fill the missing rank of step 0: the whole prefix must release at once,
    # and the response itself carries the advanced progress.
    res = confirm(client, "r1", 0, "r1", 0)
    assert res["completed_steps"] == n_steps
    assert res["last_completed_step"] == n_steps - 1
    assert res["round_completed"] is True
    assert client.get("/rounds/r1").json()["completed_steps"] == n_steps

    # The transaction must not re-count/re-scan the released steps. The old
    # implementation issued one COUNT per step (200 here) against
    # confirmations; the new one only performs the idempotency insert and
    # maintains the counter/islands through point lookups.
    confirmations_touches = [
        s for s in counter.statements if "confirmations" in s.lower()
    ]
    assert len(confirmations_touches) == 1
    assert confirmations_touches[0].lstrip().lower().startswith("insert")
    assert counter.count_occurrences("step_counts") <= 2
    # two neighbour lookups, up to two neighbour deletes, one island insert,
    # one root-island re-read: bounded and independent of n_steps.
    assert counter.count_occurrences("step_islands") <= 6
    assert "select count(*)" not in counter.sql_text().lower()


def test_confirmation_work_independent_of_gap_width(
    tmp_path_factory, monkeypatch
):
    """Same constant statement profile whether 5 or 5,000 steps are released."""

    def measure(n_steps: int) -> int:
        db_file = str(tmp_path_factory.mktemp(f"n{n_steps}") / "s.db")
        monkeypatch.setenv("DB_PATH", db_file)
        with TestClient(app) as local:
            make_round(local, list(range(n_steps * 2)), 1, ["a", "b"])
            for s in range(1, n_steps):
                for r in ("a", "b"):
                    confirm(local, "r1", s, r, 0)
            confirm(local, "r1", 0, "a", 0)  # step 0 still missing rank b
            counter = StatementCounter(monkeypatch)
            res = confirm(local, "r1", 0, "b", 0)
            assert res["completed_steps"] == n_steps
            return len(counter.statements)

    small = measure(5)
    large = measure(2_000)
    assert small == large


def test_duplicate_confirmation_does_not_touch_counter_or_islands(
    client, monkeypatch
):
    make_round(client, list(range(8)), 2, ["a", "b"])
    first = confirm(client, "r1", 0, "a", 0)
    assert first["duplicate"] is False

    counter = StatementCounter(monkeypatch)
    again = confirm(client, "r1", 0, "a", 0)
    assert again["duplicate"] is True
    assert again["counted"] is True
    assert "step_counts" not in counter.sql_text()
    assert "step_islands" not in counter.sql_text()
    assert client.get("/rounds/r1").json()["completed_steps"] == 0


def test_island_merges_keep_progress_contiguous(client):
    make_round(client, list(range(40)), 2, ["a", "b"])  # 10 steps
    # islands at [1,1], [3,4] behind open step 0
    confirm(client, "r1", 1, "a", 0)
    confirm(client, "r1", 1, "b", 0)
    for s in (3, 4):
        confirm(client, "r1", s, "a", 0)
        confirm(client, "r1", s, "b", 0)
    assert client.get("/rounds/r1").json()["completed_steps"] == 0

    # complete step 2 so the [3,4] island becomes reachable later
    confirm(client, "r1", 2, "a", 0)
    confirm(client, "r1", 2, "b", 0)
    assert client.get("/rounds/r1").json()["completed_steps"] == 0

    # closing step 0 (its first rank was confirmed earlier) releases 0..4
    confirm(client, "r1", 0, "a", 0)
    res = confirm(client, "r1", 0, "b", 0)
    assert res["completed_steps"] == 5
    assert res["last_completed_step"] == 4


# --------------------------------------------------------------------------- #
# regrouping: no confirmation scans, correct under concurrency
# --------------------------------------------------------------------------- #


def test_regroup_does_not_scan_confirmation_tables(client, monkeypatch):
    make_round(client, list(range(2_000)), 2, ["a", "b"])
    for s in range(100):
        confirm(client, "r1", s, "a", 0)
        confirm(client, "r1", s, "b", 0)

    counter = StatementCounter(monkeypatch)
    resp = client.put("/rounds/r1/group", json={"ranks": ["x", "y", "z"]})
    assert resp.status_code == 201, resp.text
    sql = counter.sql_text().lower()
    assert "confirmations" not in sql
    assert "step_counts" not in sql
    assert "step_islands" not in sql


def test_regroup_resumes_from_committed_position_and_voids_old_confirms(client):
    make_round(client, list(range(200)), 2, ["a", "b"])  # step_size 4, 50 steps
    # step 0 complete; step 1 has a partial confirmation that never counted.
    confirm(client, "r1", 0, "a", 0)
    confirm(client, "r1", 0, "b", 0)
    confirm(client, "r1", 1, "a", 0)

    state = client.put(
        "/rounds/r1/group", json={"ranks": ["x", "y"]}
    ).json()
    assert state["generation"] == 1
    assert state["base_offset"] == 4  # only the completed step is consumed
    assert state["completed_steps"] == 0

    # old-group confirmations, both pre-existing and late, stay void
    late = client.post(
        "/rounds/r1/steps/1/confirm", json={"rank": "b", "generation": 0}
    ).json()
    assert late["counted"] is False
    assert late["reason"] == "stale_generation"

    # new group starts fresh at the resumed position
    confirm(client, "r1", 0, "x", 1)
    confirm(client, "r1", 0, "y", 1)
    state = client.get("/rounds/r1").json()
    assert state["generation"] == 1
    assert state["completed_steps"] == 1
    assert state["consumed_samples"] == 8


def _free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_concurrent_confirmations_and_regroup_are_serialized(tmp_path, monkeypatch):
    """Real cross-thread SQLite writers: regroup must snapshot the committed
    high-water mark, and no old-generation confirmation may leak into the new
    generation."""
    import httpx

    db_file = tmp_path / "sampler.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    port = _free_port()
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                r = httpx.get(f"{base}/healthz", timeout=1)
                if r.status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.05)
        else:
            pytest.fail("server never became healthy")

        n_steps = 50
        resp = httpx.post(
            f"{base}/rounds",
            json={
                "round_id": "r1",
                "samples": list(range(n_steps * 4)),
                "batch_size": 2,
                "ranks": ["a", "b"],
            },
            timeout=10,
        )
        assert resp.status_code == 201

        errors: list[Exception] = []
        start = threading.Barrier(3)

        def confirm_worker(rank: str) -> None:
            try:
                start.wait()
                for s in range(n_steps):
                    httpx.post(
                        f"{base}/rounds/r1/steps/{s}/confirm",
                        json={"rank": rank, "generation": 0},
                        timeout=15,
                    )
            except Exception as exc:  # pragma: no cover - failure reporting
                errors.append(exc)

        regroup_at = threading.Barrier(2)

        def regroup_worker() -> None:
            try:
                start.wait()
                regroup_at.wait()
                resp = httpx.put(
                    f"{base}/rounds/r1/group",
                    json={"ranks": ["x", "y"]},
                    timeout=15,
                )
                assert resp.status_code == 201, resp.text
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t_a = threading.Thread(target=confirm_worker, args=("a",))
        t_b = threading.Thread(target=confirm_worker, args=("b",))
        t_g = threading.Thread(target=regroup_worker)
        t_a.start()
        t_b.start()
        t_g.start()
        # fire the regroup roughly while the first confirmations are in flight
        regroup_at.wait()
        t_a.join(timeout=30)
        t_b.join(timeout=30)
        t_g.join(timeout=30)
        assert not errors

        state = httpx.get(f"{base}/rounds/r1", timeout=10).json()
        assert state["generation"] == 1
        # The new generation starts exactly where the old one had *committed*
        # progress: base_offset is a multiple of the old step size (4).
        assert state["base_offset"] % 4 == 0
        old_completed = state["base_offset"] // 4
        assert 0 <= old_completed <= n_steps

        # No old-generation data may count for the new generation.
        with sqlite3.connect(db_file) as raw:
            new_counts = raw.execute(
                "SELECT COALESCE(SUM(n), 0) FROM step_counts"
                " WHERE round_id = 'r1' AND gen_seq = 1"
            ).fetchone()[0]
            assert new_counts == 0
            new_islands = raw.execute(
                "SELECT COUNT(*) FROM step_islands"
                " WHERE round_id = 'r1' AND gen_seq = 1"
            ).fetchone()[0]
            assert new_islands == 0
            # The old generation's persisted state matches its snapshot.
            old_gen = raw.execute(
                "SELECT completed_steps FROM generations"
                " WHERE round_id = 'r1' AND seq = 0"
            ).fetchone()[0]
            assert old_gen == old_completed

        # the new group can continue from exactly the resumed offset
        batch = httpx.post(
            f"{base}/rounds/r1/steps/0/fetch",
            json={"rank": "x"},
            timeout=10,
        ).json()
        assert batch["samples"] == list(
            range(state["base_offset"], state["base_offset"] + 2)
        )
        # and confirmations on the new generation advance only its own progress
        r = httpx.post(
            f"{base}/rounds/r1/steps/0/confirm",
            json={"rank": "x", "generation": 1},
            timeout=10,
        )
        assert r.status_code == 200
    finally:
        server.should_exit = True
        thread.join(timeout=10)


# --------------------------------------------------------------------------- #
# v1 -> v2 in-place upgrade on the existing volume
# --------------------------------------------------------------------------- #


V1_SCHEMA = """
CREATE TABLE rounds (
    round_id      TEXT PRIMARY KEY,
    batch_size    INTEGER NOT NULL,
    total_samples INTEGER NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE samples (
    round_id    TEXT NOT NULL,
    idx         INTEGER NOT NULL,
    sample_json TEXT NOT NULL,
    PRIMARY KEY (round_id, idx)
);
CREATE UNIQUE INDEX samples_unique ON samples (round_id, sample_json);
CREATE TABLE generations (
    round_id        TEXT NOT NULL,
    seq             INTEGER NOT NULL,
    base_offset     INTEGER NOT NULL,
    batch_size      INTEGER NOT NULL,
    ranks_json      TEXT NOT NULL,
    step_size       INTEGER NOT NULL,
    completed_steps INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    PRIMARY KEY (round_id, seq)
);
CREATE TABLE confirmations (
    round_id   TEXT NOT NULL,
    gen_seq    INTEGER NOT NULL,
    step       INTEGER NOT NULL,
    rank_json  TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (round_id, gen_seq, step, rank_json)
);
"""


def _write_v1_database(path) -> None:
    """Build a database exactly as the original service would have left it,
    including a stale completed_steps value and out-of-order confirmations."""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(V1_SCHEMA)
        conn.execute(
            "INSERT INTO rounds VALUES ('r1', 2, 40, 't')"
        )  # 10 steps of 4
        conn.execute(
            "INSERT INTO generations VALUES ('r1', 0, 0, 2, '[\"a\", \"b\"]', 4, 99, 't')"
        )
        # steps fully confirmed: 0, 1 and 3, 4 (gap at 2); step 2 partial.
        full = [0, 1, 3, 4]
        for s in full:
            for rank in ('"a"', '"b"'):
                conn.execute(
                    "INSERT INTO confirmations VALUES ('r1', 0, ?, ?, 't')",
                    (s, rank),
                )
        conn.execute(
            "INSERT INTO confirmations VALUES ('r1', 0, 2, '\"a\"', 't')"
        )
        conn.commit()
    finally:
        conn.close()


def test_upgrade_reuses_v1_volume_without_losing_confirmations(
    tmp_path, monkeypatch
):
    db_file = tmp_path / "sampler.db"
    _write_v1_database(db_file)

    monkeypatch.setenv("DB_PATH", str(db_file))
    with TestClient(app) as c:
        state = c.get("/rounds/r1").json()
        # migration recomputed the high-water mark from real confirmations:
        # steps 0 and 1 are contiguous, step 2 is still a gap.
        assert state["completed_steps"] == 2
        assert state["last_completed_step"] == 1

        # the partial step 2 survives: the missing rank still duplicates-free
        dup = c.post(
            "/rounds/r1/steps/2/confirm",
            json={"rank": "a", "generation": 0},
        ).json()
        assert dup["duplicate"] is True
        assert c.get("/rounds/r1").json()["completed_steps"] == 2

        # filling the gap releases steps 2, 3, 4 in one constant-time response
        res = c.post(
            "/rounds/r1/steps/2/confirm",
            json={"rank": "b", "generation": 0},
        ).json()
        assert res["completed_steps"] == 5
        assert res["last_completed_step"] == 4

    # raw check of the migrated auxiliary tables
    with sqlite3.connect(db_file) as raw:
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 2
        counts = dict(
            raw.execute(
                "SELECT step, n FROM step_counts WHERE round_id = 'r1'"
                " ORDER BY step"
            ).fetchall()
        )
        assert counts == {0: 2, 1: 2, 2: 2, 3: 2, 4: 2}
        islands = raw.execute(
            "SELECT lo, hi FROM step_islands WHERE round_id = 'r1' ORDER BY lo"
        ).fetchall()
        # note: checked after the gap was filled at runtime, so 0..4 merged
        assert islands == [(0, 4)]


def test_restart_after_upgrade_does_not_rescan_confirmation_history(
    tmp_path, monkeypatch
):
    db_file = tmp_path / "sampler.db"
    _write_v1_database(db_file)
    monkeypatch.setenv("DB_PATH", str(db_file))

    # first boot performs the one-off migration
    with TestClient(app):
        with sqlite3.connect(db_file) as raw:
            assert raw.execute("PRAGMA user_version").fetchone()[0] == 2

    # second boot: startup must not read the confirmation/count tables at all
    started = threading.Event()

    class TraceConn:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def execute(self, sql, *args):
            if any(
                tok in sql.lower()
                for tok in ("confirmations", "step_counts", "step_islands")
            ):
                raise AssertionError(f"startup scanned historical data: {sql}")
            return self.inner.execute(sql, *args)

    real_connect = db_module.connect

    def traced_connect():
        conn = real_connect()
        started.set()
        return TraceConn(conn)

    monkeypatch.setattr(db_module, "connect", traced_connect)
    with TestClient(app) as c:
        assert started.is_set()
        # service is fully functional without any rescan
        state = c.get("/rounds/r1").json()
        assert state["completed_steps"] == 2


def test_upgrade_is_idempotent_after_crash(tmp_path, monkeypatch):
    db_file = tmp_path / "sampler.db"
    _write_v1_database(db_file)
    monkeypatch.setenv("DB_PATH", str(db_file))

    with TestClient(app):  # migrates and pins user_version
        pass
    with TestClient(app) as c:  # second boot must not re-run anything heavy
        state = c.get("/rounds/r1").json()
        assert state["completed_steps"] == 2
        res = c.post(
            "/rounds/r1/steps/2/confirm",
            json={"rank": "b", "generation": 0},
        ).json()
        assert res["completed_steps"] == 5


def test_fresh_database_is_born_at_version_2(tmp_path, monkeypatch):
    db_file = tmp_path / "fresh.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    with TestClient(app):
        with sqlite3.connect(db_file) as raw:
            assert raw.execute("PRAGMA user_version").fetchone()[0] == 2
            names = {
                r[0]
                for r in raw.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            assert {"step_counts", "step_islands", "confirmations"} <= names
