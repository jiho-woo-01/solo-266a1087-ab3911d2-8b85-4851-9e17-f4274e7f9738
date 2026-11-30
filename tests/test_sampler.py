"""End-to-end tests for the sampler API, exercising every stated requirement."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.main import app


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


def fetch(client, round_id, step, rank):
    resp = client.post(f"/rounds/{round_id}/steps/{step}/fetch", json={"rank": rank})
    assert resp.status_code == 200, resp.text
    return resp.json()


def confirm(client, round_id, step, rank, generation):
    resp = client.post(
        f"/rounds/{round_id}/steps/{step}/confirm",
        json={"rank": rank, "generation": generation},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def confirm_all(client, round_id, step, ranks, generation):
    for r in ranks:
        confirm(client, round_id, step, r, generation)


# --------------------------------------------------------------------------- #
# round creation
# --------------------------------------------------------------------------- #

def test_create_round_rejects_duplicate_samples(client):
    resp = client.post(
        "/rounds",
        json={"samples": [1, 2, 2], "batch_size": 1, "ranks": ["a"]},
    )
    assert resp.status_code == 400


def test_create_round_rejects_duplicate_ranks(client):
    resp = client.post(
        "/rounds",
        json={"samples": [1, 2], "batch_size": 1, "ranks": ["a", "a"]},
    )
    assert resp.status_code == 400


def test_create_round_rejects_empty_ranks_and_bad_batch_size(client):
    assert client.post(
        "/rounds", json={"samples": [1], "batch_size": 1, "ranks": []}
    ).status_code == 422
    assert client.post(
        "/rounds", json={"samples": [1], "batch_size": 0, "ranks": ["a"]}
    ).status_code == 422


def test_create_round_rejects_duplicate_round_id(client):
    make_round(client, [1, 2, 3], 1, ["a"])
    resp = client.post(
        "/rounds",
        json={"round_id": "r1", "samples": [4], "batch_size": 1, "ranks": ["a"]},
    )
    assert resp.status_code == 409


def test_sample_id_types_preserved(client):
    make_round(client, ["s0", "s1", 7, "s3"], 2, ["a"], round_id="types")
    assert fetch(client, "types", 0, "a")["samples"] == ["s0", "s1"]
    assert fetch(client, "types", 1, "a")["samples"] == [7, "s3"]


# --------------------------------------------------------------------------- #
# step-by-step, ordered, non-overlapping distribution
# --------------------------------------------------------------------------- #

def test_distribution_in_rank_order_without_overlap(client):
    state = make_round(client, list(range(10)), 3, ["r0", "r1"])
    assert state["total_steps"] == 2  # step_size = 6, ceil(10/6) = 2

    assert fetch(client, "r1", 0, "r0")["samples"] == [0, 1, 2]
    assert fetch(client, "r1", 0, "r1")["samples"] == [3, 4, 5]
    # last step: one full batch, one short batch
    assert fetch(client, "r1", 1, "r0")["samples"] == [6, 7, 8]
    assert fetch(client, "r1", 1, "r1")["samples"] == [9]


def test_last_step_allows_empty_batch(client):
    make_round(client, list(range(7)), 3, ["r0", "r1"])
    assert fetch(client, "r1", 1, "r0")["samples"] == [6]
    empty = fetch(client, "r1", 1, "r1")
    assert empty["samples"] == []
    assert empty["is_last_step"] is True


def test_fetch_out_of_range_and_unknown_rank(client):
    make_round(client, list(range(4)), 2, ["r0"])
    assert client.post(
        "/rounds/r1/steps/2/fetch", json={"rank": "r0"}
    ).status_code == 404
    assert client.post(
        "/rounds/r1/steps/0/fetch", json={"rank": "ghost"}
    ).status_code == 403
    assert client.post(
        "/rounds/nope/steps/0/fetch", json={"rank": "r0"}
    ).status_code == 404


# --------------------------------------------------------------------------- #
# idempotent fetch and prefetch
# --------------------------------------------------------------------------- #

def test_refetch_returns_identical_batch(client):
    make_round(client, list(range(10)), 3, ["r0", "r1"])
    first = fetch(client, "r1", 0, "r1")
    second = fetch(client, "r1", 0, "r1")
    assert first == second


def test_prefetch_next_step_before_current_completes(client):
    make_round(client, list(range(12)), 3, ["r0", "r1"])
    nxt = fetch(client, "r1", 1, "r0")
    assert nxt["samples"] == [6, 7, 8]
    assert client.get("/rounds/r1").json()["completed_steps"] == 0


# --------------------------------------------------------------------------- #
# out-of-order confirmations, contiguous progress
# --------------------------------------------------------------------------- #

def test_out_of_order_confirmations_advance_only_contiguously(client):
    make_round(client, list(range(18)), 3, ["r0", "r1"])  # 3 steps
    # confirm step 1 fully before step 0 is touched
    confirm_all(client, "r1", 1, ["r0", "r1"], 0)
    assert client.get("/rounds/r1").json()["completed_steps"] == 0
    # step 0 partially confirmed: still no progress
    confirm(client, "r1", 0, "r0", 0)
    assert client.get("/rounds/r1").json()["completed_steps"] == 0
    # completing step 0 releases both contiguous steps at once
    res = confirm(client, "r1", 0, "r1", 0)
    assert res["completed_steps"] == 2
    state = client.get("/rounds/r1").json()
    assert state["completed_steps"] == 2
    assert state["last_completed_step"] == 1
    # finish the round
    confirm_all(client, "r1", 2, ["r0", "r1"], 0)
    state = client.get("/rounds/r1").json()
    assert state["completed"] is True
    assert state["consumed_samples"] == 18


def test_duplicate_confirm_is_idempotent(client):
    make_round(client, list(range(6)), 3, ["r0", "r1"])
    first = confirm(client, "r1", 0, "r0", 0)
    second = confirm(client, "r1", 0, "r0", 0)
    assert first["counted"] and second["counted"]
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert client.get("/rounds/r1").json()["completed_steps"] == 0


# --------------------------------------------------------------------------- #
# regrouping
# --------------------------------------------------------------------------- #

def test_regroup_redistributes_from_completed_position(client):
    make_round(client, list(range(100)), 5, ["a", "b"])  # step_size 10
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    confirm_all(client, "r1", 1, ["a", "b"], 0)  # 20 samples consumed
    # an unfinished step and a prefetch in the old group
    fetch(client, "r1", 2, "a")
    fetch(client, "r1", 3, "b")

    resp = client.put("/rounds/r1/group", json={"ranks": ["x", "y", "z"]})
    assert resp.status_code == 201, resp.text
    state = resp.json()
    assert state["generation"] == 1
    assert state["base_offset"] == 20
    assert state["step_size"] == 15
    assert state["total_steps"] == 6  # ceil(80 / 15)
    assert state["completed_steps"] == 0

    # new group slices from sample 20 onward, in new rank order
    assert fetch(client, "r1", 0, "x")["samples"] == [20, 21, 22, 23, 24]
    assert fetch(client, "r1", 0, "z")["samples"] == [30, 31, 32, 33, 34]
    # old group members are no longer served
    assert client.post(
        "/rounds/r1/steps/0/fetch", json={"rank": "a"}
    ).status_code == 403


def test_regroup_allows_new_batch_size(client):
    make_round(client, list(range(100)), 5, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)  # 10 consumed
    state = client.put(
        "/rounds/r1/group", json={"ranks": ["x"], "batch_size": 9}
    ).json()
    assert state["batch_size"] == 9
    assert state["step_size"] == 9
    assert fetch(client, "r1", 0, "x")["samples"] == list(range(10, 19))


def test_late_confirmation_from_old_group_is_void(client):
    make_round(client, list(range(100)), 5, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    client.put("/rounds/r1/group", json={"ranks": ["x", "y"]})

    late = client.post(
        "/rounds/r1/steps/1/confirm", json={"rank": "a", "generation": 0}
    )
    assert late.status_code == 200
    body = late.json()
    assert body["counted"] is False
    assert body["reason"] == "stale_generation"
    assert body["current_generation"] == 1
    # progress of the new generation is untouched
    assert client.get("/rounds/r1").json()["completed_steps"] == 0


def test_regroup_then_confirm_uses_new_generation(client):
    make_round(client, list(range(40)), 5, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    client.put("/rounds/r1/group", json={"ranks": ["x", "y"]})
    confirm_all(client, "r1", 0, ["x", "y"], 1)
    state = client.get("/rounds/r1").json()
    assert state["completed_steps"] == 1
    assert state["consumed_samples"] == 20  # 10 before regroup + 10 after


def test_regroup_after_completion_rejected(client):
    make_round(client, list(range(6)), 3, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    resp = client.put("/rounds/r1/group", json={"ranks": ["x"]})
    assert resp.status_code == 409


def test_regroup_cost_is_constant_in_remaining_samples(client):
    """Regrouping must not scan the remaining samples."""
    n = 200_000
    make_round(client, list(range(n)), 10, ["a", "b"])
    confirm_all(client, "r1", 0, ["a", "b"], 0)
    start = time.perf_counter()
    resp = client.put("/rounds/r1/group", json={"ranks": ["x", "y", "z"]})
    elapsed = time.perf_counter() - start
    assert resp.status_code == 201
    state = resp.json()
    assert state["base_offset"] == 20
    assert state["remaining_samples"] == n - 20
    # O(1) regroup is milliseconds; allow an extremely generous bound.
    assert elapsed < 2.0
    # and the new group can immediately fetch from the resumed position
    assert fetch(client, "r1", 0, "x")["samples"] == list(range(20, 30))


# --------------------------------------------------------------------------- #
# restart persistence
# --------------------------------------------------------------------------- #

def test_restart_preserves_confirmations_progress_and_batches(
    tmp_path, monkeypatch
):
    db_file = str(tmp_path / "sampler.db")
    monkeypatch.setenv("DB_PATH", db_file)

    with TestClient(app) as c1:
        make_round(c1, list(range(18)), 3, ["r0", "r1"])
        confirm_all(c1, "r1", 0, ["r0", "r1"], 0)
        confirm(c1, "r1", 1, "r0", 0)  # partial, out of order
        before = fetch(c1, "r1", 1, "r1")

    # simulate a service restart: brand new client over the same database file
    with TestClient(app) as c2:
        state = c2.get("/rounds/r1").json()
        assert state["completed_steps"] == 1
        assert state["last_completed_step"] == 0
        # the partially confirmed step is still pending, not lost, not double-counted
        res = confirm(c2, "r1", 1, "r1", 0)
        assert res["completed_steps"] == 2
        # original batches are still fetchable and identical
        assert fetch(c2, "r1", 1, "r1")["samples"] == before["samples"]
        assert fetch(c2, "r1", 0, "r0")["samples"] == [0, 1, 2]


def test_restart_after_regroup_keeps_new_generation(tmp_path, monkeypatch):
    db_file = str(tmp_path / "sampler.db")
    monkeypatch.setenv("DB_PATH", db_file)

    with TestClient(app) as c1:
        make_round(c1, list(range(50)), 5, ["a", "b"])
        confirm_all(c1, "r1", 0, ["a", "b"], 0)
        c1.put("/rounds/r1/group", json={"ranks": ["x", "y"]})
        confirm(c1, "r1", 0, "x", 1)

    with TestClient(app) as c2:
        state = c2.get("/rounds/r1").json()
        assert state["generation"] == 1
        assert state["ranks"] == ["x", "y"]
        assert state["base_offset"] == 10
        assert state["completed_steps"] == 0  # step 0 only half confirmed
        confirm(c2, "r1", 0, "y", 1)
        assert c2.get("/rounds/r1").json()["completed_steps"] == 1
        assert fetch(c2, "r1", 0, "y")["samples"] == [15, 16, 17, 18, 19]
