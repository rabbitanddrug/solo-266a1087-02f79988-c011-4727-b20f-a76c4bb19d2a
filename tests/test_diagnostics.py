"""Tests for the read-only per-sample diagnostic API.

Covers the trainer's question ("batch loss is falling -- did a particular
scratch sample's loss go UP?"):

  * GET /diagnostics/batches/{epoch}/{batch_index}/samples/{sample_id}
    returns the take-time label and the per-sample cross-entropy at the
    pre-first-update checkpoint and after every joint whole-batch update;
  * the batch endpoint exposes every sample's curve and reconciles the
    mean endpoint CE (rounded at the record's 6 decimals) with
    /metrics/batches;
  * curves are provably produced by the real shared-weight trajectory
    (independent numpy recomputation from the frozen features/weights);
  * old curves survive label corrections, edits to the dataset file and
    new epochs, byte-for-byte;
  * uncompleted batches, out-of-range coordinates, future epochs,
    samples outside the batch and unknown samples all get explicit reasons.
"""
from __future__ import annotations

import json
import math
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

DATASET = str(Path(__file__).resolve().parent.parent / "data" / "samples.jsonl")
BATCH = 8


def make_client(
    read_delay_ms: int = 0,
    prefetch_depth: int = 2,
    inner_epochs: int = 5,
    dataset_path: str = DATASET,
) -> TestClient:
    settings = Settings(
        dataset_path=dataset_path,
        batch_size=BATCH,
        prefetch_depth=prefetch_depth,
        read_delay_ms=read_delay_ms,
        lr=0.5,
        inner_epochs=inner_epochs,
    )
    return TestClient(create_app(settings))


def dataset_order() -> list[str]:
    order = []
    with open(DATASET, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                order.append(json.loads(line)["sample_id"])
    return order


def batch_record(c: TestClient, epoch: int, batch_index: int) -> dict:
    for b in c.get("/metrics/batches").json()["batches"]:
        if b["epoch"] == epoch and b["batch_index"] == batch_index:
            return b
    raise AssertionError(f"missing batch record {epoch}/{batch_index}")


def recompute_trajectory(body: dict) -> list[np.ndarray]:
    """Independently replay the batch's joint SGD from the frozen artifact.

    Starts from the checkpoint-0 shared weights (the weights entering the
    batch) and applies exactly ``inner_steps`` whole-batch gradient steps,
    returning per-sample CE arrays at every checkpoint.
    """
    ids = body["sample_ids"]
    X = np.asarray([body["features_used"][sid] for sid in ids], dtype=float)
    y = np.asarray([body["labels_used"][sid] for sid in ids], dtype=float)
    lr = float(body["training"]["lr"])
    steps = int(body["training"]["inner_steps"])
    w = np.asarray(body["checkpoints"][0]["weights"], dtype=float)
    b = float(body["checkpoints"][0]["bias"])
    clip = 1e-9

    def ce_at(w_vec: np.ndarray, b_val: float) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-(X @ w_vec + b_val)))
        p = np.clip(p, clip, 1.0 - clip)
        return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

    expected = [ce_at(w, b)]  # before the first update
    n = len(ids)
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))  # unclipped gradient, as in classifier
        g = p - y
        w -= lr * (X.T @ g) / n
        b -= lr * float(g.mean())
        expected.append(ce_at(w, b))
    return expected


# ---------- single-sample selection ----------

def test_single_sample_returns_label_and_full_step_curve():
    c = make_client(inner_epochs=5)
    c.post("/train/next-batch")          # batch 0
    rec1 = c.post("/train/next-batch").json()  # batch 1 -> contains s0014
    assert "s0014" in rec1["sample_ids"]

    r = c.get("/diagnostics/batches/1/1/samples/s0014")
    assert r.status_code == 200
    d = r.json()
    rec = batch_record(c, 1, 1)

    # The label queried is exactly the take-time snapshot used for training.
    assert d["sample_id"] == "s0014"
    assert d["label_used"] == rec["labels_used"]["s0014"] == 1  # built-in mislabel
    assert d["label_version"] == rec["label_version"] == 0
    assert d["epoch"] == 1 and d["batch_index"] == 1
    assert d["frozen"] is True

    curve = d["curve"]
    assert len(curve) == 6  # pre-update + 5 steps
    assert [p["step"] for p in curve] == [0, 1, 2, 3, 4, 5]
    assert curve[0]["point"] == "before_first_update"
    assert curve[-1]["point"] == "after_update_5"
    for point in curve:
        assert math.isfinite(point["cross_entropy"])
        assert point["cross_entropy"] >= 0.0
        assert len(point["weights_at_checkpoint"]) == 5

    # Endpoint block reconciles with the batch record.
    ep = d["endpoint"]
    assert ep["cross_entropy"] == curve[-1]["cross_entropy"]
    assert ep["batch_record_loss"] == rec["loss"]
    assert ep["matches_batch_record"] is True
    assert round(ep["batch_endpoint_loss_mean"], 6) == rec["loss"]

    # Checkpoint-0 weights are the weights carried from batch 0 (non-zero),
    # i.e. this batch does not start from a fresh model.
    assert any(v != 0.0 for v in curve[0]["weights_at_checkpoint"])


def test_query_param_alias_matches_path_route():
    c = make_client(inner_epochs=3)
    c.post("/train/next-batch")
    c.post("/train/next-batch")
    path_body = c.get(
        "/diagnostics/batches/1/1/samples/s0014"
    ).json()
    query_body = c.get(
        "/diagnostics/sample",
        params={"epoch": 1, "batch_index": 1, "sample_id": "s0014"},
    )
    assert query_body.status_code == 200
    assert query_body.json() == path_body

    # The alias reports the same structured miss reasons.
    r = c.get(
        "/diagnostics/sample",
        params={"epoch": 1, "batch_index": 7, "sample_id": "s0014"},
    )
    assert r.status_code == 404
    assert r.json()["error"] == "batch_not_completed"
    # Required/validated query parameters.
    assert c.get("/diagnostics/sample", params={"epoch": 1}).status_code == 422


def test_single_sample_curve_matches_batch_artifact_and_joint_replay():
    """The one-sample view is a projection of the real shared trajectory."""
    c = make_client(inner_epochs=4)
    c.post("/train/next-batch")
    c.post("/train/next-batch")

    single = c.get("/diagnostics/batches/1/1/samples/s0014").json()
    batch = c.get("/diagnostics/batches/1/1").json()

    # Projection consistency: single-sample curve == batch map for s0014.
    for k, point in enumerate(single["curve"]):
        assert point["cross_entropy"] == batch["checkpoints"][k][
            "cross_entropy"
        ]["s0014"]
        assert point["weights_at_checkpoint"] == batch["checkpoints"][k]["weights"]
        assert point["bias_at_checkpoint"] == batch["checkpoints"][k]["bias"]

    # Independent replay of the WHOLE-batch updates reproduces every
    # per-sample CE checkpoint and every shared weight checkpoint.
    expected_ce = recompute_trajectory(batch)
    for k, cp in enumerate(batch["checkpoints"]):
        assert len(expected_ce) == len(batch["checkpoints"])
        for i, sid in enumerate(batch["sample_ids"]):
            assert cp["cross_entropy"][sid] == pytest.approx(
                float(expected_ce[k][i]), abs=1e-12
            )
        w_replay, b_replay = replay_weights_and_bias(batch, k)
        assert cp["weights"] == pytest.approx(w_replay, abs=1e-12)
        assert cp["bias"] == pytest.approx(b_replay, abs=1e-12)


def replay_weights_and_bias(body: dict, checkpoint: int) -> tuple[list[float], float]:
    """Replay the batch's joint SGD to ``checkpoint`` and return shared state."""
    ids = body["sample_ids"]
    X = np.asarray([body["features_used"][sid] for sid in ids], dtype=float)
    y = np.asarray([body["labels_used"][sid] for sid in ids], dtype=float)
    lr = float(body["training"]["lr"])
    w = np.asarray(body["checkpoints"][0]["weights"], dtype=float)
    b = float(body["checkpoints"][0]["bias"])
    for _ in range(checkpoint):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        g = p - y
        w -= lr * (X.T @ g) / len(ids)
        b -= lr * float(g.mean())
    return [float(v) for v in w], float(b)


# ---------- reconciliation invariant across batches/epochs ----------

def test_all_batch_endpoint_means_match_record_loss_across_epochs():
    c = make_client(inner_epochs=3)
    for _ in range(8):
        r = c.post("/train/next-batch")
        assert r.status_code == 200

    for idx in range(8):
        rec = batch_record(c, 1, idx)
        body = c.get(f"/diagnostics/batches/1/{idx}").json()
        recon = body["endpoint_reconciliation"]
        assert len(body["checkpoints"]) == 4  # pre-update + 3 steps
        assert recon["matches_batch_record"] is True
        assert recon["mean_loss_rounded_6"] == rec["loss"]
        # The API's own per-sample endpoint values average to the same number.
        ces = list(recon["per_sample_cross_entropy"].values())
        assert round(sum(ces) / len(ces), 6) == rec["loss"]

    # New epoch: new curves, and old epoch curves remain intact.
    st = c.post("/train/reset").json()
    assert st["epoch"] == 2
    c.post("/train/next-batch")
    c.post("/train/next-batch")
    for idx in (0, 1):
        rec = batch_record(c, 2, idx)
        body = c.get(f"/diagnostics/batches/2/{idx}").json()
        assert body["endpoint_reconciliation"]["matches_batch_record"] is True
        assert body["endpoint_reconciliation"]["mean_loss_rounded_6"] == rec["loss"]

    old = c.get("/diagnostics/batches/1/1/samples/s0014").json()
    assert old["epoch"] == 1 and old["label_used"] == 1
    assert len(old["curve"]) == 4


def test_diagnostics_available_index_tracks_completed_batches():
    c = make_client()
    assert c.get("/diagnostics/available").json()["diagnostics"] == []
    c.post("/train/next-batch")
    index = c.get("/diagnostics/available").json()["diagnostics"]
    assert index == [
        {"epoch": 1, "batch_index": 0, "sample_count": 8, "label_version": 0}
    ]


# ---------- immutability under corrections / file edits / reset ----------

def test_old_curve_unchanged_after_correction_file_edit_and_new_epoch(
    tmp_path: Path,
):
    dst = tmp_path / "samples.jsonl"
    shutil.copy(DATASET, dst)
    c = make_client(inner_epochs=4, dataset_path=str(dst))

    c.post("/train/next-batch")               # epoch 1 batch 0
    c.post("/train/next-batch")               # epoch 1 batch 1 (s0014)

    url_single = "/diagnostics/batches/1/1/samples/s0014"
    url_batch = "/diagnostics/batches/1/1"
    before_single = c.get(url_single).json()
    before_batch = c.get(url_batch).json()
    old_label = before_single["label_used"]
    assert old_label == 1  # s0014 is the built-in deliberate mislabel

    # (a) Inspector corrects the label AFTER the batch was taken.
    r = c.post(
        "/corrections",
        json={"corrections": [{"sample_id": "s0014", "label": 1 - old_label}]},
    )
    assert r.status_code == 200

    # (b) Someone edits the sample file on disk (label + a feature value).
    edited = []
    for line in dst.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["sample_id"] == "s0014":
            rec["label"] = 1 - int(rec["label"])
            rec["features"]["contrast"] = 0.0123
        edited.append(json.dumps(rec))
    dst.write_text("\n".join(edited) + "\n", encoding="utf-8")

    # (c) Trainer opens a new epoch and trains the same two batches there.
    reset = c.post("/train/reset").json()
    assert reset["epoch"] == 2
    c.post("/train/next-batch")               # epoch 2 batch 0 (re-reads file)
    c.post("/train/next-batch")               # epoch 2 batch 1

    # Old curve is served exactly as before, despite all three mutations.
    assert c.get(url_single).json() == before_single
    assert c.get(url_batch).json() == before_batch

    # The new epoch's curve uses the corrected (in-memory) label...
    new_curve = c.get("/diagnostics/batches/2/1/samples/s0014").json()
    assert new_curve["label_used"] == 1 - old_label
    # ...and its frozen features come from the edited file (FEATURE_NAMES
    # order: length_mm, width_mm, depth_um, contrast, edge_sharpness).
    new_batch = c.get("/diagnostics/batches/2/1").json()
    assert new_batch["features_used"]["s0014"][3] == pytest.approx(0.0123)
    # Current label store agrees with the correction.
    assert c.get("/labels/s0014").json()["label"] == 1 - old_label


# ---------- explicit reasons for unanswerable queries ----------

def test_uncompleted_and_out_of_range_batches_report_reason():
    c = make_client()  # brand-new app: no batch trained yet

    r = c.get("/diagnostics/batches/1/0/samples/s0001")
    assert r.status_code == 404
    body = r.json()
    assert body["error"] == "batch_not_completed"
    assert body["reason"] and "metrics/batches" in body["reason"]
    assert body["current_progress"]["next_batch_index"] == 0
    assert body["completed_batches"] == []

    # Batch endpoint for another not-yet-taken index gives the same code.
    r = c.get("/diagnostics/batches/1/7")
    assert r.status_code == 404
    assert r.json()["error"] == "batch_not_completed"

    # Index beyond the dataset's batch count.
    r = c.get("/diagnostics/batches/1/8")
    assert r.status_code == 404
    body = r.json()
    assert body["error"] == "batch_index_out_of_range"
    assert body["valid_batch_indexes"] == list(range(8))

    # Epoch that has never been started.
    r = c.get("/diagnostics/batches/2/0/samples/s0001")
    assert r.status_code == 404
    assert r.json()["error"] == "epoch_not_started"

    # Path coordinate validation.
    assert c.get("/diagnostics/batches/0/0/samples/s0001").status_code == 422
    assert c.get("/diagnostics/batches/1/-1/samples/s0001").status_code == 422


def test_batch_abandoned_by_reset_has_specific_reason_but_done_batches_still_queryable():
    c = make_client()
    c.post("/train/next-batch")  # epoch 1 batch 0 only
    c.post("/train/reset")       # abandon epoch 1 mid-way -> epoch 2

    r = c.get("/diagnostics/batches/1/2")
    assert r.status_code == 404
    body = r.json()
    assert body["error"] == "batch_not_taken_in_past_epoch"
    assert body["current_progress"]["epoch"] == 2

    # The completed batch of the abandoned epoch is still fully queryable.
    ok = c.get("/diagnostics/batches/1/0/samples/s0001")
    assert ok.status_code == 200
    assert ok.json()["epoch"] == 1


def test_sample_not_in_batch_and_unknown_sample_reasons():
    c = make_client()
    order = dataset_order()
    s_in_batch0 = order[0]    # s0001
    s_in_batch1 = order[8]    # s0009 (file order == sample id order)

    c.post("/train/next-batch")  # batch 0 = first 8 ids

    r = c.get(f"/diagnostics/batches/1/0/samples/{s_in_batch1}")
    assert r.status_code == 404
    body = r.json()
    assert body["error"] == "sample_not_in_batch"
    assert body["batch_sample_ids"] == order[:BATCH]
    assert body["sample_locations"] == []  # not trained in any completed batch

    r = c.get("/diagnostics/batches/1/0/samples/s9999")
    assert r.status_code == 404
    assert r.json()["error"] == "unknown_sample"

    # After batch 1 trains, the location pointer explains where the sample is.
    c.post("/train/next-batch")
    r = c.get(f"/diagnostics/batches/1/0/samples/{s_in_batch1}")
    body = r.json()
    assert body["error"] == "sample_not_in_batch"
    assert any(
        loc["epoch"] == 1 and loc["batch_index"] == 1 and loc["label_used"] == 0
        for loc in body["sample_locations"]
    )

    ok = c.get(f"/diagnostics/batches/1/1/samples/{s_in_batch1}")
    assert ok.status_code == 200
    assert ok.json()["sample_id"] == s_in_batch1


# ---------- read-only during ongoing training ----------

def test_diagnostic_reads_keep_working_during_concurrent_training():
    c = make_client(read_delay_ms=40, inner_epochs=3)
    errors: list[Exception] = []

    def poll_index() -> None:
        try:
            for _ in range(25):
                r = c.get("/diagnostics/available")
                assert r.status_code == 200
                r2 = c.get("/metrics/batches")
                assert r2.status_code == 200
        except Exception as exc:  # pragma: no cover - reported via assertion below
            errors.append(exc)

    poller = threading.Thread(target=poll_index)
    poller.start()
    for _ in range(8):
        assert c.post("/train/next-batch").status_code == 200
    poller.join(timeout=15)
    assert not errors

    for idx in range(8):
        body = c.get(f"/diagnostics/batches/1/{idx}").json()
        assert body["endpoint_reconciliation"]["matches_batch_record"] is True
