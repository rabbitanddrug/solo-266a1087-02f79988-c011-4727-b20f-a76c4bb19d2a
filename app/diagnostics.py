"""Frozen per-sample training diagnostics.

When a batch finishes training, its diagnostic artifact -- the take-time
labels, the features actually used, and the per-sample cross-entropy at
every weight checkpoint of the batch's joint training -- is written here
once and never mutated. Consequently:

  * correcting labels afterwards does not rewrite old curves;
  * editing the dataset file on disk does not change curves already trained
    (the feature vectors used are frozen in the artifact);
  * starting a new epoch only adds new ``(epoch, batch_index)`` keys;
  * diagnostic reads take only this store's short lock and never touch the
    classifier or the training take-lock, so queries run while training
    continues.

The key is ``(epoch, batch_index)`` -- the same coordinates used by
``GET /metrics/batches`` (``batch_index`` is the zero-based field there).
"""
from __future__ import annotations

import threading
from typing import Any


class DiagnosticStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._artifacts: dict[tuple[int, int], dict[str, Any]] = {}

    def put(self, artifact: dict[str, Any]) -> None:
        key = (int(artifact["epoch"]), int(artifact["batch_index"]))
        with self._lock:
            # A key is written exactly once, when the batch completes.
            self._artifacts[key] = artifact

    def get(self, epoch: int, batch_index: int) -> dict[str, Any] | None:
        with self._lock:
            return self._artifacts.get((epoch, batch_index))

    def index(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "epoch": epoch,
                    "batch_index": batch_index,
                    "sample_count": len(artifact["sample_ids"]),
                    "label_version": artifact["label_version"],
                }
                for (epoch, batch_index), artifact in sorted(self._artifacts.items())
            ]


def build_diagnostic_artifact(
    *,
    epoch: int,
    batch_index: int,
    sample_ids: list[str],
    labels_used: dict[str, int],
    label_version: int,
    features: list[list[float]],
    trace: dict[str, Any],
    lr: float,
    inner_steps: int,
) -> dict[str, Any]:
    """Assemble the immutable diagnostic artifact for one completed batch.

    ``trace["checkpoints"]`` rows are aligned with ``sample_ids``/``features``
    order (the service builds ``X`` in ``ids`` order), so each positional CE
    list is mapped onto the sample id.
    """
    checkpoints: list[dict[str, Any]] = []
    for cp in trace["checkpoints"]:
        ce_rows = cp["cross_entropy"]
        checkpoints.append(
            {
                "step": int(cp["step"]),
                "point": cp["point"],
                "cross_entropy": {
                    sid: float(ce_rows[pos]) for pos, sid in enumerate(sample_ids)
                },
                "weights": [float(w) for w in cp["weights"]],
                "bias": float(cp["bias"]),
            }
        )

    return {
        "epoch": int(epoch),
        "batch_index": int(batch_index),
        "sample_ids": list(sample_ids),
        "labels_used": {sid: int(label) for sid, label in labels_used.items()},
        "label_version": int(label_version),
        "lr": float(lr),
        "inner_steps": int(inner_steps),
        "checkpoints": checkpoints,
        # Freeze the exact feature vectors read for this batch so later edits
        # to data/samples.jsonl cannot alter what was actually trained on.
        "features_used": {
            sid: [float(v) for v in features[pos]]
            for pos, sid in enumerate(sample_ids)
        },
        # Full-precision mean final CE; the metrics record stores round(..., 6).
        "endpoint_loss_mean": float(trace["loss"]),
    }
