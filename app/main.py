"""FastAPI surface for the single-machine training drill.

Roles:
  * quality inspector -> POST /corrections (atomic batch label fixes)
  * trainer           -> POST /train/next-batch, POST /train/reset
  * anyone            -> GET /metrics/*, /diagnostics/*, /train/status,
                         /model, /samples

Diagnostic endpoints are strictly read-only: they serve frozen artifacts
written when each batch completed and never take the training locks, so
queries keep working while training is ongoing.
"""
from __future__ import annotations

from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.responses import JSONResponse

from .classifier import LogisticClassifier
from .config import Settings
from .dataset import FEATURE_NAMES, Dataset
from .diagnostics import DiagnosticStore
from .label_store import CorrectionInvalid, LabelStore
from .metrics import MetricsRegistry
from .schemas import CorrectionRequest
from .service import EpochExhausted, TrainingService


def _diagnostic_error(
    status_code: int, code: str, reason: str, **extra: Any
) -> JSONResponse:
    """Structured 4xx body telling the caller exactly why no curve exists."""
    return JSONResponse(
        status_code=status_code,
        content={"error": code, "reason": reason, **extra},
    )


def _endpoint_reconciliation(record: dict, artifact: dict) -> dict:
    """Mean of the batch's final per-sample CE vs the recorded batch loss.

    The batch record stores ``round(mean_final_ce, 6)`` ("原精度" = the
    registry's 6-decimal rounding). We recompute the mean in plain Python
    from the frozen per-sample values and apply the same rounding.
    """
    last = artifact["checkpoints"][-1]
    endpoint_ce = last["cross_entropy"]
    ids = artifact["sample_ids"]
    mean_full = sum(endpoint_ce[sid] for sid in ids) / len(ids)
    rounded = round(mean_full, 6)
    return {
        "endpoint_point": last["point"],
        "per_sample_cross_entropy": dict(endpoint_ce),
        "mean_loss_full_precision": mean_full,
        "mean_loss_rounded_6": rounded,
        "batch_record_loss": record["loss"],
        "batch_record_rounding_decimals": 6,
        "matches_batch_record": rounded == record["loss"],
    }


def _batch_diagnostic_body(record: dict, artifact: dict) -> dict:
    return {
        "epoch": artifact["epoch"],
        "batch_index": artifact["batch_index"],
        "taken_at": record["taken_at"],
        "wait_ms": record["wait_ms"],
        "label_version": artifact["label_version"],
        "sample_ids": list(artifact["sample_ids"]),
        "labels_used": dict(artifact["labels_used"]),
        "training": {
            "lr": artifact["lr"],
            "inner_steps": artifact["inner_steps"],
            "checkpoints": len(artifact["checkpoints"]),
            "schedule": "step 0 = before the first update; step k = after "
                        "the k-th gradient update over the whole batch",
            "weight_update_scope": "all samples of the batch share one weight "
                                   "trajectory; no sample is trained alone",
        },
        "checkpoints": artifact["checkpoints"],
        "features_used": artifact["features_used"],
        "endpoint_reconciliation": _endpoint_reconciliation(record, artifact),
        "frozen": True,
        "retention_note": "Frozen at take-time. Later label corrections, "
                          "dataset-file edits and new epochs never change it.",
    }


def _sample_diagnostic_body(record: dict, artifact: dict, sample_id: str) -> dict:
    curve = [
        {
            "step": cp["step"],
            "point": cp["point"],
            "cross_entropy": cp["cross_entropy"][sample_id],
            "weights_at_checkpoint": list(cp["weights"]),
            "bias_at_checkpoint": cp["bias"],
        }
        for cp in artifact["checkpoints"]
    ]
    recon = _endpoint_reconciliation(record, artifact)
    return {
        "epoch": artifact["epoch"],
        "batch_index": artifact["batch_index"],
        "sample_id": sample_id,
        # The label that was actually used for this sample in this batch.
        "label_used": artifact["labels_used"][sample_id],
        "label_version": artifact["label_version"],
        "taken_at": record["taken_at"],
        "training": {
            "lr": artifact["lr"],
            "inner_steps": artifact["inner_steps"],
            "checkpoints": len(artifact["checkpoints"]),
            "weight_update_scope": "whole_batch",
            "note": "Each curve value is this sample's cross-entropy at the "
                    "shared weights reached after the corresponding joint "
                    "whole-batch update (including the pre-update weights "
                    "carried from earlier batches).",
        },
        "curve": curve,
        "endpoint": {
            "point": recon["endpoint_point"],
            "cross_entropy": recon["per_sample_cross_entropy"][sample_id],
            "batch_endpoint_loss_mean": recon["mean_loss_full_precision"],
            "batch_endpoint_loss_rounded_6": recon["mean_loss_rounded_6"],
            "batch_record_loss": recon["batch_record_loss"],
            "matches_batch_record": recon["matches_batch_record"],
        },
        "batch_sample_ids": list(artifact["sample_ids"]),
        "frozen": True,
        "retention_note": "The curve is stored at training time; correcting "
                          "the label, editing samples.jsonl or opening a new "
                          "epoch leaves this answer identical.",
    }


def create_app(settings: Settings) -> FastAPI:
    metrics = MetricsRegistry()
    diagnostics = DiagnosticStore()
    dataset = Dataset(settings.dataset_path, settings.read_delay_ms, metrics)
    labels = LabelStore(dataset.initial_labels)
    classifier = LogisticClassifier(
        len(FEATURE_NAMES),
        lr=settings.lr,
        inner_epochs=settings.inner_epochs,
        feature_names=FEATURE_NAMES,
    )
    service = TrainingService(
        dataset, labels, classifier, metrics, diagnostics,
        batch_size=settings.batch_size,
        prefetch_depth=settings.prefetch_depth,
    )

    app = FastAPI(title="scratch-inspection training drill")
    app.state.settings = settings
    app.state.dataset = dataset
    app.state.labels = labels
    app.state.classifier = classifier
    app.state.metrics = metrics
    app.state.diagnostics = diagnostics
    app.state.service = service

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/config")
    def config() -> dict:
        return {
            "dataset_path": settings.dataset_path,
            "batch_size": settings.batch_size,
            "prefetch_depth": settings.prefetch_depth,
            "read_delay_ms": settings.read_delay_ms,
            "lr": settings.lr,
            "inner_epochs": settings.inner_epochs,
            "feature_names": FEATURE_NAMES,
            "valid_labels": list(LabelStore.VALID_LABELS),
        }

    @app.get("/samples")
    def samples() -> dict:
        current, version = labels.get_all()
        return {
            "label_version": version,
            "order": list(dataset.order),
            "labels": current,
        }

    @app.get("/labels/{sample_id}")
    def label_of(sample_id: str) -> dict:
        value = labels.get(sample_id)
        if value is None:
            raise HTTPException(404, f"unknown sample_id: {sample_id}")
        _, version = labels.get_all()
        return {"sample_id": sample_id, "label": value, "label_version": version}

    @app.post("/corrections", status_code=200)
    def corrections(req: CorrectionRequest) -> dict:
        """Apply a batch of label corrections atomically (inspector).

        If any item is invalid the whole batch is rejected and nothing is
        applied. Never waits for in-flight prefetches.
        """
        try:
            version = labels.apply_corrections(
                [(c.sample_id, c.label) for c in req.corrections],
                dataset.sample_ids,
            )
        except CorrectionInvalid as exc:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": "correction batch rejected: at least one invalid "
                              "item; nothing was applied",
                    "errors": exc.errors,
                },
            )
        return {
            "applied": len(req.corrections),
            "label_version": version,
        }

    @app.post("/train/next-batch")
    def next_batch() -> dict:
        """Take the next batch (trainer). Labels are snapshotted at take time."""
        try:
            return service.take_next()
        except EpochExhausted as exc:
            raise HTTPException(409, str(exc))

    @app.post("/train/reset")
    def reset() -> dict:
        return service.reset_epoch()

    @app.get("/train/status")
    def status() -> dict:
        return service.status()

    @app.get("/metrics/batches")
    def metric_batches() -> dict:
        return {"batches": metrics.batches()}

    @app.get("/metrics/reads")
    def metric_reads() -> dict:
        return metrics.reads()

    @app.get("/model")
    def model() -> dict:
        return classifier.state()

    # ---------------- diagnostics (read-only, frozen curves) ----------------

    def _resolve_completed_batch(
        epoch: int, batch_index: int
    ) -> tuple[tuple[dict, dict] | None, JSONResponse | None]:
        """Return ``((batch_record, artifact), None)`` or ``(None, error)``.

        A batch is diagnosable exactly when it has a record in
        ``/metrics/batches``; every other coordinate gets a structured
        explanation of why the curve cannot be served.
        """
        record = metrics.get_batch(epoch, batch_index)
        if record is not None:
            artifact = diagnostics.get(epoch, batch_index)
            if artifact is None:  # defensive; artifact is stored first
                return None, _diagnostic_error(
                    500, "diagnostic_unavailable",
                    f"batch {epoch}/{batch_index} is listed in /metrics/batches "
                    "but its diagnostic artifact is missing",
                    epoch=epoch, batch_index=batch_index,
                )
            return (record, artifact), None

        progress = service.progress()
        completed = [
            {"epoch": e, "batch_index": i} for e, i in metrics.batch_keys()
        ]
        n_batches = service.n_batches

        if not (0 <= batch_index < n_batches):
            return None, _diagnostic_error(
                404, "batch_index_out_of_range",
                f"batch_index {batch_index} is out of range: this dataset has "
                f"{n_batches} batches (zero-based batch_index 0..{n_batches - 1}, "
                f"BATCH_SIZE={settings.batch_size}, {len(dataset.order)} samples).",
                epoch=epoch, batch_index=batch_index,
                valid_batch_indexes=list(range(n_batches)),
                current_progress=progress,
            )
        if epoch > progress["epoch"]:
            return None, _diagnostic_error(
                404, "epoch_not_started",
                f"epoch {epoch} has not started; the current epoch is "
                f"{progress['epoch']}. Start it with POST /train/reset (or keep "
                "training the current epoch).",
                epoch=epoch, batch_index=batch_index,
                current_progress=progress, completed_batches=completed,
            )
        if epoch == progress["epoch"] and batch_index >= progress["next_batch_index"]:
            return None, _diagnostic_error(
                404, "batch_not_completed",
                f"epoch {epoch} batch_index {batch_index} has not completed "
                "training yet, so it is not in GET /metrics/batches and has no "
                "diagnostic curve. It may be queued in prefetch or training "
                "right now; retry once the batch appears in /metrics/batches.",
                epoch=epoch, batch_index=batch_index,
                current_progress=progress, completed_batches=completed,
            )
        return None, _diagnostic_error(
            404, "batch_not_taken_in_past_epoch",
            f"epoch {epoch} was left by a reset to epoch {progress['epoch']} "
            f"before batch_index {batch_index} was taken; only completed "
            "batches of that epoch have frozen curves.",
            epoch=epoch, batch_index=batch_index,
            current_progress=progress, completed_batches=completed,
        )

    def _sample_locations(sample_id: str) -> list[dict]:
        """All completed batches (across epochs) that ever used this sample."""
        locations: list[dict] = []
        for b in metrics.batches():
            if sample_id in b["sample_ids"]:
                locations.append(
                    {
                        "epoch": b["epoch"],
                        "batch_index": b["batch_index"],
                        "label_used": b["labels_used"].get(sample_id),
                        "label_version": b["label_version"],
                    }
                )
        return locations

    @app.get("/diagnostics/available")
    def diagnostics_available() -> dict:
        return {
            "diagnostics": diagnostics.index(),
            "hint": "One entry per completed batch visible in /metrics/batches; "
                    "query a sample at /diagnostics/batches/{epoch}/{batch_index}"
                    "/samples/{sample_id}.",
        }

    @app.get("/diagnostics/batches/{epoch}/{batch_index}")
    def diagnostic_batch(
        epoch: Annotated[int, Path(ge=1)],
        batch_index: Annotated[int, Path(ge=0)],
    ) -> dict:
        """Full frozen diagnostic for one completed batch (all samples)."""
        resolved, error = _resolve_completed_batch(epoch, batch_index)
        if error is not None:
            return error
        record, artifact = resolved  # type: ignore[misc]
        return _batch_diagnostic_body(record, artifact)

    def serve_sample(epoch: int, batch_index: int, sample_id: str) -> dict:
        """Single-sample diagnostic core shared by the path and query routes.

        Returns the take-time label plus the CE at the pre-first-update
        checkpoint and every post-update checkpoint of the batch's joint
        whole-batch training, frozen at training time; or a structured 404.
        """
        resolved, error = _resolve_completed_batch(epoch, batch_index)
        if error is not None:
            return error
        record, artifact = resolved  # type: ignore[misc]

        if sample_id not in artifact["sample_ids"]:
            locations = _sample_locations(sample_id)
            if sample_id not in dataset.sample_ids:
                return _diagnostic_error(
                    404, "unknown_sample",
                    f"unknown sample_id {sample_id!r}: it is not in the loaded "
                    f"dataset ({len(dataset.order)} samples); see GET /samples.",
                    epoch=epoch, batch_index=batch_index, sample_id=sample_id,
                    batch_sample_ids=list(artifact["sample_ids"]),
                    sample_locations=locations,
                )
            return _diagnostic_error(
                404, "sample_not_in_batch",
                f"sample {sample_id} is not a member of epoch {epoch} "
                f"batch_index {batch_index}. This batch uses: "
                f"{artifact['sample_ids']}. Query one of those ids, or query "
                "the batch that actually contains the sample "
                "(sample_locations below).",
                epoch=epoch, batch_index=batch_index, sample_id=sample_id,
                batch_sample_ids=list(artifact["sample_ids"]),
                sample_locations=locations,
            )

        return _sample_diagnostic_body(record, artifact, sample_id)

    @app.get(
        "/diagnostics/batches/{epoch}/{batch_index}/samples/{sample_id}",
    )
    def diagnostic_sample(
        epoch: Annotated[int, Path(ge=1)],
        batch_index: Annotated[int, Path(ge=0)],
        sample_id: str,
    ) -> dict:
        """Single-sample diagnostic via path coordinates."""
        return serve_sample(epoch, batch_index, sample_id)

    @app.get("/diagnostics/sample")
    def diagnostic_sample_by_query(
        epoch: Annotated[int, Query(ge=1)],
        batch_index: Annotated[int, Query(ge=0)],
        sample_id: str = Query(min_length=1),
    ) -> dict:
        """Single-sample diagnostic via query coordinates.

        Alias of ``/diagnostics/batches/{epoch}/{batch_index}/samples/{sample_id}``
        for ``curl '/diagnostics/sample?epoch=1&batch_index=1&sample_id=s0014'``.
        """
        return serve_sample(epoch, batch_index, sample_id)

    return app


app = create_app(Settings.from_env())
