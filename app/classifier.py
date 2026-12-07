"""Small binary classifier (logistic regression, SGD) trained batch by batch.

``partial_fit`` runs ``inner_epochs`` gradient steps over one whole batch and
returns the post-training mean cross-entropy (the number recorded in
``/metrics/batches``).

``fit_batch_trace`` is the diagnostic-aware entry point: it performs the
*same* updates and additionally freezes, at every checkpoint -- before the
first update and after each update -- the per-sample cross-entropy evaluated
at the shared weights of that checkpoint. Every update uses the gradients of
the whole batch, so even a single-sample curve reflects the joint weight
changes of batch training (a sample is never scored against an isolated
update path).
"""
from __future__ import annotations

import threading

import numpy as np


class LogisticClassifier:
    def __init__(self, n_features: int, lr: float = 0.5, inner_epochs: int = 25,
                 feature_names: list[str] | None = None) -> None:
        self._lock = threading.Lock()
        self._w = np.zeros(n_features, dtype=float)
        self._b = 0.0
        self._lr = lr
        self._inner_epochs = inner_epochs
        self._feature_names = feature_names or [f"f{i}" for i in range(n_features)]
        self._batches_trained = 0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _per_sample_ce(Xa: np.ndarray, ya: np.ndarray,
                       w: np.ndarray, b: float) -> np.ndarray:
        """Per-sample binary cross-entropy at ``(w, b)``.

        Probabilities are clipped exactly as in the reported batch loss so
        that the final checkpoint's mean is the batch record's loss up to
        the recorded rounding.
        """
        p = LogisticClassifier._sigmoid(Xa @ w + b)
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -(ya * np.log(p) + (1.0 - ya) * np.log(1.0 - p))

    @property
    def lr(self) -> float:
        return self._lr

    @property
    def inner_epochs(self) -> int:
        return self._inner_epochs

    def fit_batch_trace(self, X: list[list[float]], y: list[int]) -> dict:
        """Train one batch and capture the full per-sample CE trajectory.

        Returns a dict with:
          * ``loss`` -- mean final per-sample CE (full float precision);
            this is the value the metrics registry rounds into the batch
            record (6 decimals);
          * ``checkpoints`` -- one entry per checkpoint, aligned row-by-row
            with ``X`` (and hence with the caller's sample-id order):
            step 0 is the state *before the first update* (weights carried
            over from earlier batches); step ``k`` is the state immediately
            after the k-th whole-batch gradient update. Each entry carries
            ``cross_entropy`` (one float per row) plus the shared
            ``weights``/``bias`` at that checkpoint for audit/recomputation.
        """
        Xa = np.asarray(X, dtype=float)
        ya = np.asarray(y, dtype=float)
        n = len(ya)
        checkpoints: list[dict] = []

        with self._lock:
            # Checkpoint 0: before any update of this batch.
            ce0 = self._per_sample_ce(Xa, ya, self._w, self._b)
            checkpoints.append(
                {
                    "step": 0,
                    "point": "before_first_update",
                    "cross_entropy": [float(v) for v in ce0],
                    "weights": [float(v) for v in self._w],
                    "bias": float(self._b),
                }
            )

            for step in range(1, self._inner_epochs + 1):
                # Gradient uses the unclipped sigmoid -- identical to the
                # original training loop.
                p = self._sigmoid(Xa @ self._w + self._b)
                g = p - ya
                self._w -= self._lr * (Xa.T @ g) / n
                self._b -= self._lr * float(g.mean())

                ce = self._per_sample_ce(Xa, ya, self._w, self._b)
                checkpoints.append(
                    {
                        "step": step,
                        "point": f"after_update_{step}",
                        "cross_entropy": [float(v) for v in ce],
                        "weights": [float(v) for v in self._w],
                        "bias": float(self._b),
                    }
                )

            final_ce = np.asarray(
                [cp["cross_entropy"] for cp in checkpoints if cp["step"] == self._inner_epochs][0],
                dtype=float,
            )
            loss = float(final_ce.mean())
            self._batches_trained += 1

        return {"loss": loss, "checkpoints": checkpoints}

    def partial_fit(self, X: list[list[float]], y: list[int]) -> float:
        """Train one batch and return the post-training mean CE."""
        return self.fit_batch_trace(X, y)["loss"]

    def state(self) -> dict:
        with self._lock:
            return {
                "weights": {
                    name: round(float(w), 6)
                    for name, w in zip(self._feature_names, self._w)
                },
                "bias": round(self._b, 6),
                "batches_trained": self._batches_trained,
            }
