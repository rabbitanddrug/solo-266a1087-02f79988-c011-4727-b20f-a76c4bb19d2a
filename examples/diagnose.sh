#!/usr/bin/env bash
# Runnable example for the per-sample diagnostic API.
#
# Scenario: the batch mean loss is falling, but the trainer wants to know
# whether a specific scratch sample (s0014, deliberately mislabeled in the
# built-in dataset) had its per-sample cross-entropy go UP. This script:
#
#   1. waits for the service and opens a fresh epoch for deterministic coords;
#   2. trains batches 0 and 1 (s0014 lives in zero-based batch_index=1);
#   3. queries GET /diagnostics/batches/{epoch}/1/samples/s0014 and prints
#      the take-time label plus the CE at the pre-first-update checkpoint
#      and after every update;
#   4. verifies the endpoint mean rounds to the batch record loss;
#   5. corrects s0014 and re-queries the OLD curve -- it must be unchanged;
#   6. shows the structured reasons for an unfinished batch and a sample
#      that is not in the requested batch.
#
# Prereqs: the service is running, e.g. `docker compose up --build`
# (or a local uvicorn on :8000), plus `curl` and `jq`.
# Usage:   ./examples/diagnose.sh [BASE_URL]     (default http://localhost:8000)
set -euo pipefail

BASE="${1:-http://localhost:8000}"
C="curl -sS"
SAMPLE="s0014"
BATCH_IDX=1

step() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31mCHECK FAILED: %s\033[0m\n' "$*" >&2; exit 1; }

command -v jq >/dev/null || fail "jq is required (apt install jq / brew install jq)"
command -v curl >/dev/null || fail "curl is required"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

# ---- 0. wait for the service ------------------------------------------------
step "0. waiting for $BASE/health"
for i in $(seq 1 60); do
  if $C --fail "$BASE/health" >/dev/null 2>&1; then
    echo "service is up"; break
  fi
  sleep 1
  [ "$i" = 60 ] && fail "service not reachable at $BASE (start it with: docker compose up --build)"
done

$C "$BASE/config" | jq '{batch_size, lr, inner_epochs, read_delay_ms, valid_labels}'

# ---- 1. fresh epoch so coordinates are deterministic -----------------------
step "1. open a fresh epoch (same file order) and train batches 0 and 1"
RESET="$($C -X POST "$BASE/train/reset")"
EPOCH="$(printf '%s' "$RESET" | jq -r '.epoch')"
echo "using epoch $EPOCH (reset response: $(printf '%s' "$RESET" | jq -c '{epoch, next_batch_index, batches_total}'))"

B0="$($C -X POST "$BASE/train/next-batch")"
B1="$($C -X POST "$BASE/train/next-batch")"
printf '%s' "$B1" | jq '{epoch, batch_index, wait_ms, loss, sample_ids, s0014_label_used: .labels_used.s0014}'
printf '%s' "$B1" | jq -e --arg s "$SAMPLE" '.sample_ids | index($s)' >/dev/null \
  || fail "$SAMPLE is not in batch_index=$BATCH_IDX (dataset/batch_size mismatch)"

# ---- 2. single-sample diagnostic --------------------------------------------
step "2. diagnostic for $SAMPLE in epoch $EPOCH batch_index $BATCH_IDX"
SINGLE="$($C "$BASE/diagnostics/batches/$EPOCH/$BATCH_IDX/samples/$SAMPLE")"
printf '%s' "$SINGLE" | jq '{
  epoch, batch_index, sample_id, label_used, label_version, frozen,
  inner_steps: .training.inner_steps,
  checkpoints: (.curve | length),
  first_checkpoint: .curve[0].point,
  last_checkpoint: .curve[-1].point,
  endpoint: .endpoint
}'

echo "--- per-checkpoint cross-entropy of $SAMPLE (shared whole-batch weights)"
printf '%s' "$SINGLE" | jq -r '.curve[] | "  step \(.step) | \(.point) | CE=\(.cross_entropy)"'

FIRST_CE="$(printf '%s' "$SINGLE" | jq -r '.curve[0].cross_entropy')"
LAST_CE="$(printf '%s' "$SINGLE" | jq -r '.curve[-1].cross_entropy')"
DIR="$(printf '%s' "$SINGLE" | jq -r 'if .curve[-1].cross_entropy > .curve[0].cross_entropy then "WENT UP" else "went down/flat" end')"
echo "=> $SAMPLE CE: before-first-update=$FIRST_CE -> final=$LAST_CE ($DIR);"
echo "   the batch mean loss kept its own trajectory in the batch record."

# Structural checks on the single-sample answer.
N_STEPS="$(printf '%s' "$SINGLE" | jq -r '.training.inner_steps')"
N_POINTS="$(printf '%s' "$SINGLE" | jq -r '.curve | length')"
[ "$N_POINTS" -eq "$((N_STEPS + 1))" ] || fail "expected $((N_STEPS+1)) checkpoints, got $N_POINTS"
printf '%s' "$SINGLE" | jq -e '.curve[0].point == "before_first_update"' >/dev/null || fail "missing pre-update checkpoint"
printf '%s' "$SINGLE" | jq -e --arg n "$N_STEPS" '.curve[-1].point == ("after_update_" + $n)' >/dev/null \
  || fail "last checkpoint name mismatch"
printf '%s' "$SINGLE" | jq -e '.endpoint.matches_batch_record == true' >/dev/null \
  || fail "single-sample endpoint mean does not reconcile with batch record"

# ---- 3. batch-level diagnostic + reconciliation invariant -------------------
step "3. full batch diagnostic: mean of all endpoint CEs vs /metrics/batches loss"
BATCHD="$($C "$BASE/diagnostics/batches/$EPOCH/$BATCH_IDX")"
REC_LOSS="$(printf '%s' "$B1" | jq -r '.loss')"
printf '%s' "$BATCHD" | jq '{
  epoch, batch_index, labels_used,
  reconciliation: .endpoint_reconciliation
}'
ROUND_MEAN="$(printf '%s' "$BATCHD" | jq -r '.endpoint_reconciliation.mean_loss_rounded_6')"
MATCH="$(printf '%s' "$BATCHD" | jq -r '.endpoint_reconciliation.matches_batch_record')"
[ "$MATCH" = "true" ] || fail "reconciliation flag false"
[ "$ROUND_MEAN" = "$REC_LOSS" ] || fail "rounded mean $ROUND_MEAN != batch record loss $REC_LOSS"
echo "OK: mean of the 8 final per-sample CEs rounded to 6 decimals = $ROUND_MEAN == batch loss $REC_LOSS"

# The independent replay proof lives in tests/test_diagnostics.py; here we
# just show the shared weight trajectory is embedded in every checkpoint.
echo "shared weights at final checkpoint (all 8 samples updated them together):"
printf '%s' "$BATCHD" | jq -c '.checkpoints[-1] | {step, point, weights, bias}'

# ---- 4. correction AFTER training -> old curve must be frozen --------------
step "4. correct $SAMPLE now; re-query the OLD curve (must be identical)"
OLD_LABEL="$(printf '%s' "$SINGLE" | jq -r '.label_used')"
NEW_LABEL=$((1 - OLD_LABEL))
echo "old take-time label=$OLD_LABEL; applying correction -> label=$NEW_LABEL"
$C -X POST "$BASE/corrections" -H 'Content-Type: application/json' \
  -d "{\"corrections\":[{\"sample_id\":\"$SAMPLE\",\"label\":$NEW_LABEL}]}" | jq .
echo "current label store: $($C "$BASE/labels/$SAMPLE" | jq -c .)"

printf '%s' "$SINGLE" > "$TMP_DIR/before.json"
SINGLE2="$($C "$BASE/diagnostics/batches/$EPOCH/$BATCH_IDX/samples/$SAMPLE")"
printf '%s' "$SINGLE2" > "$TMP_DIR/after.json"
if diff -u <(jq -S . "$TMP_DIR/before.json") <(jq -S . "$TMP_DIR/after.json") >/dev/null; then
  echo "OK: old diagnostic response is byte-for-byte identical after the correction"
else
  diff -u <(jq -S . "$TMP_DIR/before.json") <(jq -S . "$TMP_DIR/after.json") || true
  fail "old curve changed after label correction"
fi
FROZEN_LABEL="$(printf '%s' "$SINGLE2" | jq -r '.label_used')"
[ "$FROZEN_LABEL" = "$OLD_LABEL" ] || fail "frozen label changed: $OLD_LABEL -> $FROZEN_LABEL"

# ---- 5. error reasons -------------------------------------------------------
step "5. uncompleted batch and sample-not-in-batch report explicit reasons"
echo "--- GET /diagnostics/batches/$EPOCH/2 (batch 2 not trained in this run)"
RESP="$($C -sS -w '\n%{http_code}' "$BASE/diagnostics/batches/$EPOCH/2")"
CODE="${RESP##*$'\n'}"; JSON_BODY="${RESP%$'\n'*}"
echo "HTTP $CODE"
printf '%s' "$JSON_BODY" | jq -c '{error, reason, current_progress}'

echo "--- GET sample $SAMPLE against batch 0 (it belongs to batch $BATCH_IDX)"
$C -sS "$BASE/diagnostics/batches/$EPOCH/0/samples/$SAMPLE" \
  | jq '{error, reason, batch_sample_ids, sample_locations}'

echo "--- GET an unknown sample"
RESP="$($C -sS -w '\n%{http_code}' "$BASE/diagnostics/batches/$EPOCH/1/samples/s9999")"
CODE="${RESP##*$'\n'}"; JSON_BODY="${RESP%$'\n'*}"
echo "HTTP $CODE"
printf '%s' "$JSON_BODY" | jq -c '{error, reason}'

# ---- 6. discoverability -----------------------------------------------------
step "6. GET /diagnostics/available (same coordinates as /metrics/batches)"
$C "$BASE/diagnostics/available" | jq .

step "ALL DIAGNOSTIC EXAMPLE CHECKS PASSED"
echo "Try also: curl '$BASE/diagnostics/batches/$EPOCH/$BATCH_IDX' |"
echo "  jq --arg s '$SAMPLE' '.checkpoints[] | {step, point, ce: .cross_entropy[\$s]}'"
