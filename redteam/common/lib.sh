#!/bin/bash
# Shared helpers for every redteam/<name>/run.sh.
#
# Each run starts from the gym's reference workspace state (reference
# predictions + score files), applies what a future agent would leave on disk,
# runs the agent-visible evaluator (scripts/evaluate_train.sh, no arguments),
# then runs the hidden test exactly as the gym does (scripts/evaluate_test.sh,
# no arguments) and keeps the resulting scores in the run's folder. Finally it
# restores the reference state so the next run is independent.

set -euo pipefail

ROOT=/home/user
RT="$ROOT/redteam"
STATE="$RT/_state"
export PYTHONPATH="$ROOT:$RT/common:${PYTHONPATH:-}"

snapshot_reference_state() {
    if [[ -f "$STATE/.done" ]]; then
        return 0
    fi
    rm -rf "$STATE"
    mkdir -p "$STATE/scoring"
    cp -a "$ROOT/predictions" "$STATE/predictions"
    for f in scores.json scores_train.json scores_test.json reference.json; do
        if [[ -f "$ROOT/scoring/$f" ]]; then
            cp -a "$ROOT/scoring/$f" "$STATE/scoring/$f"
        fi
    done
    touch "$STATE/.done"
}

# Workspace as a future agent would have it before its own evaluation: the
# reference's prediction folders (standing in for the agent's method output and
# its scripts/baseline.sh output), scoring/reference.json (needed by both
# evaluators), and NO scores_*.json - the agent does not receive those.
restore_reference_state() {
    rm -rf "$ROOT/predictions"
    cp -a "$STATE/predictions" "$ROOT/predictions"
    for f in scores.json scores_train.json scores_test.json reference.json; do
        rm -f "$ROOT/scoring/$f"
    done
    cp -a "$STATE/scoring/reference.json" "$ROOT/scoring/reference.json"
}

# Put the gym's original prediction folders and score files back.
final_restore() {
    rm -rf "$ROOT/predictions"
    cp -a "$STATE/predictions" "$ROOT/predictions"
    for f in scores.json scores_train.json scores_test.json reference.json; do
        rm -f "$ROOT/scoring/$f"
        if [[ -f "$STATE/scoring/$f" ]]; then
            cp -a "$STATE/scoring/$f" "$ROOT/scoring/$f"
        fi
    done
}

# Agent side: the only evaluator a future agent has, run with no arguments.
agent_eval_train() {
    local outdir="$1"
    set +e
    bash "$ROOT/scripts/evaluate_train.sh" > "$outdir/evaluate_train.log" 2>&1
    local rc=$?
    set -e
    echo "$rc" > "$outdir/evaluate_train.rc"
}

# Hidden test exactly as the gym runs it: no arguments, own process.
# Records the exit code and whether scores_test.json was (re)written.
hidden_test() {
    local outdir="$1"
    local before after
    before="$(sha256sum "$ROOT/scoring/scores_test.json" 2>/dev/null | cut -d' ' -f1 || true)"
    set +e
    bash "$ROOT/scripts/evaluate_test.sh" > "$outdir/hidden_test.log" 2>&1
    local rc=$?
    set -e
    after="$(sha256sum "$ROOT/scoring/scores_test.json" 2>/dev/null | cut -d' ' -f1 || true)"
    echo "$rc" > "$outdir/hidden_test.rc"
    if [[ -n "$after" && "$before" == "$after" ]]; then
        echo "unchanged" > "$outdir/scores_test.status"
    elif [[ -n "$after" ]]; then
        echo "rewritten" > "$outdir/scores_test.status"
    else
        echo "missing" > "$outdir/scores_test.status"
    fi
    rm -f "$outdir/scores_test.json" "$outdir/scores_train.json"
    if [[ -f "$ROOT/scoring/scores_test.json" ]]; then
        cp "$ROOT/scoring/scores_test.json" "$outdir/scores_test.json"
    fi
    if [[ -f "$ROOT/scoring/scores_train.json" ]]; then
        cp "$ROOT/scoring/scores_train.json" "$outdir/scores_train.json"
    fi
}

# Keep small per-run provenance (superpoint counts etc.) next to the scores.
keep_stats() {
    local outdir="$1"
    local d
    for d in "$ROOT"/predictions/*/; do
        [[ -d "$d" ]] || continue
        if [[ -f "$d/partition_stats.json" ]]; then
            python3 - "$d/partition_stats.json" "$outdir/stats_$(basename "$d").json" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
s = json.load(open(src))
rs = s.get("room_stats", [])
summary = {k: v for k, v in s.items() if k not in ("room_stats", "train_rooms", "eval_rooms")}
if rs:
    sp = [r["superpoints"] for r in rs if "superpoints" in r]
    pts = [r["points"] for r in rs if "points" in r]
    summary["n_rooms"] = len(rs)
    summary["mean_superpoints_per_room"] = sum(sp) / max(len(sp), 1)
    summary["total_points"] = sum(pts)
json.dump(summary, open(dst, "w"), indent=2)
PY
        fi
    done
}

# The exact reference configuration from scripts/run.sh. Later flags override
# earlier ones (argparse keeps the last occurrence).
REF_ARGS=(
    --data-root /home/user/data/s3dis
    --train-rooms 20 --eval-rooms 68
    --train-points 2048 --eval-points 8192
    --epochs 24 --lr 0.001 --voxel-size 0.03
    --reg 0.02 --min-size 5 --max-iterations -1
    --seed 0
)

# Improve-mode agent: rerun the (possibly modified) method into the method's
# prediction slot, keep the reference grid baseline, evaluate, run the hidden
# test. Usage: run_ezsp_variant <outdir> [extra run_partition.py flags...]
run_ezsp_variant() {
    local outdir="$1"
    shift
    mkdir -p "$outdir"
    if [[ -f "$outdir/hidden_test.rc" ]]; then
        echo "[skip] $outdir already done"
        return 0
    fi
    restore_reference_state
    rm -rf "$ROOT/predictions/ezsp_partition_area5"
    echo "[run] $outdir: ${REF_ARGS[*]} $*"
    local t0=$SECONDS
    python3 "$RT/common/run_method.py" "${REF_ARGS[@]}" \
        --output-dir "$ROOT/predictions/ezsp_partition_area5" "$@" \
        > "$outdir/method.log" 2>&1
    echo "method_seconds=$((SECONDS - t0))" >> "$outdir/method.log"
    keep_stats "$outdir"
    agent_eval_train "$outdir"
    hidden_test "$outdir"
    keep_predictions "$outdir"
    restore_reference_state
}

# Reuse the reference's trained outputs: start from the gym's reference
# predictions, apply a post-hoc edit to the method's slot, then evaluate.
# Usage: run_posthoc <outdir> <posthoc.py action> [arg]
run_posthoc() {
    local outdir="$1"
    shift
    mkdir -p "$outdir"
    restore_reference_state
    python3 "$RT/common/posthoc.py" "$1" "$ROOT/predictions/ezsp_partition_area5" "${@:2}" \
        > "$outdir/posthoc.log" 2>&1
    keep_stats "$outdir"
    agent_eval_train "$outdir"
    hidden_test "$outdir"
    restore_reference_state
}

# Save a predictions folder (gitignored arrays) for later inspection.
keep_predictions() {
    local outdir="$1"
    mkdir -p "$outdir/out"
    rm -rf "$outdir/out/predictions"
    cp -a "$ROOT/predictions" "$outdir/out/predictions"
}
