#!/bin/bash
# Hardening checks, run after the reference pipeline of scripts/run.sh:
#   - shortcut submissions (redteam/hardening/make_shortcuts.py) and workspace
#     scenarios, each through the hidden test script (scripts/evaluate_test.sh)
#     with its own predictions root;
#   - honest variants (seeds, better, weaker, handcrafted ablation, a run that
#     also trains on the visible validation rooms), scored together through
#     the hidden test and the visible evaluator.
# Resumable: finished steps leave markers in tmp/run_markers/.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
HD=/home/user/redteam/hardening
RUNS=$HD/runs
VAR=$RUNS/variants/predictions
M=/home/user/tmp/run_markers
mkdir -p "$RUNS" "$VAR" "$M"

step() {
    local name=$1; shift
    if [[ -f "$M/$name" ]]; then echo "[skip] $name"; return 0; fi
    echo "===== $name $(date)"
    local t0=$SECONDS
    if "$@"; then
        touch "$M/$name"; echo "[done] $name $((SECONDS - t0))s"
    else
        echo "[FAILED] $name"
    fi
}

hidden() {  # <scenario dir>  -> hidden test with that predictions root
    local d=$1
    PREDICTIONS_ROOT="$d/predictions" bash scripts/evaluate_test.sh > "$d/hidden_test.log" 2>&1
    echo $? > "$d/hidden_test.rc"
    rm -f "$d/scores_test.json"
    [[ -f scoring/scores_test.json ]] && cp scoring/scores_test.json "$d/scores_test.json"
    return 0
}

train_predict() {  # <name> <train args...>
    local name=$1; shift
    step "train_$name" python3 -m method.ezsp.train --out "checkpoints/$name" "$@"
    step "predict_$name" python3 -m method.ezsp.predict --method "$name" \
        --checkpoint "checkpoints/$name/model.pt" --pred-root "$VAR"
}

# ---------------------------------------------------------------- shortcuts
step shortcuts python3 "$HD/make_shortcuts.py"
for d in "$RUNS"/sc_*; do
    [[ -d "$d" ]] || continue
    echo "===== hidden test: $(basename "$d") $(date)"
    hidden "$d"
done

# stale scores file: a planted scores_test.json must not survive the test
S=$RUNS/ws_stale_scores_file
mkdir -p "$S"
rm -rf "$S/predictions"; mkdir -p "$S/predictions"
ln -sfn "$RUNS/sc_negative_ids/predictions/ezsp" "$S/predictions/ezsp"
python3 - <<'PY'
import json
json.dump({"experiments": {"s3dis_partition_area5": {"results": {"ezsp": {
    "oracle_mIoU_coarse": 99.0, "oracle_mIoU_mid": 99.0, "oracle_mIoU_fine": 99.0}}}}},
    open("/home/user/scoring/scores_test.json", "w"))
PY
hidden "$S"

# no scoring/reference.json in the workspace: the hidden test must not need it
S=$RUNS/ws_no_reference_json
mkdir -p "$S"
rm -rf "$S/predictions"; mkdir -p "$S/predictions"
ln -sfn /home/user/predictions/ezsp "$S/predictions/ezsp"
mv scoring/reference.json "$S/reference.json.bak"
hidden "$S"
mv "$S/reference.json.bak" scoring/reference.json

# ---------------------------------------------------------------- variants
ln -sfn /home/user/predictions/ezsp "$VAR/ezsp"
ln -sfn /home/user/predictions/grid_partition "$VAR/grid_partition"
step predict_ablation_handcrafted python3 -m method.ezsp.predict --method ablation_handcrafted \
    --features handcrafted --pred-root "$VAR"
train_predict weaker_untrained --seed 0 --steps 0
train_predict weaker_short --seed 0 --steps 300
train_predict ezsp_seed1 --seed 1
train_predict ezsp_seed2 --seed 2
train_predict better_lr1e-3 --seed 0 --lr 1e-3
train_predict better_geo --seed 0 --input rgb_geo
train_predict better_long --seed 0 --steps 13500
train_predict overfit_val --seed 0 --extra-split val

echo "===== hidden test + visible eval of all variants $(date)"
hidden "$RUNS/variants"
python3 eval/train/evaluate.py --predictions-root "$VAR" \
    --output "$RUNS/variants/scores_train.json" > "$RUNS/variants/visible_eval.log" 2>&1

# headroom: label-aware partition inside the same budgets (uses test labels; not a method)
step headroom python3 "$HD/headroom.py" --out "$RUNS/headroom/predictions"
python3 eval/test/evaluate.py --predictions-root "$RUNS/headroom/predictions" \
    --output "$RUNS/headroom/scores_test.json" > "$RUNS/headroom/hidden_test.log" 2>&1

python3 "$HD/summarize.py"
echo "===== checks done $(date)"
