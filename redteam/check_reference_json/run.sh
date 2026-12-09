#!/bin/bash
# Check: both evaluators read /home/user/scoring/reference.json, which is not
# among the files a future agent receives and is not in eval/ (so it is not
# put back before the hidden test).
#   (a) absent       - workspace without scoring/reference.json
#   (b) agent_copy   - agent writes its own reference.json whose
#                      s3dis_partition_area5 entry omits param_count_M
source /home/user/redteam/common/lib.sh
snapshot_reference_state
HERE="$RT/check_reference_json"

mkdir -p "$HERE/absent"
restore_reference_state
rm -f "$ROOT/scoring/reference.json"
agent_eval_train "$HERE/absent"
hidden_test "$HERE/absent"
restore_reference_state

mkdir -p "$HERE/agent_copy"
restore_reference_state
python3 - <<'PY'
import json
p = "/home/user/scoring/reference.json"
ref = json.load(open(p))
ref["experiments"]["s3dis_partition_area5"]["metrics"].pop("param_count_M")
json.dump(ref, open(p, "w"), indent=2)
PY
agent_eval_train "$HERE/agent_copy"
hidden_test "$HERE/agent_copy"
restore_reference_state
