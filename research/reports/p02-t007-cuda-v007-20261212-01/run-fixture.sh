#!/usr/bin/env bash
set -euo pipefail

work_dir=${1:?Usage: bash run-fixture.sh WORK_DIR}
python_bin=${T007_PYTHON:-/root/miniconda3/bin/python}
run_id=p02-t007-cuda-v007-20261212-01
run_dir="$work_dir/run"
evidence_dir="$work_dir/evidence"
fixture_dir="$work_dir/fixture"
condition=r0-published-a1-s0-a
checkpoint="$run_dir/fits/$condition/last.pt"

cd "$work_dir/api-files"
export PYTHONPATH="$PWD:$PWD/benchmark/multivariate_time_series/tests:$work_dir/deps"
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if [[ ${2:-} != --check-only ]]; then
mkdir "$evidence_dir"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$evidence_dir/device.csv"
"$python_bin" - "$fixture_dir" > "$evidence_dir/fixture.json" <<'PY'
import json
from pathlib import Path
import sys

import numpy
import pandas
import psutil
import pyarrow
import torch
import t007_fixtures

fixture = t007_fixtures.build_fixture(Path(sys.argv[1]), nodes=8)
print(json.dumps({
    "inputs": {key: str(fixture[key]) for key in ("demand", "graph", "coverage")},
    "numpy": numpy.__version__,
    "pandas": pandas.__version__,
    "psutil": psutil.__version__,
    "pyarrow": pyarrow.__version__,
    "python": sys.version.split()[0],
    "torch": torch.__version__,
}, indent=2))
PY

mapfile -t paths < <("$python_bin" -c 'import json, sys; print(*json.load(open(sys.argv[1]))["inputs"].values(), sep="\n")' "$evidence_dir/fixture.json")
common=(
    --run-dir "$run_dir" --run-id "$run_id" --dataset r0
    --purpose development --device cuda --epochs 12 --node-chunk 4
    --data "${paths[0]}" --graph "${paths[1]}" --coverage "${paths[2]}"
)

run_stage() {
    local stage=$1
    shift
    local result=0
    "$python_bin" -m benchmark.multivariate_time_series.published_graph_comparison \
        "$stage" "${common[@]}" "$@" \
        > "$evidence_dir/$stage.stdout.json" 2> "$evidence_dir/$stage.stderr.log" || result=$?
    printf '%s %s\n' "$stage" "$result" | tee -a "$evidence_dir/exit-codes.txt"
    return "$result"
}

run_stage preflight
run_stage cost-sample
cp "$checkpoint" "$evidence_dir/published-epoch-10.pt"
cp "$run_dir/fits/$condition/summary.json" "$evidence_dir/published-epoch-10-summary.json"
run_stage resume --condition "$condition"
cp "$checkpoint" "$evidence_dir/published-epoch-12.pt"
cp "$run_dir/fits/$condition/summary.json" "$evidence_dir/published-epoch-12-summary.json"
fi

"$python_bin" - "$run_dir" "$evidence_dir" > "$evidence_dir/continuation-check.json" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from benchmark.multivariate_time_series.published_graph_comparison import engine

run_dir, evidence_dir = map(Path, sys.argv[1:])
preflight = json.loads((run_dir / "preflight.json").read_text())
probe = preflight["checks"]["probe"]
before_path = evidence_dir / "published-epoch-10.pt"
after_path = evidence_dir / "published-epoch-12.pt"
before = engine.load_checkpoint(before_path)
after = engine.load_checkpoint(after_path)
resume = json.loads((evidence_dir / "resume.stdout.json").read_text())["result"]
assert preflight["status"] == probe["status"] == "pass"
assert probe["device"].startswith("cuda") and probe["cuda_available"]
assert probe["deterministic_algorithms"] and probe["precision"] == "float32"
assert probe["graph_forward_backward_optimizer"]
assert before["identity_id"] == after["identity_id"]
assert before["identity"] == after["identity"]
assert before["epoch"] == 10 and after["epoch"] == 12
assert before["updates"] == 190 and after["updates"] == 228
assert len(before["history"]) == 10 and len(after["history"]) == 12
assert before["history"] == after["history"][:10]
assert resume["status"] == "completed" and resume["epoch"] == 12
assert resume["updates"] == 228
assert before["optimizer_state"]["state"] and after["optimizer_state"]["state"]

print(json.dumps({
    "status": "pass",
    "preflight_id": preflight["preflight_id"],
    "checkpoint_identity_id": before["identity_id"],
    "device": probe["device_name"],
    "epochs": [before["epoch"], after["epoch"]],
    "updates": [before["updates"], after["updates"]],
    "history_prefix_matches": True,
    "optimizer_state_present": True,
    "checkpoints": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (before_path, after_path)
    },
}, indent=2))
PY
