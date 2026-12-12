#!/bin/bash
set -euo pipefail
cd /root/t007-formal-r0.ofH9PE6y
deps=/root/t007-cuda-v007-20261212-01/deps
python_bin=/root/miniconda3/bin/python
export PYTHONPATH="$PWD:$deps"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run_id="p02-t007-r0-$(date -u +%Y%m%dT%H%M%SZ)"
run_dir="$PWD/research/runs/$run_id"
mkdir -p "$PWD/research/runs"
mkdir "$run_dir"
printf '%s\n' "$run_dir"
cp "$0" "$run_dir/execute.sh"
cp source-files.txt "$run_dir/source-files.txt"
printf '%s\n' 70b657aacfa39fd06cb660ea080855057bd32cc3 > "$run_dir/source-commit.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$run_dir/device.csv"
"$python_bin" -c 'import numpy, pandas, psutil, pyarrow, torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))' > "$run_dir/environment.txt"
common=(--run-dir "$run_dir" --run-id "$run_id" --dataset r0 --purpose formal --device cuda)
run_stage() {
    local stage=$1
    local rc=0
    "$python_bin" -m benchmark.multivariate_time_series.published_graph_comparison "$stage" "${common[@]}" > "$run_dir/$stage.stdout.json" 2> "$run_dir/$stage.stderr.log" || rc=$?
    printf '%s %s\n' "$stage" "$rc" | tee -a "$run_dir/exit-codes.txt"
    return "$rc"
}
run_stage preflight
run_stage cost-sample
