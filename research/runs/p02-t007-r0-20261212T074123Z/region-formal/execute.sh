#!/usr/bin/env bash
set -euo pipefail
cd /root/t007-formal-r0.ofH9PE6y
run_id=p02-t007-r0-20261212T074123Z
batch_dir="$PWD/research/runs/$run_id"
run_dir="$batch_dir/region"
prior_dir="$batch_dir/region-pre-d058"
source_commit=212a26f03936e91238792c1d9cbfbf51d94c6822
source_file=benchmark/multivariate_time_series/published_graph_comparison/stages.py
source_blob=c6f34d6a66e2383da8d9c522732a7cf21dfa392f
candidate="$1"
python_bin=/root/miniconda3/bin/python
deps=/root/t007-cuda-v007-20261212-01/deps
export PYTHONPATH="$PWD:$deps"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8

test ! -e "$prior_dir"
test -z "$(find "$run_dir/fits" "$run_dir/cost" -type f -print -quit)"
test "$(sha256sum "$batch_dir/ledger.json" | cut -d' ' -f1)" = d9997a8cb87de7c36940e7c0680bffbdbe52a30c60966c0f33a801067849b33d
test "$(git hash-object "$candidate")" = "$source_blob"
while read -r expected path; do
    test "$(git hash-object "$path")" = "$expected"
done < "$run_dir/source-files.txt"
awk '$2 !~ /\/ledger\.json$/' "$run_dir/r0-input-sha256.txt" | sha256sum --check -
"$python_bin" -c 'import numpy, pandas, psutil, pyarrow, torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'

mv "$candidate" "$source_file"
mv "$run_dir" "$prior_dir"
mkdir "$run_dir"
cp "$0" "$run_dir/execute.sh"
awk -v path="$source_file" -v blob="$source_blob" '$2 == path { $1 = blob } { print }' \
    "$prior_dir/source-files.txt" > "$run_dir/source-files.txt"
printf '%s\n' "$source_commit" > "$run_dir/source-commit.txt"
sha256sum "$batch_dir/ledger.json" "$batch_dir/run.json" "$batch_dir/preflight.json" \
    "$batch_dir/cost/decision-r0.json" "$batch_dir/validation/admission.json" \
    "$batch_dir/report/report.json" "$batch_dir/recompute.json" > "$run_dir/preceding-input-sha256.txt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$run_dir/device.csv"
"$python_bin" -c 'import numpy, torch, platform; print(platform.platform(), numpy.__version__, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))' > "$run_dir/environment.txt"

common=(--run-dir "$batch_dir" --run-id "$run_id" --dataset region --purpose formal --device cuda)
run_stage() {
    local stage=$1
    local rc=0
    "$python_bin" -m benchmark.multivariate_time_series.published_graph_comparison \
        "$stage" "${common[@]}" > "$run_dir/$stage.stdout.json" 2> "$run_dir/$stage.stderr.log" || rc=$?
    printf '%s %s\n' "$stage" "$rc" | tee -a "$run_dir/exit-codes.txt"
    return "$rc"
}

run_stage preflight
run_stage cost-sample
find "$run_dir/fits" -name last.pt -type f -exec sha256sum {} + > "$run_dir/checkpoint-sha256.txt"
