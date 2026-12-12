set -euo pipefail
cd /root/t007-formal-r0.ofH9PE6y
d="$PWD/research/runs/p02-t007-r0-20261212T074123Z"
export PYTHONPATH="$PWD:/root/t007-cuda-v007-20261212-01/deps" PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
common=(--run-dir "$d" --run-id p02-t007-r0-20261212T074123Z --dataset r0 --purpose formal --device cuda)
run_stage() {
    local stage=$1 rc=0
    shift
    /root/miniconda3/bin/python -m benchmark.multivariate_time_series.published_graph_comparison "$stage" "${common[@]}" "$@" > "$d/$stage.stdout.json" 2> "$d/$stage.stderr.log" || rc=$?
    printf '%s %s\n' "$stage" "$rc" | tee -a "$d/exit-codes.txt"
    return "$rc"
}
run_stage validate
ridge="$d/p01-r0-sharedridge-002.tar.gz"
if [[ ! -f "$ridge" ]]; then
    curl -fsSL --retry 2 --max-time 120 https://raw.githubusercontent.com/Excavator-13/benchmark/70b657aacfa39fd06cb660ea080855057bd32cc3/research/archives/p01-r0-sharedridge-002.tar.gz -o "$ridge.part"
    test "$(git hash-object "$ridge.part")" = a31ed7bcd960bce3a149531bb922d7917ca01550
    mv "$ridge.part" "$ridge"
fi
test "$(git hash-object "$ridge")" = a31ed7bcd960bce3a149531bb922d7917ca01550
run_stage report --baselines "$ridge"
run_stage recompute
