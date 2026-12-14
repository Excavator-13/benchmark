# P02-T007 云机 r0 预检与成本测量

本轮验证真实 r0 数据、发布图、保度打乱图和 CUDA 路径能否进入正式比较。通过预检后只采三条 10 轮样本，拿到成本判定后停止。训练条件、固定 400 轮预算、验证选模和测试边界见[冻结协议](t007-published-graph-protocol.md)。

## 准备云机

在云机准备干净的仓库检出，运行基准为 `70b657aacfa39fd06cb660ea080855057bd32cc3`。该版本包含真实需求 `dataset/demand/r0.parquet`、发布图 `dataset/graph/r0.parquet` 和冻结的 `r0-neighbors.npz` 覆盖证据。云机只有此前的小样例源码子集时，可用仓库读取权限另行完整检出。

```bash
git clone --branch xzs https://github.com/Excavator-13/benchmark.git ~/benchmark-t007
cd ~/benchmark-t007
git switch --detach 70b657aacfa39fd06cb660ea080855057bd32cc3
```

以下命令在仓库根目录的 Bash 中执行。默认复用 CUDA 小样例的解释器和依赖目录，可通过环境变量指定已有的等效位置。

```bash
set -euo pipefail
test "$(git rev-parse HEAD)" = 70b657aacfa39fd06cb660ea080855057bd32cc3
test -z "$(git status --porcelain)"

python_bin=${T007_PYTHON:-/root/miniconda3/bin/python}
deps=${T007_DEPS:-/root/t007-cuda-v007-20261212-01/deps}
export PYTHONPATH="$PWD:$deps"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
"$python_bin" -c 'import numpy, pandas, psutil, pyarrow, torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'

run_id="p02-t007-r0-$(date -u +%Y%m%dT%H%M%SZ)"
run_dir="$PWD/research/runs/$run_id"
mkdir "$run_dir"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$run_dir/device.csv"
common=(--run-dir "$run_dir" --run-id "$run_id" --dataset r0 --purpose formal --device cuda)

run_stage() {
    local stage=$1
    local rc=0
    "$python_bin" -m benchmark.multivariate_time_series.published_graph_comparison \
        "$stage" "${common[@]}" \
        > "$run_dir/$stage.stdout.json" 2> "$run_dir/$stage.stderr.log" || rc=$?
    printf '%s %s\n' "$stage" "$rc" | tee -a "$run_dir/exit-codes.txt"
    return "$rc"
}

printf '%s\n' "$run_dir"
run_stage preflight
run_stage cost-sample
```

## 停止与回传

- 预检退出码为 0 且 `preflight.json` 为 `pass` 时才进行采样。预检核对数据、图、掩码、DDS、CUDA 和资源门。
- 成本阶段测 seed 0/a 的自身、发布图 α=1、打乱图 seed 0 α=1。通过表示三条样本、单轨迹和 r0 总预算达标。后续续跑沿用同一批次、设备、参数和第 10 轮 checkpoint。
- 回传 run ID、各阶段退出码和 stdout/stderr、`run.json`、`preflight.json`、`cost/decision-r0.json`、`ledger.json`，以及失败时已有的 `pause.json` 或结构诊断。把已生成的 checkpoint 留在云机运行目录。用判定文件和最后完整轮明确停止位置。

命令及输入路径已对照归档实现。与 T006 r0 在数据和模型定义一致时，预测结果按 D047 有条件可比，成本采用本批实测。

2026-12-12 更新。首次真实执行中完整克隆超时，可复用经校验的 CUDA 源码子集，另补同一 Git 提交的三个真实 r0 输入，按实际文件清单逐项校验 Git blob。执行与回执见 [r0 实测摘要](../../runs/p02-t007-r0-20261212T074123Z/summary.md)。
