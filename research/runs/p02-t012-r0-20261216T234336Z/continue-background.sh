#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/p02-t012-b632603
export PYTHONPATH="$PWD:/root/autodl-tmp/p02-t012-b632603-deps:/root/t007-cuda-v007-20261212-01/deps"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
run=/root/autodl-tmp/p02-t012-b632603/research/runs/p02-t012-r0-20261216T234336Z
py=/root/miniconda3/bin/python
printf '%s\n' "$$" > "$run/background.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$run/background.exit"' EXIT
owner=$1
current=$2
current_label=$3
if [ "$current" != "-" ]; then
  while [ -n "$(ps -o stat= -p "$current" | sed -n '/^[^Z]/p' || true)" ]; do
    sleep 2
  done
fi
if [ "$(ps -o args= -p "$owner" || true)" = "bash -s" ]; then
  kill -TERM "$owner"
  kill -CONT "$owner" 2>/dev/null || true
fi
if [ "$current_label" != "-" ]; then
  "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p.get("state")=="completed" and p.get("completed_epoch")==500,p' "$run/$current_label.stdout.json"
  if ! grep -Fxq "$current_label 0" "$run/exit-codes.txt"; then
    printf '%s 0\n' "$current_label" >> "$run/exit-codes.txt"
  fi
fi
printf 'Foreground handoff complete at %s\n' "$(date -Is)"
run_stage() {
  local label=$1
  shift
  local rc=0
  "$py" -u -m benchmark.evolvegcn_h_comparison ablation "$@" > "$run/$label.stdout.json" 2> "$run/$label.stderr.log" || rc=$?
  printf '%s %s\n' "$label" "$rc" | tee -a "$run/exit-codes.txt"
  if [ "$rc" -ne 0 ]; then
    tail -40 "$run/$label.stderr.log"
    tail -60 "$run/$label.stdout.json"
    return "$rc"
  fi
}
run_ai() {
  local stage=$1 trajectory=$2
  if "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); sys.exit(not (p.get("state")=="completed" and p.get("completed_epoch")==500))' "$run/$trajectory.stdout.json" 2>/dev/null; then
    return 0
  fi
  local label=$trajectory
  if [ -e "$run/$label.stdout.json" ]; then
    label="$trajectory-background"
  fi
  run_stage "$label" "$stage" --config "$run/execution-config.json" --trajectory "$trajectory"
  "$py" -c 'import json,sys; p=json.load(open(sys.argv[1])); assert p["state"]=="completed" and p["completed_epoch"]==500,p' "$run/$label.stdout.json"
}
for branch in A B C0; do
  run_ai resume "a-s0-$branch"
  run_ai fit "b-s0-$branch"
done
for trajectory in a-s0-C1 a-s0-C2 a-s1-A a-s1-B a-s1-C0 a-s1-C1 a-s1-C2 a-s2-A a-s2-B a-s2-C0 a-s2-C1 a-s2-C2; do
  run_ai fit "$trajectory"
done
run_stage select select --config "$run/execution-config.json"
run_stage report report --config "$run/execution-config.json"
run_stage recompute recompute --delivery-dir "$run"
