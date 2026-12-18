# T010 execution

Run from the benchmark repository with the NumPy, PyTorch, pandas, PyArrow and psutil environment used by the frozen protocol. The formal configuration is r0/count, GRU, L6/H3, 400 epochs and 48 independent trajectories. Formal fitting requires an RTX 2080 Ti or RTX 3080 with CUDA FP32 and deterministic operations.

## Software fixture

```bash
python -m benchmark.multivariate_time_series.shared_graph_comparison fixture --root scratch/t010-shared-graph/example --epochs 2
```

Use a fresh destination. The fixture generates synthetic demand, T007-format historical evidence and a T009-format graph, then executes the matrix, report and saved-only recomputation. Its shorter budget and CPU execution are explicitly fixture-only.

Standalone `historical-check --output`, `graph-prepare --cache-dir` and `recompute --output` destinations must be new paths under `scratch/t010-shared-graph/` or inside a temporary directory named with a `t010-` prefix. Keep them outside existing run evidence.

## Formal preparation and cost gate

The historical root is `research/runs/p02-t007-r0-20261212T074123Z`; recover missing evidence using `research/archives/index.md`. The T009 frozen graph root is `research/runs/p02-t009-occupation-20261107-01`. Use the original `dataset/demand/r0.parquet` and identity-matched frozen SharedRidge archive.

```bash
python -m benchmark.multivariate_time_series.shared_graph_comparison plan
python -m benchmark.multivariate_time_series.shared_graph_comparison init-run --purpose formal --run-id p02-t010-shared-graph-example
python -m benchmark.multivariate_time_series.shared_graph_comparison prepare --run-dir research/runs/p02-t010-shared-graph-example --data dataset/demand/r0.parquet --t007-run research/runs/p02-t007-r0-20261212T074123Z --t009-dir research/runs/p02-t009-occupation-20261107-01 --device cuda
python -m benchmark.multivariate_time_series.shared_graph_comparison sample --run-dir research/runs/p02-t010-shared-graph-example --data dataset/demand/r0.parquet --device cuda
python -m benchmark.multivariate_time_series.shared_graph_comparison fit --run-dir research/runs/p02-t010-shared-graph-example --data dataset/demand/r0.parquet --device cuda
```

Inspect `preflight.json`, `inputs/environment-probe.json`, `cost/samples.json`, `cost/admission.json` and `ledger.json`. Cost admission includes the two initial sample trajectories and cumulative active execution. On pause, inspect `pause.json` and the attempt directory, including `last.pt`, `segments.json` and any failed replay receipt. Keep prior attempts. To resume, use `resume` with the same run and data arguments as `fit`. An explicit `--new-attempt CONDITION` starts an independent attempt for an unfinished condition; the condition slug comes from `plan`. Completed compatible trajectories are reused.

## Transfer

Stop the source worker. Run `migration-manifest --run-dir RUN` to freeze the source and hash its files. Transfer the entire run directory, preserving its basename, and the relevant source checkout and input files. On the destination, run `verify-migration --run-dir RUN` before `resume`. The run includes the ledger, protocol/source snapshot, historical validation anchor, graph cache, latest and best weights, predictions and history. Data may be located at a different path when content identity agrees. Keep the T007 report inputs and SharedRidge archive available for the report stage. The destination probes the actual operators and historical anchor and replays the latest validation prediction before continuing.

## Validation and report

```bash
python -m benchmark.multivariate_time_series.shared_graph_comparison validate --run-dir RUN
python -m benchmark.multivariate_time_series.shared_graph_comparison report --run-dir RUN --data DATA --t007-run T007 --ridge-archive RIDGE --device cuda
python -m benchmark.multivariate_time_series.shared_graph_comparison recompute --run-dir RUN --output scratch/t010-shared-graph/NEW_EXTERNAL_RECEIPT.json
```

Replace the uppercase placeholders with actual paths. Check `validation/admission.json`, `report/test-repetitions.json`, `report/report.json`, `report/predictions.npz`, `report/evidence.npz`, and `manifest.json`. Recompute uses the delivered run and verifies the saved arrays, histories and original report metrics. The output receipt must be outside the evidence directory. Report and recomputation are charged to the run ledger.

The implementation-side software validation evidence and remaining reminders are in `openspec/changes/implement-t010-shared-graph/implementation-notes.md`. Formal experiment execution and research acceptance require the separate research workflow.
