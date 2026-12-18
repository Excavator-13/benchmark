# r0-temporal-backtest Specification

## Purpose

TBD - P02-T013 two-fold temporal backtest workflow for r0/count (created by archiving change implement-t013-r0-temporal-backtest).

## Requirements

### Requirement: T013 exposes a protocol-isolated two-fold backtest workflow
The system SHALL expose an independent staged CLI entry `python -m benchmark.temporal_backtest` implementing `P2-t013-r0-backtest-L6-H3-v1` as defined in `research/phases/P02/t013-backtest-protocol.md`. The entry SHALL support `preflight`, `cost-sample`, `fit`, `resume`, `select`, `lock`, `report`, and `recompute`. Formal runs SHALL write to `research/runs/` and fixture runs SHALL write to isolated fixture paths under `scratch/` or test directories. The entry SHALL resolve the fixed 44-trajectory `r0/count` backtest matrix across Fold A and Fold B (`GRU` 14 fits, `LSTM` 14 fits, `EvolveGCN-H` self-only 16 fits) without requiring or accepting main-split T006, T008, or T012 checkpoints, learning rates, selections, or predictions as T013 trajectory evidence or resume parents. Existing main-split entry points, protocol guards, artifact formats, and historical verdicts SHALL remain unchanged.

#### Scenario: Resolve the frozen 44-trajectory two-fold matrix
- **WHEN** the T013 entry resolves the formal backtest plan for `r0/count`
- **THEN** Fold A and Fold B each define 22 independent trajectories across `GRU` (learning rates `{1e-3, 3e-3}`, 400 epochs), `LSTM` (learning rates `{1e-3, 3e-3}`, 400 epochs), and `EvolveGCN-H` self-only (learning rates `{1e-3, 3e-3, 1e-2}`, 500 epochs), totaling 44 trajectories
- **AND** each model-fold block specifies `seed 0` screening candidates with the winning `seed 0` trajectory reused as `seed 0/a`, `seed 1/a` and `seed 2/a` confirmations, and full independent `b` repetitions for all paired model seeds `0, 1, 2`

#### Scenario: Reject main-split artifacts or fixture cross-contamination
- **WHEN** a main-split T006, T008, or T012 run artifact or checkpoint is supplied as a T013 trajectory or resume parent, or a fixture configuration targets the formal run root
- **THEN** the entry SHALL reject the request with a protocol error before executing training or publishing evidence

### Requirement: Fold A and Fold B enforce independent fitting statistics and eval/test label isolation
The entry SHALL reuse `FOLD_A` and `FOLD_B` from `benchmark.nograph_baseline.protocol` for `r0/count` (2,335 nodes in canonical ascending `(r0_id, skill_id)` key order, `L=6`, `H=3`) with no published or shared graph edges. Fold A (`fit18`) SHALL use fitting observation months `2021-01..2022-06` (18 months), train starts `0..9`, omitted starts `10, 11`, validation start `12` (`2022-07..09`), omitted starts `13, 14`, and eval start `15` (`2022-10..12`), excluding starts `16..27`. Fold B (`fit21`) SHALL use fitting observation months `2021-01..2022-09` (21 months), train starts `0..12`, omitted starts `13, 14`, validation start `15` (`2022-10..12`), omitted starts `16, 17`, and eval start `18` (`2023-01..03`), excluding starts `19..27`. Each fold SHALL compute its own scalar RMS `s_fold = max(1, sqrt(sum(y^2) / (N * M_fit)))` in float64 solely over its `M_fit` unique fitting months and construct its own `fit18` or `fit21` activity and constant masks. Evaluation outputs SHALL label the development evaluation split `eval` (never `test`), SHALL mark `evidence_role="development_backtest"`, and SHALL never read or compute the main test period `2023-07..12`. Stages prior to `report` (`preflight`, `cost-sample`, `fit`, `resume`, `select`, `lock`) SHALL NOT decode `eval` target months or outside-fold months.

#### Scenario: Enforce fold-specific RMS and eval/test column isolation
- **WHEN** `preflight`, `cost-sample`, `fit`, `resume`, `select`, or `lock` loads Fold A or Fold B arrays with column-access sentinels on `eval` target months and main-test months
- **THEN** Fold A computes its float64 RMS over the 18 unique months `2021-01..2022-06`, Fold B computes its float64 RMS over the 21 unique months `2021-01..2022-09`, and no stage accesses `eval` target months, outside-fold months, or `2023-07..12`

#### Scenario: Label evaluation split strictly as eval
- **WHEN** T013 artifacts and reports are written for Fold A and Fold B
- **THEN** every configuration, provenance, metric, and prediction record uses split name `eval` and `evidence_role="development_backtest"`, and contains no `test` split metrics

### Requirement: Three neural models train from scratch per fold with matched optimization and fold-internal selection
Every trajectory SHALL start from default initialization under its model seed, with identical initial parameter digests across candidate learning rates and `a` trajectories sharing the same `(fold, model, model_seed)`. `GRU` (`3,459` parameters) and `LSTM` (`4,579` parameters, using hidden output `h` only and zero-initialized `(h, c)`) SHALL train for `400` epochs, traversing each fold's training starts in ascending order (10 updates/epoch in Fold A, 13 updates/epoch in Fold B), accumulating squared errors over `N*3` elements per window, applying global L2 gradient clipping at `max_norm=1.0`, and updating via Adam (`betas=(0.9, 0.999), eps=1e-8, weight_decay=0`). `EvolveGCN-H` self-only (`315` parameters) SHALL train for `500` epochs on unit-identity self-loop adjacency with uncached adjacency and `TopK(k=6)` stable descending tie-broken by canonical node order, backpropagating across all training snapshots of that fold with one global L2 clip (`max_norm=1.0`) and one Adam step per epoch, cold-starting initial weights at every epoch, `validation`, and `eval` traversal. For each trajectory, the best checkpoint SHALL be selected across epochs `1..target_epoch` by lowest original-unit `validation` MSE (earliest epoch on exact ties, never epoch 0). Within each `(fold, model)` block, learning rate selection SHALL evaluate `seed 0` candidates solely by lowest `validation` original-unit MSE (smallest learning rate on exact ties) and reuse the winning `seed 0` trajectory as `seed 0/a`.

#### Scenario: Select fold-internal learning rate and earliest tied checkpoint
- **WHEN** `seed 0` candidates finish in Fold A or Fold B and two epochs or learning rates tie on `validation` original-unit MSE
- **THEN** `select` chooses the smallest tied learning rate for `seed 0`, selects the earliest tied epoch `>= 1` per trajectory, ignores epoch 0 initialization, and does not import any learning rate or checkpoint from main-split runs

#### Scenario: Cold-start EvolveGCN-H self-only across splits
- **WHEN** `EvolveGCN-H` self-only evaluates `validation` or `eval` after training on Fold A or Fold B
- **THEN** the layer resets its evolved weight to the learnable initial weight rather than carrying over final training-window state, and uses only unit self-loops without neighbor edges

### Requirement: Independent ledger, recovery, non-blocking diagnostics, and two-fold lock gate control eval access
T013 SHALL maintain an isolated batch ledger, atomic epoch-boundary checkpoints, machine-readable `preflight` (including compute probes and resource checks), and 10-epoch `cost-sample` extrapolation (`T10 + 2 * (target_epoch - 10) * median(t6..t10)` plus 30% reserve) on the first candidate of each `(fold, model)` block. Interrupted trajectories SHALL resume cleanly from the last complete epoch after validating scientific identity without requiring identical filesystem paths. All 18 `a/b` pairs SHALL pass validation repetition tolerance (`<= 1e-6` on CPU, `<= 1e-4` on CUDA) on normalized MAE difference with max absolute prediction difference recorded. Learning-validity and tail-stability diagnostics (training MSE reduction `>= 10%`, validation MSE reduction `>= 5%`, Zero MAE improvement `>= 5%`, tail change `<= 1%` over `320->400` or `400->500`) SHALL be computed and recorded for every block without blocking `lock` or `report`. The `lock` stage SHALL produce an immutable `lock.json` ONLY when all 6 `(fold, model)` blocks across both Fold A and Fold B have completed `select`, all 44 trajectories have finite metrics/weights, and all 18 `a/b` validation repetition pairs pass. The `report` stage SHALL verify `lock.json` and artifact digests before decoding any `eval` labels.

#### Scenario: Allow lock and report when learning heuristics fail but numerical and repetition gates pass
- **WHEN** all 44 trajectories across Fold A and Fold B complete with finite values, all 6 blocks complete `select`, and all 18 `a/b` pairs pass validation repetition tolerance, even if one model's `learning_ready` flag is `false`
- **THEN** `lock` succeeds and records the `learning_ready` flags, and `report` unlocks `eval` evaluation for all locked `a` and `b` trajectories

#### Scenario: Block report if any fold, model selection, or a/b pair is missing or unverified
- **WHEN** `report` is invoked before `lock.json` exists or when any of the 6 `(fold, model)` selections or 18 `a/b` repetition receipts is missing, tampered, or fails tolerance
- **THEN** `report` refuses to decode `eval` targets and exits with a gate/blocked error

### Requirement: Report evaluates all paired seeds against LastValue, aligns P01-T007 baselines, and supports offline recomputation
After two-fold lock verification, `report` SHALL evaluate `validation` and `eval` for all locked `seeds 0, 1, 2` (`a` and `b`), verify all 18 `a/b` `eval` repetition pairs, align and validate fold-internal `LastValue`, `SharedRidge`, `TrainMean18`/`TrainMean21`, `WindowMean6`, `SeasonalNaive12`, and `Zero` baselines from `benchmark.nograph_baseline` against `P01-T007` `r0` identity and published metrics, and report per-seed and cross-seed summary statistics (mean, median, standard deviation, range, worst seed), relative MAE gain over `LastValue`, `fit18`/`fit21` activity-group breakdowns, non-negative clipping sensitivity, and rank shifts between `validation` and `eval` (both across models and across seeds within each model). Cross-period positive evidence SHALL hold only when both Fold A and Fold B achieve positive cross-seed mean `eval` MAE gain over `LastValue` (while checking mean `eval` RMSE change vs `LastValue <= 1%`). `recompute` SHALL run in pure NumPy without reading source parquet files or refitting models and SHALL independently reproduce all reported metrics, repetition checks, rank shifts, and cross-period judgments within `1e-12`.

#### Scenario: Reject mismatched P01-T007 baseline identity
- **WHEN** baseline alignment checks encounter a `r0` data digest, node-key digest, or published P01-T007 baseline metric mismatch
- **THEN** `report` fails explicitly rather than fabricating or silently substituting incompatible baseline metrics

#### Scenario: Recompute all T013 metrics offline without source data
- **WHEN** `recompute` is run against a complete T013 delivery directory after removing source parquet inputs
- **THEN** pure NumPy recomputation verifies every validation and eval metric, `a/b` repetition difference, cross-seed summary, rank shift, and cross-period judgment within `1e-12`, and fails explicitly if any required prediction, label, mask, or lock file is missing or altered
