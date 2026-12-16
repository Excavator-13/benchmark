# graph-forecast-experiments Specification

## Purpose

Define trustworthy and repeatable graph forecasting runs whose selection, final metrics, device behavior, saved state, and documented interface agree with the experiment configuration.

## Requirements

### Requirement: Chronological splits have distinct responsibilities
The experiment SHALL split temporal snapshots chronologically into non-empty training, validation, and test partitions. It SHALL optimize parameters only on training data, select the best checkpoint only by validation loss, and evaluate the selected checkpoint on test data only after training and selection are complete.

Target observation periods SHALL be disjoint across partitions. For unit-stride
windows with forecast length H, the split SHALL omit H-1 windows at each boundary.
It SHALL preserve the nominal test period and validation count by deducting both
gaps from training. All training labels SHALL be available at the first validation
forecast origin, and all validation labels at the first test forecast origin.

#### Scenario: Multi-step targets cross nominal snapshot boundaries
- **WHEN** 36 observations yield 28 windows with input length 6 and forecast length 3 under ratios 0.83/0.04
- **THEN** the split retains 19 training, 1 validation and 4 test windows, omits 4 boundary windows, and no target observation occurs in more than one partition

#### Scenario: Boundary gaps exhaust training history
- **WHEN** the necessary gaps leave no training windows
- **THEN** the split fails before training and explains that more history, different ratios or a shorter forecast horizon is needed

#### Scenario: Validation improvement saves a checkpoint
- **WHEN** an epoch produces a validation loss lower than all preceding epochs
- **THEN** the experiment updates the best checkpoint using that validation result without consulting test targets

#### Scenario: Final test is isolated from selection
- **WHEN** training completes and the best validation-selected checkpoint is restored
- **THEN** the experiment traverses the test split once to write predictions, gold targets, RMSE, and MAE

#### Scenario: Split ratios produce an empty partition
- **WHEN** the available snapshot count and configured ratios would make any required partition empty
- **THEN** the experiment exits with a clear split-validation error before training

### Requirement: Every split uses the configured device
The experiment SHALL place the model, snapshot features, edge indices, edge weights, targets, and recurrent state on the configured device consistently during training, validation, and final testing.

#### Scenario: Run on a requested CUDA device
- **WHEN** a user selects an available CUDA device
- **THEN** training, validation, checkpoint restoration, and final testing complete without a CPU/CUDA tensor mismatch

#### Scenario: Requested device is unavailable
- **WHEN** a user selects a device that the runtime cannot use
- **THEN** the experiment fails before training with a clear device error

### Requirement: Seed configuration controls a single reproducible run
Each invocation SHALL execute the single integer seed supplied by the user, SHALL use that seed in the result path, and SHALL seed Python, NumPy, PyTorch CPU, and available CUDA random sources before model construction and data traversal.

#### Scenario: Requested seed is honored
- **WHEN** the experiment is invoked with `--seed 17`
- **THEN** it runs seed `17` exactly once and writes results under the seed `17` directory

#### Scenario: Identical deterministic CPU runs
- **WHEN** two CPU runs use the same inputs, configuration, seed, and deterministic settings
- **THEN** they produce matching initialized parameters and metrics within the configured numerical tolerance

### Requirement: Checkpoints are reconstructable and device-portable
The experiment SHALL save a checkpoint payload containing model parameters and the configuration required to reconstruct the model, rather than serializing the entire model object. Loading SHALL reconstruct the model, apply parameters through the state dictionary, and map tensors to the requested device.

Checkpoint format 2 SHALL encode best validation loss as a finite scalar tensor
compatible with the PyTorch 1.13.1 weights-only loader. Saving checkpoint and
prediction tensors SHALL support Unicode filesystem paths. Loading SHALL reject
older checkpoint formats with a rerun instruction and SHALL NOT fall back to
unrestricted pickle loading.

#### Scenario: Save and restore under a Windows Unicode path
- **WHEN** a run writes checkpoints, predictions and targets to a directory containing Chinese characters
- **THEN** all files can be saved and loaded, and recomputed metrics match the recorded metrics

#### Scenario: Load an old floating-point metadata checkpoint
- **WHEN** a user loads a format-1 checkpoint, including on PyTorch 1.13.1
- **THEN** the loader gives an actionable rerun error instead of proceeding with a legacy checkpoint or exposing an uncaught unpickling error

#### Scenario: Restore on a different device class
- **WHEN** a checkpoint created on one supported device class is loaded for evaluation on another supported device class
- **THEN** model reconstruction and parameter loading succeed through explicit device mapping

#### Scenario: Checkpoint configuration does not match invocation
- **WHEN** an existing checkpoint's architecture-defining configuration conflicts with the requested evaluation configuration
- **THEN** the experiment reports the mismatch instead of silently loading incompatible parameters

### Requirement: Public commands and documentation match runtime behavior
The graph forecasting CLI and README SHALL use the same accepted option names and values. Documentation SHALL provide a valid Python 3.8 Conda command, identify preprocessing and training commands that work from a fresh checkout, accurately describe the shipped graph files without claiming an absent frequency column, state that `hidden_dim` applies only to model families that consume it, and describe the temporal split as returning train, validation, and test partitions.

#### Scenario: Follow the documented graph workflow
- **WHEN** a user follows the README from environment creation through default graph preprocessing and training
- **THEN** every documented command is syntactically accepted and resolves the shipped default dataset

#### Scenario: Inspect EvolveGCN-H CLI help
- **WHEN** a user views graph forecasting command help
- **THEN** the model option is named consistently and the help does not imply that `hidden_dim` changes EvolveGCN-H dimensions

### Requirement: T012 exposes a protocol-isolated ablation workflow
The graph forecasting experiments SHALL expose a T012 entry for `P2-EvolveGCNH-ablation-L6-H3-v2` as defined by `research/phases/P02/t012-evolvegcnh-protocol.md`. The same entry SHALL resolve the independently executable `r0`, `region` and `r1` count plans from configuration and provide preflight, cost sampling, fitting, resume, validation selection, reporting and saved-evidence recomputation. Initial formal execution scope SHALL be r0. Fixture execution and evidence SHALL be isolated from formal output. Every T012 trajectory SHALL be trained independently from default initialization under T012 v2. The entry SHALL require no T008 run directory, control-trigger, selection, weights, predictions or repetition receipts, and SHALL reject those artifacts as T012 trajectory evidence or resume parents. Historical commands, artifact formats, protocol identities and verdicts SHALL retain their existing contracts.

#### Scenario: Start directly from r1
- **WHEN** an operator selects r1 with valid r1 inputs and no r0 or region receipts
- **THEN** the entry resolves the complete r1 matrix and runs the applicable stages on r1 evidence alone

#### Scenario: Resolve the frozen matrix
- **WHEN** the plan is resolved for any supported granularity
- **THEN** each model seed 0–2 has five independent a conditions (A, B and one C for each of graph seeds 0–2), and only model seed 0 has independent b conditions for A, B and C graph seed 0
- **AND** the formal plan shows 18 trajectories of 500 epochs and one update per epoch, totaling 9,000 updates, with learning rate 0.003 for r0 and 0.01 for region and r1 shared by all branches of that grain

#### Scenario: Run without T008 outputs
- **WHEN** only T012 inputs and approved graph and baseline evidence are present
- **THEN** no T008 run directory or T008 selection or trigger receipt is needed, and a T008 checkpoint or prediction presented as a T012 fit is rejected

### Requirement: T012 binds the data and graphs to a common grid
The entry SHALL use the full canonically sorted count grid and L6/H3 windows with starts 0–18, 21 and 24–27 for training, validation and test respectively. The node keys SHALL be `(r0_id, skill_id)`, `(region_id, skill_id)` or `(r1_id, skill_id)` for their corresponding grain. The entry SHALL fit a single scale `max(1, sqrt(sum(y²)/(N*27)))` in float64 from the 27 unique training observation months and scale inputs and targets equally. Each forecast SHALL use the six months visible at its origin. Fit, resume and selection SHALL exclude test labels.

B SHALL use the corresponding published graph from `dataset/graph/`. The entry SHALL verify source content, endpoint mapping from `row_id` to `col_id` inside each context, order and existing per-node coverage evidence. All forecast methods, including baselines, SHALL use the real graph's fixed non-self endpoint mask for coverage scoring. The entry SHALL use directed deduplicated unit edges with raw self-edges removed, audit three DDS v2 controls per grain before adding self-loops, and preserve isolated nodes. Controls SHALL preserve every node's in- and out-degree per context, meet the protocol swap budget, change each nonempty context, keep empty contexts empty and have pairwise distinct final non-self edge sets. A SHALL have unit loops only. B and C SHALL each add one unit loop per node, and each resulting graph SHALL be fixed across windows, model seeds and repetitions.

#### Scenario: Canonicalize a context-qualified graph
- **WHEN** source rows arrive out of order, skills recur in different contexts and some nodes have no non-self neighbors
- **THEN** demand, edges and coverage align in canonical key order, each edge stays in its source context, and the isolated nodes retain their forecasts and one unit loop each

#### Scenario: Reject incompatible graph evidence
- **WHEN** a content or coverage check fails, an edge crosses contexts, or a required control fails its swaps, is unchanged in a nonempty context, changes degree or duplicates another control
- **THEN** the entry records structural evidence and pauses the affected granularity before fitting with that graph

### Requirement: T012 isolates edges within one recurrent training path
Every branch SHALL use the same default-initialized EvolveGCN-H layer and shared ReLU and Linear(6,3) head with the same parameter count. At each full-grain N×6 snapshot, TopK SHALL select six nodes by stable descending score with canonical node order breaking ties. Weighted summaries SHALL feed the single-layer GRU that evolves the 6×6 weight independently of the edges at that step. The convolution SHALL use symmetric normalization, explicit unit self-loops and uncached adjacency. The state SHALL start from the learnable initial weight at each epoch and split, and carry only forward in that traversal. Validation and test SHALL run with fixed parameters and test SHALL carry state over all four windows.

Each trajectory SHALL start independently from its model seed's default initialization, and the five a branches for that seed SHALL have identical initialization digests. Each epoch SHALL backpropagate through all 19 windows without truncation and take one Adam step on the mean scaled squared error over all windows, nodes and horizons. Adam SHALL use the grain's fixed learning rate, betas (0.9, 0.999), eps 1e-8, zero weight decay and one global L2 gradient clip at 1. Formal fitting SHALL run the fixed 500-epoch budget without scheduling, early stopping, candidate search or continuation to a new target.

#### Scenario: Swap edges under fixed inputs and parameters
- **WHEN** a nondegenerate fixture compares A and B with the same input, parameters and prior state
- **THEN** A agrees with an identity-adjacency convolution, B changes at nodes receiving a known neighbor contribution, the evolved weight agrees, and an isolated node retains its same-weight self-only convolution

#### Scenario: Traverse tied snapshots and independent splits
- **WHEN** distinct nodes in different contexts tie at the TopK cutoff and a later split follows a training traversal
- **THEN** global canonical order resolves the tie, the loss reaches the initial weight through the untruncated traversal, and each new epoch or split starts independently of terminal states

### Requirement: T012 gates execution by measured cost and validation evidence
Every grain SHALL check data, dependencies, actual operators, FP32 with AMP and TF32 disabled, resources and output isolation. The entry SHALL enforce one worker and SHALL require configured applicable time, RAM, VRAM, disk and spending limits before running beyond static preflight. It SHALL persist limits and limit changes with cumulative charges for failed work, interruption and rework. It SHALL cost sample the first 10 epochs of seed 0 a for A, B and C graph seed 0, saving the original trajectories at epoch 10. Each sample SHALL use `T10 + 2*(500-10)*median(epoch_seconds[6..10])` for the complete fit projection. C SHALL use graph seed 0 for estimation. Admission SHALL include spent cost, remaining fitting projection and 30% of that remaining projection for reporting. On a device change the entry SHALL update the estimate with current-device evidence and retain accrued costs.

Each trajectory SHALL record initialization and all post-epoch validation MAE/MSE in original units, epoch and update numbers, scaled training loss, pre-clip gradient norm, clipping decision, TopK saturation and elapsed time. Selection SHALL minimize original-unit validation MSE over epochs 1–500 with an exact tie resolved by the earlier epoch. The entry SHALL verify completeness and finite loss, gradients, parameters and predictions. It SHALL independently finish the three sampled a trajectories and their b counterparts before expanding to the other 12 a trajectories. Validation and test SHALL both check those three pairs using `abs(MAE_a-MAE_b)/max(1,MAE_a,MAE_b)` at ≤1e-6 for CPU and ≤1e-4 for CUDA and record maximum absolute prediction differences. Cross-CPU/CUDA comparisons SHALL be reported separately and SHALL NOT satisfy the same-backend repetition gate. Only the three designated pairs provide repeatability evidence.

For A's three a trajectories the entry SHALL apply P02 protocol §5 items 2–4. Each gate requires at least two seeds. The selected checkpoint SHALL show at least 10% reduction in fixed-parameter training MSE and 5% reduction in validation MSE for the learning check, and at least 5% validation MAE improvement over Zero for the near-zero check. The tail check SHALL use `(b400-b500)/max(1e-12,b400)` ≤1%, with `b_k` the best post-epoch validation MSE through epoch k. A zero Zero MAE SHALL yield an all-zero diagnostic and SHALL NOT count as passing the near-zero check. B and each C graph SHALL receive the same diagnostics, with degradations retained and identified as optimization limitations. The entry SHALL freeze all choices and verify all validation admission gates before allowing test labels to be read.

#### Scenario: Continue sampled trajectories with a valid projection
- **WHEN** all three samples, applicable resource limits and the cumulative budget pass
- **THEN** the entry resumes the three trajectories from epoch 10, checks their b partners and allows the remaining 12 only after all three validation comparisons pass

#### Scenario: Fail a pre-report gate
- **WHEN** a required limit is missing, a cost or resource limit is breached, a trajectory is missing or nonfinite, validation repetition exceeds its tolerance, or an A validity gate fails
- **THEN** the entry records the specific reason and available state, prevents the blocked work and leaves test access closed

#### Scenario: Freeze the selected epochs before test access
- **WHEN** the cohort passes validation and two eligible epochs have exactly equal minimum validation MSE
- **THEN** the earlier epoch is frozen and test outcomes cannot change selected epochs, seeds, repetitions, budgets or scoring rules

### Requirement: T012 supports auditable cross-machine recovery
The entry SHALL atomically save each completed epoch's latest and best parameter state, corresponding validation evidence, optimizer, RNG state, next epoch, history and cumulative cost linkage. It SHALL validate integrity and trajectory identity before restoring the last complete epoch. A trajectory SHALL bind data, node and time order, actual edges, initialization, seeds, optimization and choice rules, effective precision and implementation semantics. A change in any of those fields SHALL stop recovery or mixing and identify the differing field. Paths and unrelated documentation or source relocation that preserve computation SHALL be traceability data.

The entry SHALL record each execution segment's observed environment and differences, recording unknown values as unknown. Host, paths, OS, kernel, device model/ordinal, driver and version strings SHALL NOT require equality. On a new environment the entry SHALL probe stable TopK, identity and known neighbor propagation, one backward/update step and finiteness. A migration SHALL reload the checkpoint and recompute the latest model state's validation predictions before updating and compare them with the saved outputs using the same normalized MAE-difference rule and thresholds, with the CUDA threshold if either side uses CUDA. The entry SHALL record the maximum prediction difference and retain the original artifacts if a check fails. Passing this check establishes compatibility for the tested boundary. When a new attempt is needed it SHALL retain previous attempts, charge their costs and select attempts by a rule independent of scores. Completed compatible trajectories SHALL be reusable independently.

#### Scenario: Move a valid checkpoint to a different host or device
- **WHEN** a host, kernel, GPU model, backend or path changes and the applicable numeric and integrity checks pass
- **THEN** the entry can continue the same scientific trajectory from its last complete boundary and records the actual environments, numerical differences and device-specific estimation evidence

#### Scenario: Stop invalid migration
- **WHEN** the validation replay exceeds its tolerance, graph or seed changes, or the checkpoint is corrupt
- **THEN** training updates stay blocked for that trajectory, the reason and original artifacts are retained, and completed valid trajectories remain independently usable

### Requirement: T012 reports and recomputes the frozen comparison
After admission, the entry SHALL evaluate frozen checkpoints over the full four-window test grid and check the three repeated pairs before releasing a formal conclusion. Primary predictions SHALL be inverse-scaled and unclipped, with float64 reductions. The report SHALL show each a trajectory and the identity-matched LastValue, SharedRidge and Zero baselines, plus full-grid MAE, MSE and RMSE, baseline differences, window and horizon breakdowns, fixed training activity and real-graph coverage groups, sample counts and shares, negative prediction rates, clipping sensitivity and measured costs by device. It SHALL use a for benefit estimates and b solely for repeated checks.

Per model seed the C reference SHALL be the arithmetic mean of the three C MAEs. For both A and C references the report SHALL calculate `(reference_MAE - B_MAE)/reference_MAE`. A zero denominator SHALL be retained as non-assessable and SHALL NOT trigger aggregation over fewer seeds. A full-grid improvement requires both comparisons to have at least 2/3 positive seeds and a median benefit ≥1%, plus mean per-seed B RMSE degradation versus LastValue ≤1%. A prespecified group that alone passes the paired benefit rule SHALL support only a group claim and the report SHALL retain other results. A complete valid zero or negative outcome SHALL be reportable. A missing trajectory, an invalid gate or excessive test repetition difference SHALL preclude a formal conclusion. Full confounding of execution environment with graph branch SHALL limit results to conditional comparison.

The entry SHALL retain protocol and source snapshots and diffs, command, configuration, environments, content manifests, aligned keys and months, predictions, labels, group masks, training and frozen selection, graph and cost evidence, and repeatability records. Saved-evidence recomputation SHALL verify identity and regenerate metrics, repeat comparisons and claim decisions without retraining or access to the original input files. The report SHALL disclose the previously viewed test period, unknown graph construction cutoff, A's retained global summary and shared weight evolution, and the scope of the fixed-period development comparison. It SHALL disclose that the common learning rate was selected on the T008 real graph for seed 0, may favor B, and only supports comparison under the common frozen setting. Stable benefits require the separate P01 five-seed and repeatability evidence.

#### Scenario: Score the complete saved matrix
- **WHEN** aligned raw output and all baselines and checks are available
- **THEN** recomputation reproduces the per-method, split-by-group, seed-paired and repeatability results from those saved arrays and receipts

#### Scenario: Preserve zero denominators and failed checks
- **WHEN** a comparator MAE is zero, the graph gives no valid gain, a test repeat exceeds its tolerance, or a required trajectory is absent
- **THEN** the entry distinguishes a non-assessable comparison or complete valid zero/negative result from a failed or incomplete formal run

### Requirement: T012 provides independent software verification evidence
Formal and fixture completion evidence SHALL be verified from the actual delivered directory, with fixture epoch bounds identified explicitly. The verifier SHALL read each required trajectory's ordered epoch records with exactly one update per epoch, training loss, validation MSE, gradient norm and clipping decision. It SHALL reconstruct the earliest eligible minimum-MSE epoch from the recorded curve and resolve the corresponding selected weights, predictions and labels through the saved evidence. Missing epochs, summary-only evidence, absent required files or inconsistent identities SHALL block successful evidence verification and formal conclusions.

#### Scenario: Deliver a partial copy of a run
- **WHEN** a report summary survives but an epoch, selected checkpoint, prediction or label file is missing from the actual directory submitted for verification
- **THEN** verification identifies the affected trajectory and missing evidence, and the summary cannot establish completion

Software delivery SHALL provide a runnable small example under each supported grain using the same entry for data and graph loading, preflight, cost sampling, fitting, recovery, selection, reporting and recomputation. The checks SHALL cover the exact formal matrix, grain-specific learning rates, 500 updates, the 400/500 tail, all 18 independent fits, key mappings, starting directly at r1 without T008 run directories, the model/state and graph invariants above, environment metadata changes and numeric migration pass/fail, path changes, wrong graph/seed, corrupt checkpoints, repetition failure, missing trajectories and interrupted versus continuous execution. Test evidence SHALL identify commands, inputs and outputs, distinguish simulated changes from actual machine or device observations, and identify untested scope.

#### Scenario: Verify all grains without formal execution
- **WHEN** an independent reviewer follows the small-example commands, including invoking r1 first
- **THEN** each grain exercises every stage in the isolated fixture namespace, and the evidence identifies simulated cases and untested operational scope
