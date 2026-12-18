## ADDED Requirements

### Requirement: T010 provides an isolated frozen shared-graph comparison

The entry SHALL implement `P2-shared-graph-L6-H3-v1` under `research/phases/P02/t010-shared-graph-protocol.md` §§1–5, with r0/count and GRU as its sole formal scope. It SHALL expose preflight, graph preparation, cost sampling, fitting, resume, validation admission, report and saved-evidence recomputation. Its implementation, tests, output directories, graph caches, checkpoint format and ledger SHALL be task-local. Existing T006, T007, T009 and T012 modules and evidence SHALL be read-only inputs where applicable. T013 files and development outputs SHALL be outside the T010 implementation and dependency scope. Fixture identities and outputs SHALL be isolated from formal execution, including resolved output paths. Software readiness SHALL be evidenced using fixtures and separately identified operational probes, leaving formal experiment execution and research acceptance to the research side.

The formal matrix SHALL contain cosine and shuffled cosine at α=0.5 and 1, model seeds 0–2 and independent a/b repetitions. Cosine uses the single frozen graph, and shuffled cosine uses each of graph seeds 0–2. The entry SHALL enumerate 6 cosine a and 6 b, 18 shuffled a and 18 b, totaling 48 new trajectories, each 400 epochs and 7,600 updates. Historical controls SHALL retain their original T007 identity. Each new trajectory SHALL independently initialize from its paired model seed and verify the initialization digest across conditions and repetitions.

#### Scenario: Resolve the formal matrix and isolate outputs
- **WHEN** the T010 plan is resolved or a fixture is launched while another research task is being developed
- **THEN** the exact 24 a and 24 b new fits are resolved under the T010 protocol, with separate destinations and no writes to another task's code, tests, caches, checkpoints or ledgers

#### Scenario: Reject an incompatible formal request
- **WHEN** a request selects another grain, model, protocol, precision, epoch count or a historical checkpoint as a new fit parent
- **THEN** the entry rejects the incompatible request before new training updates

### Requirement: T010 verifies and reuses aligned T007 historical controls

The entry SHALL consume the r0 artifacts of `p02-t007-r0-20261212T074123Z` read-only. It SHALL bind the T007 source version and protocol, data digest, complete canonical node and month identities, split, RMS scale, masks, initialization rules, model and optimizer settings, model and graph seeds, validation selection, independent repeat receipts, and prediction file inventory to the T010 comparison. It SHALL retain the historical own-history, published and published-shuffled a predictions per condition and original α choice 0.5 plus α=1 sensitivity. It SHALL verify T007 validation evidence and compare each source and target identity field before training. T007 test prediction content SHALL be read only after T010 validation admission. At reporting it SHALL check the actual historical labels and prediction indices against the new grid element by element, recompute old scores from the saved arrays and compare to saved scores. All differences and missing inputs SHALL be recorded explicitly. Missing artifacts SHALL identify the archival recovery location from `research/archives/index.md`. Unresolved missing or incompatible evidence SHALL suspend affected judgments. Automatic retraining, aggregate score substitution, silent reordering and relabeling of historical evidence SHALL be rejected.

#### Scenario: Reuse the complete historical r0 matrix
- **WHEN** historical identity, per-condition receipts and saved output agree with the T010 comparison grid
- **THEN** the preflight records comparison and provenance for the historical controls without decoding old test predictions and the admitted report recomputes their original-unit metrics from the aligned arrays

#### Scenario: Reject same-shaped misaligned or incomplete evidence
- **WHEN** a historical node, window or horizon is permuted, a label or scale differs, a required seed or repetition receipt is missing, or a file digest conflicts
- **THEN** the entry records the failing comparisons and blocks the affected conclusion, with no historical refit or summary substitution

### Requirement: T010 binds the frozen cosine graph and auditable shuffled controls

The entry SHALL verify the T009 `p02-t009-occupation-20261107-01` cosine skill table, canonical `edge_index`, original float64 `edge_score` payload digests, r0 target keys and mapping against the frozen report and saved manifest. Only the main split with 2023-03 training cutoff SHALL admit this graph. Each canonical unordered edge SHALL expand to two equal-weight directed messages per context. The entry SHALL reject invalid endpoints, duplicates, self-edges, nonpositive or nonfinite weights, population mismatch and cross-context edges, retain all nodes including isolates and locally zero-demand skills, and compute exact per-node coverage.

For each graph seed 0–2, the entry SHALL sort undirected skill pairs lexicographically, use NumPy PCG64(seed) to draw two distinct edge slots uniformly, require four distinct endpoints, choose either cross-reconnection uniformly and reject self-edges and duplicate pairs. It SHALL replace the original slots on success, seek 10E successes within 100E attempts for E original undirected edges, then use the same random stream to permute original weights onto the final lexicographically sorted edge pairs. It SHALL generate a single control per seed at skill level, replicate it to all contexts and reuse its identity across model seeds, α and repetitions. Audits SHALL save library version, attempt and successful exchange counts, graph and score digests, edge overlaps with real and each other, degrees, original and shuffled strength changes and weight multiset equality. The original and three controls SHALL have pairwise distinct edge sets, identical per-node degrees and identical global weight multisets, with every shuffle attaining the exact exchange target. Failure SHALL pause graph admission and retain structural evidence.

#### Scenario: Map graphs with unequal weights and non-dense skill IDs
- **WHEN** a complete fixture has multiple contexts with the same skills, varied weights, isolates and locally inactive nodes
- **THEN** each context has the same weight-preserving bidirectional mapping, degree, and coverage, with no vertex loss or cross-context edge

#### Scenario: Generate or reject reproducible controls
- **WHEN** a graph is shuffled for seeds 0–2 under a recorded NumPy version
- **THEN** regeneration yields the saved graph identities and every invariant passes, or an exhausted exchange budget, duplicate graph or invariant mismatch produces a retained non-success audit

### Requirement: T010 uses destination-normalized weighted GRU fusion

The entry SHALL use the canonically sorted complete `(r0_id, skill_id)` count grid, L6/H3 with training starts 0–18, validation 21 and test 24–27, common float64 training RMS `max(1,sqrt(sum(y²)/(N*27)))` over 2021-01 through 2023-03, and raw inverse-scaled predictions. The model SHALL use shared GRU(1,32), zero initial hidden state per node/window and a three-step linear head, totaling 3,459 parameters. Before the head it SHALL apply `h'_v = h_v + α m_v` with `m_v = Σ_u(w_uv h_u)/Σ_u w_uv`, zero message at an isolate, and normalization per destination in float64 followed by FP32 conversion. The self coefficient SHALL equal one. The entry SHALL preserve canonical node processing order, 2048-node chunks and cross-chunk neighbor gradients, and perform exactly one Adam update per training window using scaled MSE over all `N*3` elements and global L2 gradient clipping at 1. Adam SHALL use 1e-3, betas (0.9,0.999), eps 1e-8, zero weight decay and the T007 defaults. Formal training SHALL use CUDA FP32 with AMP and TF32 disabled and fixed RNG and deterministic settings.

#### Scenario: Verify the weighted residual and full-window gradient
- **WHEN** fixed weights and inputs are evaluated with α=0, unit edge weights, unequal edge weights, an isolate and neighbors in distinct chunks
- **THEN** α=0 matches the same-weight self path, unit weights agree with T007 equal aggregation within numeric tolerance, the isolate has zero message and the weighted output and gradients agree with the hand-computable or unchunked weighted reference within the recorded tolerance
- **AND** the model retains 3,459 parameters and updates once per complete window

### Requirement: T010 enforces validation-only choices and repetition admission

The entry SHALL require all 48 complete finite trajectories, their exact ordered histories, update counts, learning diagnostics relative to initialization and Zero, and last-20%-budget improvement `(b320-b400)/max(1e-12,b320)` under T007 §3 and T006 §5. It SHALL verify historical self learning evidence and retain diagnoses of graph learning or tail anomalies under the frozen budget. Each selected checkpoint SHALL minimize original-unit validation MSE over epochs 1–400, choosing the earliest exact tie. For each α and model seed, it SHALL average the three shuffled a validation MSEs, equally average that value with cosine a validation MSE, then average over the three model seeds. It SHALL freeze the lower-scoring α, choosing the smaller on exact tie, and retain the other for sensitivity. Selection SHALL use only a validation. It SHALL check each same-condition a/b pair's original-unit validation MAE difference `abs(MAE_a-MAE_b)/max(1,MAE_a,MAE_b) <= 1e-4` and record maximum absolute prediction difference. All validation pairs and applicable identity, completeness and numeric gates SHALL pass before any new or historical test prediction or label content is read. Test repeats SHALL apply the same rule after admission. Excessive differences SHALL retain evidence and pause investigation, with no score-based replacement or choice revision.

#### Scenario: Freeze a complete matrix before testing
- **WHEN** all 24 a/b pairs pass validation and two eligible epochs or α scores tie
- **THEN** the earlier epoch and smaller α are selected respectively, and changing b scores within tolerance or test outcomes cannot change the selection

#### Scenario: Deny test access
- **WHEN** a fit, valid history, paired seed, selected checkpoint, historical preflight or validation pair is missing, nonfinite or fails its check
- **THEN** the test read gate stays closed and the reason and existing evidence are retained

### Requirement: T010 supports portable epoch-boundary recovery on the allowed GPUs

Formal fitting SHALL allow RTX 2080 Ti and RTX 3080 individually or together, including different instances, different trajectories, a/b repeats and segments of one trajectory. The entry SHALL separate scientific identity (source and relevant diffs, protocol, effective settings, data/grid/scale, graph and weights, initial state, condition, seed, repetition, ledger identity) from environment traceability (host, path, device ordinal, GPU, driver, PyTorch, CUDA, cuDNN, deterministic settings and actual segment timing). Each machine SHALL verify the input and source manifest, run actual finite forward, backward and optimizer-update probes and replay T007 self seed 0 best validation weights against the saved original validation predictions and labels using the §3 CUDA tolerance, with maximum prediction difference recorded. No historical fit SHALL be rerun.

Each completed epoch SHALL atomically save sealed latest model, Adam state, RNG states, next epoch, best state and predictions, latest validation predictions, full history and ledger linkage. Migration SHALL verify integrity and scientific identity, explicitly map tensors and RNG state to the target CUDA device, replay the latest epoch's validation predictions and compare with saved predictions using the §3 CUDA normalized MAE rule. A passing replay SHALL permit the same trajectory to resume at the next epoch despite changes in location, instance or permitted GPU. A failing replay or corrupt/incompatible checkpoint SHALL preserve the original checkpoint and pause that trajectory. Budget-permitted new attempts SHALL start independently and preserve failed evidence and accrued cost, using a score-independent attempt policy. Already completed compatible trajectories SHALL be retained. All segments SHALL record start/end epochs and actual runtime details. The scheduling and report SHALL interleave real and shuffled conditions by model seed and α, list device distribution, identify cross-card repeats and limit comparisons whose device is fully confounded with branch.

#### Scenario: Continue a portable trajectory
- **WHEN** a complete checkpoint and its verified inputs are explicitly transferred to a different local path, instance or allowed GPU and both the environment probe and latest validation replay pass
- **THEN** optimizer and RNG state, history, selected best state and ledger are restored without retraining completed epochs, and the next epoch records the new environment segment

#### Scenario: Pause a failing migration while preserving valid work
- **WHEN** source, graph weight, seed or checkpoint digest differs, replay exceeds tolerance, or the requested formal GPU is unsupported
- **THEN** no further update occurs on that trajectory, diagnostic and original files remain available, and previously completed valid conditions retain their identity

### Requirement: T010 enforces its independent resource and cost gates

The entry SHALL follow the r0 resource and timing gates of T007 §4 with one worker, one CPU thread, available memory ≥6 GiB, target disk space ≥5 GiB, process-tree RSS ≤8 GiB monitored at most every 5 seconds, 60 minutes per trajectory and 15 minutes per 10-epoch cost sample. T010 SHALL charge all active execution including prep, failures, migration, replay, report and recomputation to a portable independent cumulative 8-hour ledger. It SHALL sample only cosine seed 0 α=1 a and shuffled cosine model seed 0 graph seed 0 α=1 a, each for the first 10 epochs, retaining the original trajectories. Use `T10 + 2*(400-10)*median(epoch_seconds[6..10])` to project a complete trajectory. The larger estimate SHALL initialize estimates for remaining fits, subtracting executed portions and requiring spent time plus 1.3 times projected remaining fitting time to fit the budget. After a card change, the first ten full epochs on the new card SHALL update the projection, retaining conservative estimates until sufficient evidence exists. Cost and resource gates SHALL be checked during execution and resume. Gate failure SHALL pause with a machine-readable reason, last complete epoch and all charges preserved; no duplicate charges for completed sample segments or new ledger on migration.

#### Scenario: Admit and resume the two samples
- **WHEN** both 10-epoch samples and the resource and total budget projection pass
- **THEN** full fitting resumes those same trajectories at epoch 11 and expands the remaining matrix under the same ledger

#### Scenario: Change device or exceed limits
- **WHEN** a card changes or the updated estimate, elapsed time, resources or monitor fails a gate
- **THEN** the entry retains existing charges and conservatively updates estimates using measured new-device epochs, or pauses before exceeding authorized work with an explicit reason

### Requirement: T010 reports the complete aligned comparison and recomputes claims

The entry SHALL report each new and historical a along with LastValue and identity-matched SharedRidge on the four test windows, using unclipped original-unit predictions, MAE/MSE/RMSE, negative prediction rate and clipping-to-zero sensitivity. It SHALL retain window, horizon, predeclared training activity, published coverage and cosine coverage breakdowns with node counts, prediction-element counts, shares and errors, using the corresponding true-graph mask for every method and baseline. It SHALL report each graph's original selected α, sensitivity values, same-α comparisons, training and inference timing by GPU type, repetition results and all applicable costs. Only a SHALL contribute to benefit estimates.

For each model seed, T010 SHALL calculate `(B-MAE_cosine)/B` against the historical self MAE and separately the arithmetic mean MAE of the three shuffled cosine a at the common α. A zero B SHALL produce an absolute difference and a non-assessable relative benefit, never a passing comparison by dropping the seed. Both paired comparisons SHALL have ≥2/3 positive seeds and median benefit ≥1%, with mean per-seed cosine RMSE degradation versus LastValue ≤1% overall. A passing prespecified group alone SHALL limit the claim to that group. Complete zero or negative outcomes SHALL remain valid evidence. Failure to meet the criterion SHALL record the reason for no fusion. A qualifying new graph SHALL trigger a same-scope paired per-node error analysis of both real graphs versus self, and fusion SHALL be proposed only with evidence of independent published-graph benefit in a prespecified group not improved by cosine. The entry SHALL retain the fixed-period development scope, previously viewed test data, unknown published cutoff, device-confounding limitations, and the interpretation that the shuffle changes both topology and weights. It SHALL limit attribution to the whole weighted relation and distinguish a future direct occupational-input control and separate fusion protocol.

The report SHALL deliver protocol snapshot, source and environment manifests, commands, historical comparisons, graph audits, aligned keys/months/indices, labels, masks, raw predictions, trajectory histories, frozen selection, repeat and migration receipts and ledger. Recompute SHALL verify the actual delivered files and independently regenerate best epochs, α, historical scores, repeat results, metrics, paired gains, group and fusion judgments from saved evidence without source data or retraining. Incomplete or inconsistent evidence SHALL yield explicit non-success, with reports written outside input evidence.

#### Scenario: Recompute a delivered run on another machine
- **WHEN** the complete saved package is moved and original source data and graph paths are unavailable
- **THEN** saved-only recomputation reproduces selection, all metrics and verdicts, with identical evidence identities, and leaves saved inputs intact

#### Scenario: Preserve a zero-benefit outcome or reject incomplete evidence
- **WHEN** the valid comparison is negative or a reference MAE is zero, or a required trajectory, prediction, label or receipt is missing or fails a check
- **THEN** the entry reports the valid limited or negative outcome and non-assessable gains as applicable, or emits an incomplete/failed result that cannot support a formal conclusion

### Requirement: T010 delivers independent software verification

The entry SHALL provide a runnable small fixture exercising the entire 48-condition matrix, historical receipt import, graph mapping and controls, operator and gradient equivalence, resource and cost gates, recovery, selection, report and saved-only recomputation through its public stages. Software checks SHALL cover two supported GPU identities, relocated paths, cross-instance and cross-card resume, continuous versus interrupted training, latest-state replay, rejection of missing or misaligned historical artifacts, graph/weight/seed mismatches, nonfinite values, excessive repeat or migration differences, missing delivered files, test isolation and output isolation. Fixture execution SHALL mark reduced epochs and synthetic data explicitly, and evidence SHALL distinguish actual CUDA observations from simulated device metadata or injected failures, identifying untested operational scope. No real-data formal experiment SHALL be launched by implementation or verification.

#### Scenario: Independently verify software with a small matrix
- **WHEN** a reviewer runs the fixture and examines the actual saved directory and its failure cases
- **THEN** the complete fixture matrix and recomputation can be checked independently, simulated migration is identifiable, actual GPU evidence is recorded only where observed, and fixtures cannot qualify as formal experiment evidence
