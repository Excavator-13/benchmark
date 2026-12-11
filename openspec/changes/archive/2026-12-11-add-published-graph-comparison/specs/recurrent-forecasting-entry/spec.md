## ADDED Requirements

### Requirement: T007 runs the frozen published-graph comparison

The recurrent forecasting entry SHALL provide explicit T007 training and reporting for `r0`, `region` and `r1` count data, identified as `P2-published-graph-L6-H3-v1`. The formal data, GRU fitting conditions, fixed fusion strengths and complete paired matrix SHALL follow `research/phases/P02/t007-published-graph-protocol.md` §§1–2. Each a/b trajectory SHALL start independently from the paired model seed's default initialization. Saved T006 fits retain their original identities and SHALL be accepted only as reference evidence for T007.

#### Scenario: Enumerate the formal cohort
- **WHEN** a formal plan is resolved for any supported granularity
- **THEN** it lists the exact self, published and degree-preserving controls and independent a/b repetitions from §2, with §1's fixed fit settings, P01 windows and training-only RMS

#### Scenario: Reject incompatible fit evidence
- **WHEN** a formal request changes a frozen condition or supplies a T006 fit as a T007 trajectory or resume parent
- **THEN** the entry refuses the request before fitting or admitting the evidence to the formal cohort

### Requirement: T007 graph fusion preserves full-window GRU training

T007 SHALL apply the fixed, parameter-free incoming-neighbor residual immediately before the shared prediction head as defined in the T007 protocol §2. Each graph branch SHALL use all distinct non-self incoming neighbors in the same context, including neighbors across compute chunks, with zero message for a node with no incoming edges. Gradients SHALL include the neighbor path. All branches SHALL have the protocol parameter count, independent node/window recurrent state, and a globally weighted full-window gradient clipped once before one Adam update per training window.

#### Scenario: Alpha zero and an isolated node use the same-weight self prediction
- **WHEN** identical weights and inputs are evaluated through the self and graph paths with α=0, or at an isolated node with α nonzero
- **THEN** the corresponding predictions match and the isolated node's message is zero. All three branches report 3,459 trainable parameters

#### Scenario: An incoming neighbor is in a different chunk
- **WHEN** an asymmetric graph fixture has incoming edges spanning uneven chunks and repeated skill IDs in distinct contexts
- **THEN** predictions and window gradients agree with the full-context reference within the recorded numeric tolerance, independent of chunk boundaries, and the optimizer steps once after the complete window

### Requirement: T007 binds published edges, shuffle controls and coverage to canonical nodes

The training and report entries SHALL validate source graph SHA-256, canonical node identities and the true published graph's non-self endpoint mask using T007 protocol §2 and the per-node bundles identified in `research/analyses/p02-t006-baseline-followup-20261205-01/report.md` under 发布图邻居覆盖. They SHALL map r1 `row_id` and `col_id` as skill IDs within `r1_id`. All branches and simple baselines SHALL share the real graph's coverage mask. The shuffled controls SHALL follow the protocol's DDS v2 settings, with context-local directed degree preservation, audited changes and reuse across the exact axes specified by §2.

#### Scenario: Match r1 evidence even when file paths differ
- **WHEN** r1 training preflight and reporting receive the published graph and canonical prediction keys
- **THEN** graph source hash, key order, mapped-edge structure and every coverage bit match the offline reference. Serialized bundle metadata paths do not determine equality

#### Scenario: Reject invalid graph evidence
- **WHEN** graph content, ordered keys or any coverage bit differs, or a required DDS v2 control fails, leaves a nonempty context unchanged or duplicates a control edge set
- **THEN** the affected granularity is paused with structural evidence and the mismatched artifacts cannot authorize a fit or report

### Requirement: T007 freezes validation decisions before test access

The entry SHALL select each post-training checkpoint and the shared graph α by the validation-only rules in T007 protocol §3. It SHALL retain all required fit and validation histories, learning diagnostics, validation predictions and independent a/b comparisons. Test-window observations SHALL enter only the explicit report operation after the complete cohort has passed the protocol's validation admission checks and the selection has been frozen. The report SHALL use the frozen checkpoints and test a/b checks from §3 and calculate the main result from a.

#### Scenario: Resolve checkpoint and fusion ties
- **WHEN** two post-training checkpoints tie or two eligible α candidates tie under the protocol's exact scoring rule
- **THEN** the stored decision applies the corresponding §3 tie rule and records the inputs sufficient to recompute it. Changing b's validation scores cannot select a different α

#### Scenario: Validation evidence is incomplete or incompatible
- **WHEN** a required fit is missing, inconsistent or nonfinite, a learning or repetition admission check fails, or a frozen decision cannot be verified
- **THEN** the report refuses test access and records the cause without publishing a successful formal result

#### Scenario: Test outcomes change after selection
- **WHEN** only test-period values change under an isolated test fixture
- **THEN** the frozen selection and admission decision stay identical, and any failed test a/b check appears as a report failure without changing checkpoint, α, seed or scoring rule

### Requirement: T007 enforces device, cost and recovery admission

Formal execution SHALL enforce the sequential T007 stages, runtime and resource limits, three same-trajectory ten-epoch samples, projection, and cumulative spending specified by T007 protocol §4. Preflight SHALL record the actual device, software, precision and deterministic settings and exercise graph forward and backward on the selected CUDA device when CUDA is requested. T007 SHALL keep a dedicated ledger with machine-readable preflight, measured timings, projections, decisions, and recovery evidence.

#### Scenario: Pass preflight and the ten-epoch cost gate
- **WHEN** the selected runtime passes preflight and the three §4 samples pass all cost gates
- **THEN** the controller records T10, complete epoch timings and projections and resumes those original trajectories from epoch 10 under the same conditions before or as part of executing the remaining matrix. Sample and resumed work are each billed once

#### Scenario: CUDA or budget admission fails
- **WHEN** the requested CUDA graph path fails its probe, the projection breaches a limit, or a running resource, identity, numeric or repetition check fails
- **THEN** the controller records the failing condition, pauses that granularity and retains its last complete epoch when available. Resumption requires a valid compatible checkpoint and remaining budget under §4

### Requirement: T007 reports paired results on the common four-window grid

The official report SHALL implement the methods, saved evidence, aggregation and acceptance arithmetic in T007 protocol §5, including the common four-window identity, primary raw predictions, negative-prediction and clipping checks, and coverage and activity breakdowns. It SHALL retain the selected α and the prespecified sensitivity α and report the published graph's unknown construction cutoff. An independent recomputation from saved evidence SHALL reproduce the report.

#### Scenario: Compute the paired benefit from all controls
- **WHEN** each required prediction and simple baseline has matching keys, labels and windows
- **THEN** the report calculates the same-α shuffled comparator per model seed and applies §5 to the two paired comparisons and the LastValue RMSE constraint. It publishes full-grid and fixed-group metrics, counts and reference differences

#### Scenario: The graph fails the scientific benefit criterion
- **WHEN** a complete valid report has zero or negative benefit, or passes only within a prespecified group
- **THEN** the report preserves the result and applies the claim scope from §5
