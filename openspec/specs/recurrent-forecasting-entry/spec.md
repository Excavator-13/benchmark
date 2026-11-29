# recurrent-forecasting-entry Specification

## Purpose

Provide a protocol-isolated CPU GRU/LSTM entry whose selected weights, rolling-window evaluation, diagnostic evidence, saved results and recovery state agree with the existing P02 effective-training protocol. Establish software readiness through fixtures while leaving real-data execution and scientific acceptance to research work.

## Requirements

### Requirement: Protocol-isolated recurrent training

The staged entry SHALL identify `P2-effective-training-L6-H3-v3` as a distinct successor to v2 and its inherited v1/P01 basis. V3 protocol provenance SHALL bind the immutable v3 document and the ordered v2 and v1/P01 ancestor identities into effective conditions, provenance, selection, reports and recovery checks. Formal v3 fit SHALL accept only r0/count with GRU. Each v3 candidate and repetition SHALL begin from its seed's default initialization. V1/v2 fits, selections, checkpoints, diagnostic reports or test results SHALL NOT be resumed, relabeled, mixed or counted as v3 evidence. Existing v1/v2 evidence and verdicts SHALL remain unchanged. Legacy runners and T009 behavior SHALL remain unchanged.

#### Scenario: A new v3 candidate begins from default initialization
- **WHEN** a v3 candidate or required a/b repetition is fitted for a supported seed
- **THEN** it starts from that seed's default initialization and receives a fresh non-overwriting v3 identity without loading v1/v2 weights or history

#### Scenario: A v2 artifact is supplied to a v3 operation
- **WHEN** v2 evidence is supplied to v3 selection, readiness, formal report or resume, including when its arrays match a v3 fixture numerically
- **THEN** the operation rejects the scientific-version or protocol-lineage mismatch before test access and leaves the historical evidence unchanged

#### Scenario: An unsupported formal model or dataset is requested
- **WHEN** formal v3 execution is requested for region, r2, LSTM or a graph comparison
- **THEN** the entry rejects the request explicitly and schedules no additional block

#### Scenario: Canonical identity across supported schemas
- **WHEN** temporary r0, region or r2 Parquet rows arrive out of order with skills repeated across contexts
- **THEN** the entry preserves distinct context-qualified nodes, sorts them canonically and aligns observations, predictions and saved keys

#### Scenario: Invalid input fails before fitting
- **WHEN** a model or mode is unsupported, keys are duplicated, months are missing or values are negative or nonfinite
- **THEN** the entry reports the offending condition before fitting or publishing a successful checkpoint

#### Scenario: Inherited protocol identity changes
- **WHEN** a bound v3, v2 or v1/P01 protocol document is missing or differs from its recorded identity
- **THEN** formal preflight or recovery rejects the mismatch explicitly rather than publishing complete v3 evidence

### Requirement: Training-only RMS preprocessing

The entry SHALL compute one scalar `max(1, sqrt(sum(y^2)/(N*27)))` in float64 over all nodes and the 27 unique training observation months only. It SHALL freeze and record that scale and its input identity, divide inputs and targets by it, use CPU float32 model arithmetic and inverse-transform predictions without changing node or horizon loss weights. Node/window recurrent states SHALL reset independently. Per-node normalization or validation/test-dependent scaling SHALL NOT substitute for this definition.

#### Scenario: Held-out observations change
- **WHEN** validation/test observations change while training observations and seed remain fixed
- **THEN** RMS, initialized parameters and training-only update trajectories remain unchanged

#### Scenario: Constant zero and independent state
- **WHEN** the fixture contains all-zero training observations and repeated identical windows
- **THEN** scale is 1, numerical outputs remain finite and each window prediction is independent of prior window evaluation order

### Requirement: Full-window optimization and immutable checkpoint selection

Each complete v3 protocol fit SHALL perform exactly 400 epochs and 7,600 updates, with 19 updates per epoch in training-start order 0..18, accumulating all node/horizon errors for a complete window with denominator `N*3` before one optimizer step. It SHALL retain the inherited Adam defaults, selected learning rate and complete-gradient L2 clipping at 1, and record pre-clip norms, clipping events and update counts. Checkpoint selection SHALL continue to use validation original-unit MSE over steps 1..400, choosing the earliest exact tie, and immutable model/optimizer snapshots. Fixed-parameter reevaluation SHALL reproduce saved validation metrics within the documented CPU tolerance no greater than 1e-6. Shorter development fixtures SHALL NOT qualify as complete v3 trajectories.

#### Scenario: A 200-epoch trajectory is not v3 complete
- **WHEN** a formal request supplies 200 epochs or saved evidence contains only 200 ordered epochs under v3
- **THEN** the request or evidence is rejected as incomplete and cannot pass v3 readiness or unlock final testing

#### Scenario: The selected checkpoint precedes epoch 400
- **WHEN** a controlled 400-epoch trajectory improves early and subsequently worsens
- **THEN** restored weights and matching optimizer state reproduce the selected earlier checkpoint rather than the final epoch

#### Scenario: Best epoch precedes final epoch
- **WHEN** a controlled v3 trajectory improves early and subsequently worsens
- **THEN** final restoration and saved best weights reproduce the early checkpoint, its matching optimizer state and validation score rather than the last epoch

#### Scenario: Uneven chunks preserve global weighting
- **WHEN** node counts do not divide the configured chunk size and contexts differ in size
- **THEN** an update agrees with the complete-window global-mean reference within the declared tolerance, with exactly one step per window and clipping after all chunks

#### Scenario: A 100-epoch invocation cannot pass v2 formal controls
- **WHEN** a request supplies 100 epochs under formal purpose or a saved trajectory stops at epoch 100
- **THEN** the request is rejected or the saved trajectory is incomplete for v2, and it cannot unlock final testing

### Requirement: Selection and readiness precede four-window test reporting

V3 learning-rate selection SHALL compare exactly `{1e-3, 3e-3}` on seed 0 by best validation original-unit MSE, prefer the smaller rate on an exact tie, preserve both candidate records and reuse the winning seed-0 trajectory as repetition a. Required a/b evidence for seeds 0/1/2 SHALL use independent same-condition fits, and b SHALL NOT select configurations. No command SHALL automatically schedule data or model blocks outside r0/GRU.

Final testing SHALL remain explicit and occur only after v3 selection and all required validation diagnostic and repetition gates pass. It SHALL preserve the inherited windows, horizons, labels and aggregation definitions. Test observations SHALL NOT select a configuration, checkpoint or readiness result.

#### Scenario: Validation failure prevents test access
- **WHEN** any v3 learning, completeness, budget-tail, identity or repetition gate is failed or incomplete
- **THEN** no successful formal report is produced and the test-period access sentinel remains untouched

#### Scenario: Test labels are inaccessible during selection
- **WHEN** fitting, learning-rate selection and validation readiness checks run with a test-access sentinel
- **THEN** none requests test labels, and only the later explicit report operation accesses them

#### Scenario: Four rolling windows have unequal errors
- **WHEN** a fixture gives different errors at test starts 24..27
- **THEN** saved starts, months and arrays cover every window, MAE/MSE aggregate all `4*N*3` elements and RMSE is the square root of aggregate MSE

#### Scenario: Learning-rate tie and missing repeat
- **WHEN** seed-0 candidate scores tie or validation repetition evidence is missing
- **THEN** the smaller rate wins the tie, and missing repetition remains explicitly incomplete and cannot unlock a formal test report

### Requirement: Learning diagnostics implement the existing gates

V3 evidence SHALL save fixed-parameter original-unit train/validation scores at initialization, epochs 10/50/100/200/300/400 and the selected checkpoint, distinguish online mixed-parameter loss from fixed-checkpoint MSE, and retain the complete ordered 400-epoch validation history. Readiness SHALL require exactly 400 epochs and apply the inherited finite-trajectory and learning gates without changing their thresholds: at least 2/3 a seeds with train-MSE reduction >=10% and validation-MSE reduction >=5% from initialization, at least 2/3 with validation-MAE improvement >=5% over Zero, and every required same-condition a/b validation MAE difference satisfying `abs(a-b)/max(1,a,b) <= 1e-6`.

The v3 budget-tail gate SHALL compare best validation MSE through epoch 320 (`b320`) with best validation MSE through epoch 400 (`b400`) using `(b320-b400)/max(1e-12,b320)`, with both-zero treated as zero. At least 2/3 a seeds SHALL have a value <=1%. V3 readiness SHALL report the boundary values and corresponding minima, each gate, maximum prediction differences and missing/incompatible evidence. It SHALL report `learning_ready=true` only when every required gate passes. V2 `b160`/`b200` evidence or a 200-epoch history SHALL NOT satisfy v3 readiness.

Inherited input/target, hidden-output, prediction-scale, baseline-compatibility and zero-denominator diagnostics SHALL retain their v2 meanings and SHALL NOT select configurations. Readiness SHALL NOT declare research acceptance, graph benefit or full convergence.

#### Scenario: Only the frozen 320-to-400 interval determines the v3 tail gate
- **WHEN** a 400-epoch fixture yields conflicting decisions for the 160-to-200 and 320-to-400 intervals
- **THEN** v3 readiness uses only the `b320`/`b400` interval and retains the 1% and at-least-2/3 thresholds

#### Scenario: Incomplete or mixed-version evidence is presented
- **WHEN** an a/b run, diagnostic point, complete epoch history or v3 lineage binding is missing or belongs to v2
- **THEN** readiness identifies the incompatibility and remains incomplete or failed without using test observations

#### Scenario: Gates pass and fail independently
- **WHEN** saved fixtures place each v3 threshold just below, at or above its limit
- **THEN** diagnostics report exact per-seed and aggregate outcomes, including failing tail/repetition gates despite favorable test-free scores

#### Scenario: Incomplete or all-zero evidence
- **WHEN** histories, a/b pairs or compatible baselines are missing, or Zero validation MAE is zero
- **THEN** diagnostics identify the missing/all-zero condition and do not report readiness as passed or remove an unfavorable seed

#### Scenario: Old and new tail intervals disagree
- **WHEN** a fixture gives conflicting outcomes for v2's 160-to-200 interval and v3's 320-to-400 interval
- **THEN** v3 readiness uses only the frozen 320-to-400 interval, reports the correct minima and retains the same 1% and 2/3 thresholds

### Requirement: Auditable and independently recomputable outputs

Each v3 execution SHALL reserve a fresh non-overwriting identity and record scientific version, ordered protocol lineage, exact command/configuration, seed/repetition/candidate role, source identity, data/split identity, environment and resource settings, status and linked artifacts. New v3 identities SHALL be distinguishable from all v1/v2 identities. Failed and incomplete v3 attempts SHALL retain their status and available evidence. No old result or cost entry SHALL be overwritten, dropped or relabeled.

#### Scenario: Historical and v3 records coexist
- **WHEN** new v3 outputs are created beside existing v1/v2 records
- **THEN** new identities identify v3 explicitly and every historical artifact and failed result remains unchanged

#### Scenario: Source data are unavailable to a reviewer
- **WHEN** a completed fixture result is checked after demand/graph files and model-fitting interfaces become inaccessible
- **THEN** saved arrays, keys, masks and metadata still reproduce every reported metric, including all four test windows and group counts

#### Scenario: Collision or failed seed
- **WHEN** an output already exists or one requested seed fails
- **THEN** existing artifacts are preserved, the collision is rejected, and summaries retain the failed/incomplete seed without claiming a complete successful comparison

#### Scenario: Historical evidence remains historical
- **WHEN** v2 outputs are published alongside existing v1 runs and frozen reports
- **THEN** existing files remain unchanged, new identities identify v2 explicitly, and no old scores or partial repeats are promoted into a complete comparison

### Requirement: Saved-only checks reject incompatible evidence

Recompute, same-seed compare and readiness diagnostics SHALL read only saved evidence and write one exclusive compact JSON report to an explicit destination outside input directories. Reports SHALL identify consumed inputs, checker identity, tolerances, decisive differences and pass/fail/incomplete status; checks SHALL NOT retrain, read original demand/graph data or modify inputs. Same-seed comparison SHALL reject differing scientific versions, inherited protocol identities, data contents, canonical keys, split/protocol content, model, seed, selected learning rate, effective configuration or execution conditions even when predictions happen to match. After final reporting it SHALL also compare test predictions and normalized test MAE with the same repetition bound. A usable destination SHALL retain a failure report and a nonzero exit on failed/incomplete checks.

A saved-only operation that does not support a historical scientific version SHALL return an explicit non-success with an actionable version incompatibility and the original runner reference. It SHALL NOT infer the current protocol from matching shapes, epoch count or equal predictions, overwrite the old verdict, or upgrade v1 evidence into v2. Mixed-version selection, diagnostics and formal reporting SHALL fail before reading test observations.

#### Scenario: Identical outputs conceal a condition mismatch
- **WHEN** saved runs have identical predictions but different seeds, data hashes or protocol contents
- **THEN** same-seed comparison fails with the specific mismatch rather than accepting numerical equality

#### Scenario: Checks cannot overwrite inputs
- **WHEN** a check targets an existing report or any path inside a consumed run
- **THEN** it rejects the destination without changing the report or input evidence

#### Scenario: Equal arrays from different scientific versions
- **WHEN** v1 and v2 evidence contains identical saved predictions
- **THEN** mixed-version comparison or readiness refuses the scientific mismatch without mutating either input or treating numerical equality as compatibility

### Requirement: Resource preflight and cost limits are enforceable

Formal v3 operation SHALL retain the existing batch and ledger identity and enforce the cumulative active 12-hour limit across historical measured/replayed time, budget debits, failed/interrupted/replayed work and v3 work. It SHALL retain the inherited per-fit 60-minute limit, initial ten-epoch sample limit of 15 minutes, one-worker/single-thread conditions, memory >=6 GiB, output disk >=5 GiB, worker-tree RSS stopping line of 8 GiB sampled at intervals <=5 seconds, and existing monitor-failure stop behavior.

The conservative v3 single-fit estimate SHALL be `1.3*(setup+2*400*t)`, where `t` is the measured median complete-epoch time over epochs 6..10 from that same candidate. The candidate SHALL continue after its sample without a duplicate fit. Per-block cost evidence SHALL distinguish measured, replayed, debited and estimated values and calculate remaining cumulative budget using existing ledger semantics. The earlier aggregate seven-fit estimate of approximately 3,382.7 seconds SHALL be treated only as a planning estimate and SHALL NOT substitute for a new preflight or the measured first-candidate cost gate. Insufficient budget, resources or monitoring SHALL stop the block before additional fits or test access. Software fixtures SHALL use temporary ledgers only.

#### Scenario: A cost sample passes but projected effective budget does not
- **WHEN** the same candidate completes its ten-epoch sample but the existing ledger, debit and conservative projection exceed a cumulative, fit or resource limit
- **THEN** the entry stops before further training or testing and preserves all prior ledger entries and measured/debited/estimated distinctions

#### Scenario: Aggregate estimate is supplied as authorization
- **WHEN** a formal v3 run is attempted using the earlier 400-epoch estimate without fresh preflight and the measured first-candidate cost gate
- **THEN** the entry does not treat that estimate as measured cost or authorization to continue

#### Scenario: Controlled resource or time breach
- **WHEN** an injected clock/resource sampler crosses a limit or monitoring fails
- **THEN** execution stops the affected block, preserves the last complete recovery point and records the reason and consumed budget instead of proceeding

#### Scenario: A sample resumes without double fitting
- **WHEN** a candidate completes its ten-epoch sample within the limits and passes the cost check
- **THEN** continuation retains the same trajectory and already-consumed budget, and estimates for unmeasured encoders/datasets remain unknown

#### Scenario: Old spending and a conservative debit leave insufficient budget
- **WHEN** an existing fixture ledger has prior v1 spending and a conservative debit makes the proposed work exceed 12 hours
- **THEN** the new work pauses or fails before training/test access, preserves ledger identity and old entries, and reports measured time and debited budget separately

#### Scenario: Debit registration is repeated or malformed
- **WHEN** a stable debit is registered twice or a caller tries to change it, use an unknown kind, or supply a negative or nonfinite amount
- **THEN** an identical registration does not double-charge and every invalid mutation is rejected without changing existing ledger entries

### Requirement: Atomic recovery is separate from best-model selection

V3 recovery SHALL publish complete epoch-boundary state with the v3 scientific version and ordered v3/v2/v1 protocol identities, current model/optimizer state, random states, complete history, best snapshot, next-window position and continuing ledger references. Resume SHALL use a fresh identity linked only to a compatible interrupted v3 parent and SHALL count replay cost. V1/v2 checkpoints SHALL NOT be extended or relabeled as v3. Recovery SHALL preserve the cumulative ledger and prior historical records.

#### Scenario: Cross-version or short-trajectory recovery is requested
- **WHEN** resume receives v1/v2 state or a v3 checkpoint that does not match the 400-epoch protocol identity
- **THEN** recovery rejects it explicitly without overwriting the parent, resetting cost or presenting it as complete v3 evidence

#### Scenario: Interrupted execution matches uninterrupted training
- **WHEN** a short deterministic v3 fixture is interrupted inside an epoch and resumed from its preceding completed epoch
- **THEN** final parameters, best selection and validation outputs agree with uninterrupted execution within tolerance, with replay cost retained

#### Scenario: Legacy or damaged checkpoint
- **WHEN** recovery requests a legacy checkpoint missing identity/random/position state or a truncated v3 checkpoint
- **THEN** it fails with an actionable incompatibility/corruption reason and leaves all existing evidence unchanged

#### Scenario: Cross-version continuation is requested
- **WHEN** a v1/v2 checkpoint is passed to the v3 resume operation
- **THEN** it rejects the scientific incompatibility before training, retains parent evidence and cumulative ledger identity, and explains that v3 requires a fresh initialized trajectory

### Requirement: Software readiness stays separate from research execution

The entry SHALL retain explicit development/formal purpose and keep synthetic/short development evidence outside formal research namespaces. Formal v3 controls SHALL enforce r0/GRU, exact 400-epoch trajectory and ordered protocol lineage. Implementation and independent verification SHALL use synthetic or temporary data only, SHALL NOT access real research test-period observations, write the real ledger, edit research protocols/plans/decisions/indexes or historical evidence, execute formal fits, or declare T006 complete. A software PASS SHALL establish software readiness only. Research-side protocol finalization, fresh preflight, measured cost authorization, experiment execution and scientific acceptance SHALL remain separate.

#### Scenario: Software verification exercises v3 controls
- **WHEN** synthetic fixtures exercise 200-epoch rejection, v2-as-v3 rejection, 400-epoch diagnostic gates and cost stops
- **THEN** checks establish software behavior without real research data, real ledger changes or a claim that T006 is complete

#### Scenario: Development invocation targets the formal namespace
- **WHEN** development output resolves inside `research/runs/`
- **THEN** the entry rejects it before creating output or starting a worker

#### Scenario: Independent software verification completes
- **WHEN** the regression, fixture integration, saved-only checks and resource/recovery failure tests pass
- **THEN** software readiness can be reported without real-data execution, new scientific conclusions or research-task acceptance
