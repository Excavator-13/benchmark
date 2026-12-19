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

V3 learning-rate selection SHALL compare exactly `{1e-3, 3e-3}` on seed 0 by best validation original-unit MSE, prefer the smaller rate on an exact tie, preserve both candidate records and reuse the winning seed-0 trajectory as repetition a. Required a/b evidence for seeds 0/1/2 SHALL use independent same-condition fits, and b SHALL NOT select configurations. No v3 command SHALL automatically schedule data or model blocks outside r0/GRU.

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

### Requirement: Validated and frozen recurrent experiment configuration

The staged entry SHALL accept a structured experiment configuration declaring the scientific protocol, supported dataset granularity, mode, model, and an ordered list of tiers with unique IDs, epoch budgets, fixed diagnostic epochs and tail endpoints. It SHALL validate the schema and supported scope, increasing tier budgets, sufficient epochs for cost sampling, strictly ordered in-range diagnostic epochs including the final epoch, and tail endpoints with `0 < start < end = epochs`. Invalid or incomplete configuration SHALL fail before worker launch or test access.

Training, selection, cost estimation, diagnosis, recovery, reporting and saved-only checks SHALL consume the same validated configuration for the selected tier. The entry SHALL preserve an immutable normalized configuration snapshot and bind its SHA-256, the frozen protocol content and ordered lineage hashes, and the tier ID to the affected evidence. Equivalent formatting SHALL produce the same configuration hash. Before consuming evidence, the entry SHALL verify its saved bindings and reject missing, tampered or incompatible snapshots, even when the supplied path, run scores or epoch counts match. Existing r0 v3 commands and historical artifacts SHALL remain usable with their original fixed settings, identity fields and stage behavior without a new configuration or hash.

#### Scenario: Malformed tier is supplied
- **WHEN** a tier configuration repeats an ID, has invalid diagnostic epochs, or declares a tail interval outside its budget
- **THEN** validation rejects it before reserving execution output, starting a worker or reading test observations

#### Scenario: Configuration changes while the protocol stays the same
- **WHEN** a stage is given a configuration that changes the bound diagnostics, tail endpoints or another effective field of the saved plan, including when the file path is unchanged
- **THEN** the entry rejects the mismatched configuration hash before consuming the evidence or reading test observations

#### Scenario: Original r0 v3 input has no configuration hash
- **WHEN** the entry receives an existing v3 command or a compatible historical r0 v3 artifact in its original format
- **THEN** it applies the original v3 controls and reads the historical fields without rewriting the artifact

### Requirement: Reusable validation and follow-up stage rules

For a configured staged experiment, the entry SHALL determine admissible next operations from the selected tier, the verified same-tier selection and a-stage evidence, and the continuing ledger. A pass of every a-stage gate SHALL admit independent same-tier b under the frozen conditions. Full readiness SHALL require all required a/b pairs to pass. A complete a-stage with only the tail gate failed SHALL admit an explicitly requested next tier only when it is the next configured tier and current remaining budget covers its complete matrix using predecessor measurements. Each transition SHALL bind to the saved predecessor, configuration and ledger and SHALL be usable once. The follow-up SHALL start fresh and pass its own preflight and cost sample gate. Other failed or incomplete a-stage evidence, a tail failure in the final tier, and a failed repetition SHALL retain evidence and stop. Shared execution SHALL derive the applicable epoch budget, diagnostics and tail interval from the resolved configuration at each tier.

#### Scenario: A configured next tier is blocked
- **WHEN** the same-tier a-stage is incomplete, there is a second failing gate, the tail gate fails in the final tier, or the projected next matrix exceeds the remaining budget
- **THEN** the stage rules decline follow-up and retain the gate and budget evidence without accessing test labels

#### Scenario: Another supported combination runs from configuration alone
- **WHEN** a synthetic acceptance run provides a new configuration for an already supported granularity distinct from region and different tier budgets, with synthetic data and a temporary ledger
- **THEN** the same public entry points and stage rules support training and selection, the a-stage gate, cost-gated follow-up, same-tier recovery and a/b readiness, the explicit four-window report, and saved-only recomputation without changes to Python code or a code-level registration
- **AND** the formal entry rejects that acceptance configuration

### Requirement: Region protocol and tier identity

The staged entry SHALL support `P2-effective-training-L6-H3-v4-region` for formal `region/count/GRU` only. It SHALL require the D045 configuration with 400 as its initial tier and 600 as its only follow-up and a frozen binding between the configuration and the region protocol with ordered region, v3, v2 and v1/P01 ancestry. Preflight, effective conditions, provenance, checkpoints, selection, diagnostics, reports and saved-only checks SHALL bind the protocol and configuration hashes, tier, data and canonical region node/split identities and the relevant run or block identities. Fits, resumes and reports SHALL use fresh, non-overwriting identities and preserve failed and incomplete evidence. The same-tier a/b condition SHALL also bind the same seed, selected learning rate, effective settings and machine and software environment.

The entry SHALL reject evidence with missing or incompatible bindings before using it for region selection, a-stage admission, readiness, reporting, comparison or recovery. The 600-epoch entry SHALL use 400-epoch evidence solely for follow-up eligibility and cost projection. Compatible same-tier recovery SHALL resume only an interrupted parent at the last complete epoch with its current model/optimizer and random state, complete history, best snapshot and continuing ledger references. It SHALL record replay costs and retain the original parent. Existing r0/count/GRU v3 commands and saved evidence SHALL remain valid under their v3 contract.

#### Scenario: Scores are equal across protocols or tiers
- **WHEN** r0 v3 or region 400-epoch evidence is provided to a region 600-epoch selection, readiness, report, same-condition comparison or resume operation
- **THEN** the operation rejects the identity mismatch before training or test access and preserves the supplied evidence

#### Scenario: A tier has different effective conditions
- **WHEN** same-tier evidence carries different region data, canonical keys, split, protocol content or same-seed execution conditions
- **THEN** the operation rejects the incompatible evidence even if its predictions match

#### Scenario: Formal region scope or protocol is invalid
- **WHEN** formal preflight or fit requests another dataset, mode or model, a non-D045 configuration or tier, or a missing, unfrozen or mismatched protocol or configuration binding
- **THEN** it fails explicitly before launching a fit

#### Scenario: An interrupted region fit resumes
- **WHEN** a compatible same-tier run resumes after interruption within an epoch
- **THEN** the new run links the parent and resumes from the last complete epoch, with matching final selection and validation outputs within the inherited tolerance and with replay costs retained

### Requirement: Fixed region trajectories and validation-only selection

Each region tier SHALL reuse the inherited L6/H3 split, deterministic single-thread CPU GRU/Adam setup, full-window updates and immutable checkpoint selection. It SHALL compute the inherited scalar RMS from the 27 training observation months over the region nodes and preserve canonical context-qualified keys. The D045 configuration SHALL require exactly 400 epochs and 7,600 updates or exactly 600 epochs and 11,400 updates, with 19 updates per epoch over training starts `0..18`. For each trajectory it SHALL select the minimum original-unit validation MSE from epoch 1 through the configured tier endpoint, with the earlier epoch winning an exact tie. It SHALL save complete ordered validation history, the corresponding immutable best model/optimizer states and fixed-parameter original-unit train/validation diagnostics at initialization, the configured epochs, and the selected checkpoint. The 400-epoch configuration SHALL specify 10/50/100/200/300/400 and the 600-epoch configuration SHALL include those points plus 600.

Each tier SHALL begin both seed-0 candidates at the seed's default initialization and compare exactly `1e-3` and `3e-3` by their best validation original-unit MSE, resolving exact ties in favor of the smaller rate. It SHALL retain both candidate records and link the winner as seed-0 a. It SHALL fit seed 1 and 2 a independently from default initialization at that rate. The tier SHALL keep the region node and validation split identities fixed and report compatible Zero, LastValue and Ridge validation metrics. Only the inherited Zero improvement threshold determines the baseline-performance gate.

#### Scenario: Selection has exact ties
- **WHEN** a complete same-tier fixture ties across checkpoints and between candidate learning rates
- **THEN** it selects the earliest tied checkpoint and the smaller learning rate and links the winning candidate as seed-0 a without another fit

#### Scenario: A region 600-epoch trajectory stops at epoch 400
- **WHEN** region 600-epoch evidence has only 400 completed epochs or lacks the required epoch-600 diagnostic
- **THEN** it remains incomplete for selection and readiness regardless of its validation scores

#### Scenario: Held-out region observations change
- **WHEN** held-out observations change with training observations and seed fixed
- **THEN** the training-only scale, initialization and training updates remain the same and predictions stay aligned to canonical region keys

### Requirement: Region a-stage admission and one bounded follow-up

The region entry SHALL evaluate the frozen selection and all three a runs before permitting any b fit. The a-stage SHALL verify matching identities, complete ordered trajectories and diagnostics, finite losses, gradients, parameters and predictions, and compatible baselines. At least two of three a seeds SHALL show both a training MSE reduction of at least 10% and a validation MSE reduction of at least 5% from initialization at the selected checkpoint. At least two of three SHALL show validation MAE improvement of at least 5% over Zero. A zero Zero MAE SHALL be reported as a diagnostic condition and SHALL prevent gate passage.

For each a seed let `bK` be the minimum validation MSE from epoch 1 through epoch K. The tail gate SHALL use the configured endpoints, `b320` and `b400` in the 400-epoch tier and `b480` and `b600` in the 600-epoch tier. It SHALL record the minima and compute `(b_start-b_end)/max(1e-12,b_start)`, with both minima zero yielding zero. At least two of three a seeds SHALL be at or below 1%.

Only a pass of every a-stage gate SHALL admit independent same-tier b fits for seeds 0, 1 and 2 at the frozen rate and from their default initializations. Full readiness SHALL require three complete, finite, identity-compatible a/b pairs satisfying `abs(a-b)/max(1,a,b) <= 1e-6` on validation MAE for all pairs and SHALL report maximum prediction differences. The entry SHALL retain failed or incomplete diagnostics and SHALL stop the tier when a required repetition fails. It SHALL keep `learning_ready` false before full readiness. The b fits SHALL have no role in selection.

Under D045, the shared stage rules SHALL allow one explicitly requested 600-epoch tier only after 400-epoch evidence records four completed fits, the tail gate failed, every other a-stage gate passed, and measured cost evidence shows that the remaining original balance covers a complete 600-epoch matrix. The entry SHALL preserve the 400-epoch evidence and skip its b fits on that route. The new tier SHALL restart both learning-rate candidates and required confirmations from default initialization and generate its own selection and diagnostic evidence. A tier SHALL have at most seven complete fits, and the follow-up route at most eleven complete fits overall.

#### Scenario: Three a runs pass but b is absent
- **WHEN** all region a-stage gates pass and one or more same-tier b runs are missing
- **THEN** b fits are eligible, full readiness stays incomplete and 600-epoch follow-up is ineligible from a passed 400-epoch a-stage

#### Scenario: Only the 400-epoch tail gate fails
- **WHEN** the four required 400-epoch fits and compatible baselines are complete, the tail gate alone fails, and current remaining budget covers the full 600-epoch tier using the 400-epoch measurements
- **THEN** the entry saves the 400-epoch decision, refuses 400-epoch b fits, and permits one fresh 600-epoch follow-up subject to its own fresh preflight and sample gate

#### Scenario: A tail failure coexists with missing or failed evidence
- **WHEN** the 400-epoch tail gate fails and the a-stage identity, completeness, numerics, learning or baseline evidence is failed or incomplete
- **THEN** the entry records each gate outcome and permits neither b nor a new tier

#### Scenario: The two tail intervals disagree
- **WHEN** an ordered 600-epoch trajectory produces different outcomes for 320-to-400 and 480-to-600
- **THEN** the 600-epoch decision uses only 480-to-600 and retains the 1% and two-of-three thresholds

#### Scenario: The follow-up fails or is requested again
- **WHEN** the 600-epoch a-stage fails, a required a/b repetition fails in either tier, or a second 600-epoch block is requested
- **THEN** the entry preserves all available evidence and declines further tier escalation

### Requirement: Region tiers enforce continuing ledger and resource gates

Formal region stages SHALL use the original T006 batch and ledger and enforce the cumulative 12-hour active execution limit with historical spending, measured/replayed time, registered debits, cost samples, failed/interrupted work, recovery and verification. Each tier SHALL require fresh preflight for the first candidate and a first-ten-epoch sample on that same trajectory. For resolved tier endpoint `E`, the upper fit estimate SHALL be `1.3*(setup+2*E*t)` where `t` is the median wall time of complete epochs 6 through 10. The cost gate SHALL project the tier's full outstanding matrix, accounting for already billed sample cost once. Entry to a 600-epoch tier SHALL first use 400-epoch measurements to check the entire 600-epoch matrix against the current remaining balance. Continuation past the 600-epoch sample SHALL also require a passing projection from that new candidate's own measurements.

The entry SHALL retain a 15-minute sample limit, a 60-minute single-fit limit, one worker and one thread, startup available memory of at least 6 GiB, free output disk of at least 5 GiB, and an 8 GiB process-tree RSS stopping line sampled at intervals no longer than five seconds. Budget, resource or monitoring failure SHALL halt further training or test access at the last complete recovery point, preserving available artifacts and cost evidence. Measured/replayed, debited and estimated amounts SHALL be distinguishable. A passing sample gate SHALL continue the existing candidate trajectory.

#### Scenario: Historical spending prevents the follow-up
- **WHEN** an eligible tail-only failure has a full 600-epoch projection exceeding the remaining balance after historical charges and debits
- **THEN** the entry refuses the follow-up before its first candidate starts and retains all ledger entries

#### Scenario: Fresh measurements invalidate the preliminary estimate
- **WHEN** 400-epoch timings allow the follow-up but the first 600-epoch candidate's ten-epoch measurements make its outstanding matrix unaffordable
- **THEN** it stops at the complete recovery point, bills the sample once and launches no further fit or test

#### Scenario: A resource watchdog stops a fit
- **WHEN** monitoring fails or a memory, elapsed-time or cumulative budget limit is breached
- **THEN** the entry saves the stop reason, elapsed cost and last complete recovery state and leaves testing blocked

### Requirement: Region testing follows full same-tier readiness

The region entry SHALL keep test labels inaccessible to fitting, selection, a-stage checks, tier switching and readiness. An explicit test report SHALL require the frozen same-tier winning checkpoint, matching full a/b diagnostics with `learning_ready=true`, compatible inputs and passing resource and budget gates before accessing test observations. It SHALL preserve the inherited four rolling test starts `24..27`, H3 targets, labels and aggregation. It SHALL save the predictions, targets, canonical keys, masks, window and month metadata needed to recompute reported scores and group counts from saved artifacts. Saved-only recompute and compare SHALL neither retrain nor read the original source data, and same-seed comparison after reporting SHALL apply the inherited normalized test MAE tolerance and report test prediction differences.

Implementation and independent software verification SHALL use synthetic data and temporary ledgers and keep outputs outside formal research namespaces. Software PASS SHALL establish software readiness only. Formal region execution SHALL require the frozen region protocol and configuration binding, independent software verification, research acceptance of the software, execution authorization, and fresh preflight.

#### Scenario: Early or incompatible report is requested
- **WHEN** a report is attempted after only the a-stage pass, or readiness is failed, incomplete, stale or from a different tier
- **THEN** it refuses to produce a formal report and leaves the test-access sentinel untouched

#### Scenario: Four test windows have unequal errors
- **WHEN** a report is requested after passing full same-tier readiness and the synthetic test windows have unequal errors
- **THEN** it saves all four windows and H3 targets, computes MAE and MSE over all `4*N*3` values and RMSE as the square root of aggregate MSE, and saved-only recomputation reproduces the report with source data unavailable

### Requirement: Saved diagnostics identity covers the complete final payload

The recurrent entry SHALL calculate `diagnostics_sha256` over the complete final diagnostics payload, including a configured stage decision, while excluding only the `diagnostics_sha256` field itself. The report entry SHALL accept a newly written diagnostics artifact when this identity matches and SHALL reject one whose diagnostics content has changed.

#### Scenario: A configured diagnose report is consumed by the report entry

- **WHEN** the diagnose stage writes a diagnostics payload containing its stage decision and the report entry loads that report
- **THEN** the saved `diagnostics_sha256` matches every diagnostics field except itself and the report entry accepts the payload

#### Scenario: Diagnostics content changes after its identity is calculated

- **WHEN** any diagnostics field, including the configured stage decision, changes without updating `diagnostics_sha256`
- **THEN** the report entry rejects the saved diagnostics with an invalid content identity error

### Requirement: Parameterized T006 GRU plans
The staged entry SHALL support frozen v5 `count/GRU` plans for `r0`, `region`, and `r1`. Plans SHALL bind the allowlisted learning rates, target epoch, diagnostics, tail interval, protocol lineage and normalized identity. Rates SHALL come from `{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`, with target epochs 200–1200. Formal plans SHALL require the research binding, fresh preflight and existing cost/resource gates. V1-v4 identities and readers SHALL remain compatible.

#### Scenario: A valid T006 plan selects a supported granularity and budget
- **WHEN** a v5 plan declares `r0`, `region`, or `r1`, count mode, GRU, allowlisted learning-rate candidates, and a target epoch from 200 through 1200 with valid diagnostic and tail boundaries
- **THEN** the entry resolves and freezes a canonical plan snapshot/hash and carries it through fitting, selection, diagnostics, recovery, and reporting

#### Scenario: A v5 plan is outside its accepted range
- **WHEN** a v5 plan names another granularity or model, an unsupported mode or learning rate, an out-of-range epoch target, malformed diagnostics, or an invalid tail interval
- **THEN** the entry rejects it before output reservation or worker launch and preserves existing evidence

#### Scenario: A historical profile is invoked
- **WHEN** a caller invokes an existing v1-v4 plan, CLI path, or saved artifact
- **THEN** the entry retains the historical identity, scope, serialized behavior, and compatibility checks without relabeling it as v5

### Requirement: Same-condition trajectories can extend to a higher epoch target
The entry SHALL continue an interrupted or completed v5 trajectory to a strictly higher epoch target in a new child run. It SHALL inherit training, optimizer, RNG, history, best-checkpoint, data, split, source, environment, protocol and billing state, using the same ledger while preserving the parent. Only the target epoch and its derived diagnostics/tail endpoints may differ. Continuation SHALL NOT count as a new seed or independent initialization.

#### Scenario: A completed trajectory is explicitly extended
- **WHEN** a compatible v5 parent completed at epoch 400 and the caller requests continuation to a valid higher target such as 600 with the same remaining training conditions
- **THEN** the child starts from the parent's last complete training state, retains optimizer/RNG/history and cost lineage, records parent and target plan identities, and trains only the additional epochs

#### Scenario: An interrupted trajectory is resumed
- **WHEN** a v5 parent stopped between complete epoch boundaries and the caller requests continuation to the same or a higher target
- **THEN** the child resumes from the last complete checkpoint with matching optimizer/RNG/window state and retains all replayed and newly incurred time in the original ledger

#### Scenario: A continuation changes another effective condition
- **WHEN** the requested child changes data contents or keys, split, model, seed, learning rate, optimizer controls, preprocessing, protocol ancestry, software source, environment, ledger, or any plan field besides the higher target and its derived diagnostics/tail boundaries
- **THEN** the entry rejects continuation before reserving a child run and leaves the parent and ledger intact

#### Scenario: A target does not increase or parent billing is unverifiable
- **WHEN** the requested target is not greater than the parent target, or parent billing contains a running, missing, incomplete, or replaced ledger entry
- **THEN** the entry refuses continuation without resetting cost or changing parent evidence

### Requirement: Continued candidates retain comparable selection and readiness identity
Selection and readiness SHALL bind target epoch, plan, continuation lineage, data, protocol, environment and ledger. Candidates SHALL reach the compared target. A cohort SHALL use one declared fresh or continuation policy, and cost-paused runs SHALL remain incomplete. Existing validation selection, tie, a/b, readiness, test-isolation and reporting gates SHALL remain unchanged.

#### Scenario: Candidates follow one declared continuation policy
- **WHEN** the plan's learning-rate candidates are each complete at the same target under the same declared fresh or continuation policy
- **THEN** selection compares their validation original-unit MSE under the existing tie rule and records the complete parent lineage where continued

#### Scenario: Fresh and continued candidates are mixed
- **WHEN** a candidate set combines a continuation trajectory with a fresh trajectory in a way not declared by the frozen plan
- **THEN** selection rejects the mixed cohort and readiness remains incomplete without reading test observations

#### Scenario: A candidate stopped by a cost gate is supplied
- **WHEN** a selection or readiness request includes a candidate that did not reach its declared target epoch
- **THEN** it reports the candidate as incomplete and does not use it as a complete selection or readiness result

### Requirement: Formal resume resolves model identity from its request or parent
The public resume command SHALL define or safely inherit the model identity before formal scope validation. If a caller provides `--model`, it SHALL match the validated parent configuration. Formal region resume SHALL pass through the public CLI, preflight, protocol/data/source/environment validation, and inherited ledger checks without accessing an undefined parser attribute.

#### Scenario: Formal region parent supplies the model
- **WHEN** a formal region resume command omits an optional model argument and supplies a valid GRU parent
- **THEN** the command resolves GRU from the parent, performs normal preflight and recovery checks, and does not raise `AttributeError`

#### Scenario: Resume model conflicts with parent
- **WHEN** a resume request explicitly names a model that differs from the validated parent plan
- **THEN** it rejects the request before output reservation and preserves parent artifacts and ledger entries

#### Scenario: Historical parent or incompatible region parent is supplied
- **WHEN** formal resume receives an unsupported historical profile, wrong dataset/model, changed source, or mismatched protocol/ledger identity
- **THEN** it returns a specific non-success through the public CLI without creating a child or altering the parent

### Requirement: V5 supports opt-in CUDA with a bound execution environment
For the effective temporal profiles, the entry SHALL default to CPU and allow explicit CUDA execution only for a resolved v5 GRU or v6 LSTM parametric plan. CUDA execution SHALL use deterministic float32, a usable-device preflight, and device and library provenance. A new CUDA block SHALL use fresh run identities and cost samples within the original ledger budget. Recovery, selection, readiness and device-bound reporting SHALL require compatible execution identities.

#### Scenario: A compatible CUDA device is explicitly selected
- **WHEN** a new v5/v6 fit requests CUDA and an actual CUDA operation succeeds in preflight
- **THEN** the fit initializes from its registered seed on the selected device, records the CUDA device and PyTorch/CUDA build, and trains in float32 under the existing cost, resource and validation gates

#### Scenario: CUDA is unavailable or incompatible
- **WHEN** a v5/v6 request selects CUDA and the installed build cannot execute a CUDA operation on the selected device
- **THEN** preflight reports the device failure before output reservation or worker launch

#### Scenario: A CUDA run resumes in its original environment
- **WHEN** a CUDA child inherits or explicitly selects its parent's device in a matching environment
- **THEN** recovery restores the parent model, optimizer and selected-device RNG state and retains the run and ledger lineage

#### Scenario: Saved evidence has an incompatible execution identity
- **WHEN** a resume overrides the parent device, a recovered or report device environment differs from the recorded fit, or selection or a/b readiness mixes CPU and CUDA evidence or incompatible CUDA environments
- **THEN** the operation rejects that mismatch before fitting or reading test observations and preserves the saved evidence

#### Scenario: Legacy CPU execution or evidence is used
- **WHEN** a historical profile is invoked, with or without an explicit device, or a historical CPU artifact is read
- **THEN** CPU remains the historical execution device, explicit CUDA is rejected for that profile, and saved evidence retains its CPU identity and compatibility

### Requirement: Parameterized T008 LSTM plans
The staged entry SHALL support frozen `P2-effective-training-L6-H3-v6-t008-lstm` (`v6`) `count/LSTM` plans for `r0`, `region`, and `r1`. 计划 SHALL 绑定允许的学习率非空子集 `{1e-4, 3e-4, 1e-3, 3e-3, 1e-2}`、目标 `epochs`（200 至 1200 的整数）、诊断点（须包含 `10`、`tail_start_epoch` 与 `target_epoch`）、末段起点（`tail_start_epoch <= floor(0.8 * target_epoch)`）、研究冻结绑定 `research/phases/P02/protocol-v6-t008-lstm.binding.json` 及其有序祖先文档链（`protocol-v6-t008-lstm.md`、`protocol-v5-parametric-gru.md`、`protocol-v3.md`、`protocol-v2.md`、`protocol.md`）与规范化 plan snapshot/hash。`LSTM` 模型 SHALL 为单层单向 `LSTM(1, 32)` 接共享 `Linear(32, 3)`，每个节点与窗口的 `(h, c)` 均从零开始，仅取最后输出隐状态 `h` 送入输出头，且运行时实测参数量 MUST 等于 `4,579`。

#### Scenario: Research v6 LSTM plan resolves and freezes
- **WHEN** 正式或开发请求加载 `research/phases/P02/t008-r0-lstm-v6-cuda.json`（`r0`/`count`/`LSTM`、候选 `[0.001, 0.003]`、`400` 轮、诊断点 `[10, 50, 100, 200, 300, 320, 400]`、末段 `320..400`）
- **THEN** 入口 SHALL 解析并冻结其规范化 plan snapshot 与 `sha256` 身份，并通过 `v6` 协议文档链与绑定校验

#### Scenario: Out-of-scope or malformed v6 plan is rejected
- **WHEN** `v6` 计划声明了 `GRU` 或其他非 `LSTM` 模型、非 `count` 模式、非 `r0/region/r1` 粒度、越界学习率、不在 `200..1200` 内的目标 epoch、缺少 `10` 或 `tail_start_epoch` 的诊断点，或 `tail_start_epoch > floor(0.8 * target_epoch)`
- **THEN** 入口 SHALL 在预留输出目录或启动训练 worker 之前拒绝该计划并保持既有证据完整

#### Scenario: Tampered binding or ancestor document fails preflight
- **WHEN** `protocol-v6-t008-lstm.binding.json` 缺失、内容偏离允许范围，或绑定链中的任一协议文档（`v6`、`v5`、`v3`、`v2`、`v1`）内容发生变化
- **THEN** 正式 `preflight`、拟合、恢复或诊断入口 SHALL 明确拒绝该版本不匹配，不得发布完整证据

#### Scenario: Observed LSTM parameter count mismatches 4579
- **WHEN** `v6` 模型构建或恢复后的实测可训练参数量不等于 `4,579`
- **THEN** 入口 SHALL 在执行训练前报错拒绝并中止运行

#### Scenario: V5 evidence is supplied to a v6 operation
- **WHEN** 将 `v5` (`P2-effective-training-L6-H3-v5-parametric-gru`) 的已保存证据传入 `v6` 的 `select`、`diagnose`、`report`、`recompute` 或 `resume`
- **THEN** 入口 SHALL 因 `scientific_version` / 协议谱系不匹配而拒绝，且不修改原证据

### Requirement: T008 work uses an independent cumulative ledger
正式 `v6` (`P2-effective-training-L6-H3-v6-t008-lstm`) 运行 SHALL 使用代码绑定的独立 T008 批次与累计账本：`batch_id` 为 `p02-t008-lstm-v6-20261210-01`，账本路径为 `research/reports/p02-t008-execution-20261210-01/ledger.json`。首次正式 `preflight` SHALL 创建该账本并生成唯一的 `ledger_id`，此后所有正式阶段（`fit`、`resume`、`select`、`diagnose`、`stage`、`report`、`recompute`）SHALL 校验保存证据中的 `budget.path`、`budget.batch_id` 与 `budget.ledger_id` 与当前 T008 账本完全一致。入口 SHALL 禁止 `v6` 使用 `T006` 账本，并禁止 `v5` 或历史正式 `region` 运行使用 `T008` 账本。累计有效墙钟上限（12 小时）、单次拟合上限（60 分钟）、10 轮成本样本上限（15 分钟）、可用内存下限（6 GiB）、RSS 停止线（8 GiB）、盘空闲下限（5 GiB）与监控间隔（<= 5 秒）SHALL 保持不变。

#### Scenario: First formal v6 preflight initializes the T008 ledger
- **WHEN** T008 账本文件尚不存在时执行首次 `v6` 正式 `preflight`
- **THEN** 入口 SHALL 在 `research/reports/p02-t008-execution-20261210-01/ledger.json` 创建 `batch_id` 为 `p02-t008-lstm-v6-20261210-01` 的账本，写入非空 `ledger_id` 并记录本次 preflight 成本，同时不触碰 `T006` 账本

#### Scenario: Cross-ledger usage between T006 and T008 is rejected
- **WHEN** `v6` 正式请求显式传入 `T006` 账本或 `p02-t006-effective-20261108-01` 批次，或 `v5` 正式请求传入 `T008` 账本或 `p02-t008-lstm-v6-20261210-01` 批次，或已保存证据的 `budget.ledger_id` 与当前 T008 账本不一致
- **THEN** 入口 SHALL 在预留输出目录或读取测试标签之前拒绝该请求

### Requirement: V6 inherits v5 continuation, cohort, diagnostics and recompute rules
`v6` (`P2-effective-training-L6-H3-v6-t008-lstm`) 运行 SHALL 继承 `v5` 的训练期统一 RMS 缩放、全模型梯度裁剪（`max_norm=1.0`）、同条件父子延续（continuation）、cohort 一致性校验、学习有效性门、末段稳定性门、`a/b` 独立重复门、测试窗口隔离以及四窗口 saved-only `recompute` 规则。入口 SHALL 拒绝跨越 `v5` 与 `v6` 的延续，并拒绝在同一个选择或 `a/b` readiness cohort 中混合 `v5` 与 `v6`、不同账本或不同执行设备环境的证据。

#### Scenario: V6 completed trajectory extends to a higher target epoch
- **WHEN** 一个 `v6` `LSTM` 父运行在相同数据、切分、seed、学习率、设备、协议与 T008 账本条件下完成较低目标 epoch（例如 200），并显式请求延续到更高的允许目标 epoch（例如 400）
- **THEN** 子运行 SHALL 从父运行最后完整 epoch 的模型、优化器、RNG、历史与最佳检查点状态恢复，继承同一 T008 账本与执行身份，不覆盖父运行且继续按剩余工作计费

#### Scenario: Cross-version continuation or mixed v5/v6 cohort is rejected
- **WHEN** 尝试将 `v5` 父运行延续为 `v6` 子运行（或相反），或选择/readiness 队列混入 `v5` 与 `v6` 候选或 `a/b` 重复
- **THEN** 入口 SHALL 在预留子目录或访问测试窗口之前明确拒绝

#### Scenario: V6 test access requires full readiness and supports saved-only recompute
- **WHEN** `v6` `r0`/`region`/`r1` 队列未全部满足学习有效性、末段稳定性与 `a/b` 重复门时请求 `report`
- **THEN** 入口 SHALL 拒绝读取测试标签；仅当全部门控通过后，正式 `report` 才可生成四窗口测试结果并可通过 `recompute` 仅凭已保存数组独立复算

### Requirement: Historical profiles and T006 evidence remain unchanged
既有 `v1..v5` 协议绑定、默认 `--model GRU` CLI 行为、`T006` 账本常量（`T006_BATCH_ID`、`T006_LEDGER_ID`、`T006_LEDGER_PATH`）以及历史已保存工件的格式与校验语义 SHALL 保持完全不变。

#### Scenario: Existing v1-v5 profile or T006 artifact is exercised
- **WHEN** 调用既有的 `v3` `r0/GRU`、`v4` `region/GRU`、`v5` `r0/region/r1 GRU` 计划或读取历史 `T006` 证据
- **THEN** 入口 SHALL 保留原有身份校验、CLI 默认值、`T006` 账本强制逻辑与报告结果，不要求或重标为 `v6` 或 `T008`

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

Before sampling `region` or `r1`, the controller SHALL verify the immediately preceding granularity's completed run, preflight, cost, validation, report and recomputation receipts using the existing batch, purpose, frozen protocol, training-settings, receipt status, linkage and digest checks. The controller SHALL accept exact runtime equality and accept runtimes that differ solely in the release component of a recognized Linux platform identity. For the latter case it SHALL record the previous and current Linux releases in the new cost decision and verify the evidence again when using that decision. All other recorded runtime fields SHALL match. If platform identities differ and their kernel releases cannot be isolated unambiguously, the controller SHALL reject the mismatch. A granularity's own preflight, fitting, a/b repetition and checkpoint recovery SHALL continue to enforce its full identity.

#### Scenario: Pass preflight and the ten-epoch cost gate
- **WHEN** the selected runtime passes preflight and the three §4 samples pass all cost gates
- **THEN** the controller records T10, complete epoch timings and projections and resumes those original trajectories from epoch 10 under the same conditions before or as part of executing the remaining matrix. Sample and resumed work are each billed once

#### Scenario: Start a new granularity on a host with a different Linux kernel
- **WHEN** the current granularity passes its own preflight, the immediately preceding granularity has valid saved completion receipts, and Linux kernel release is the only runtime difference
- **THEN** the controller permits the current granularity to run its three own cost samples, retains the previous receipts, charges the shared ledger, and records both releases with the preceding evidence in the cost decision

#### Scenario: Refuse incompatible preceding evidence
- **WHEN** a required preceding receipt is missing, invalid or incompatible, or the runtimes differ in a field other than an identifiable Linux kernel release
- **THEN** the controller pauses before launching a cost sample. An existing decision that no longer matches its verified evidence cannot admit fitting

#### Scenario: Refuse a within-granularity runtime change
- **WHEN** a request uses a saved preflight, samples or checkpoints for the same granularity with a changed runtime, including a changed Linux kernel release
- **THEN** the controller rejects the mismatched identity under the existing within-granularity checks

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
