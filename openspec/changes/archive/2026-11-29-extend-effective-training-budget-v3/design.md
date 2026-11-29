## Context

The staged entry currently enforces the v2 contract through a single current profile. The v2 profile fixes 200 epochs, score keys through epoch 200, the `b160`/`b200` readiness fields, version-bound provenance and recovery, and the 200-epoch conservative cost formula. D041 accepts a single v3 r0/GRU block with the same screening, learning, repetition, test-isolation and resource rules, changing the fixed budget and its diagnostic/tail boundaries. The v2 and v1 records remain historical evidence and immutable protocol ancestors.

Research authority for the successor is D041 plus `research/phases/P02/protocol-v2.md`, which itself inherits v1 sections 1–7 and P01 definitions. Software implementation must consume an immutable research-owned v3 protocol document when formal execution becomes eligible. It must not create or edit that research record as part of apply or verification.

## Goals / Non-Goals

**Goals:** Enforce one version-coherent 400-epoch r0/GRU formal profile across fit, selection, readiness, report, saved-only checks, recovery and cost accounting. Require new initialized v3 trajectories, preserve ledger continuity, and make software evidence distinct from research authorization.

**Non-Goals:** Extending the run matrix to region, r2, LSTM or graph comparisons; increasing beyond 400 epochs; changing optimizer, model, scale, learning-rate set, split, thresholds or resource ceilings; migrating old evidence; editing research records or the real ledger; accessing real test-period data; or accepting T006.

## Decisions

### 1. Define a strict successor identity

Use scientific version `P2-effective-training-L6-H3-v3`. Bind the immutable v3 protocol content identity together with the ordered v2 and v1/P01 ancestor identities in provenance, effective conditions, selected artifacts, reports and recovery state. Validate the declared ancestor chain rather than deriving a new meaning from matching arrays or epoch counts. A v2 artifact or checkpoint is never valid v3 input. Reject v2 evidence in v3 selection, readiness, formal reporting and resume before test access. Preserve existing v1/v2 artifacts and their prior verdicts.

Formal v3 fit accepts only r0/GRU. Existing non-v3 or development behavior may remain where its own identity and safeguards are preserved, but it cannot satisfy v3 completeness or be promoted into a v3 block.

### 2. Make the fixed trajectory and gates explicit

Require exactly 400 ordered epochs and 19 updates per epoch, for 7,600 updates. Continue the same candidate after its initial ten-epoch cost sample. Save fixed-parameter diagnostics at initialization and epochs 10, 50, 100, 200, 300 and 400, plus the selected checkpoint. Require complete finite histories and the inherited immutable-best-checkpoint behavior.

Keep seed-0 screening on exactly `{1e-3, 3e-3}` by best validation original-unit MSE, lower-rate exact-tie preference, and link the winning seed-0 fit as repetition a. Require the existing three-seed a/b evidence. Compute the tail gate from the best validation MSE through epochs 320 and 400 as `(b320-b400)/max(1e-12,b320)`, with both-zero treated as zero. At least two of three a seeds must be at or below 1%. Preserve the inherited learning and repetition thresholds. Incomplete evidence, a 200-epoch trajectory or v2 evidence cannot pass readiness.

Final four-window testing remains an explicit stage after selection and every required validation/repetition gate passes. Software tests exercise that access boundary using synthetic sentinels only.

### 3. Continue resource accounting without treating estimates as authorization

Carry the existing batch ID, ledger ID, historical entries, measured/replayed totals and debit semantics forward. Keep the 12-hour cumulative active-time cap, one-worker and single-thread conditions, memory/disk/RSS limits, 15-minute initial sample limit and 60-minute per-fit limit. Use `1.3*(setup+2*400*t)` for the conservative fit estimate, with `t` measured from complete epochs 6–10 of the same candidate. Continue that candidate after sampling rather than fitting a duplicate.

The existing aggregate 400-epoch cost calculation is a nonbinding estimate. Formal execution requires a new preflight against the continuing ledger and a passing measured first-candidate cost gate. If remaining measured/debited budget or any resource gate is insufficient, stop before proceeding to additional fits or test access. Failed, interrupted and replayed work remains in the cumulative ledger under existing accounting rules. Software verification uses fixture ledgers only.

### 4. Keep the scope bounded and verification synthetic

Do not schedule additional real-data blocks. Preserve v1/v2 records and failed results byte-for-byte, and assign fresh non-overwriting v3 run/block/report identities. Update only the software entry, relevant tests and README §4.7 during apply. Verify 200-epoch and cross-version rejection, full 400-epoch contract fixtures, tail threshold boundaries, a/b/readiness gates, test isolation, recovery identity and cost-stop behavior with synthetic or temporary data. Do not modify research plans, protocols, decisions, indexes, run artifacts or the real ledger.

## Risks / Trade-offs

- [The fixed 400-epoch tail still fails] → Readiness remains false and no test/report stage unlocks. D041 does not authorize a longer budget or threshold change.
- [A v2 trajectory has enough epochs for a superficially complete array] → Require scientific and ordered protocol identity in addition to shape/history checks, and test a v2 artifact with matching numerical content.
- [Estimated total cost understates actual runtime] → Require the same-trajectory measured sample, first-candidate cost gate and fresh ledger preflight. Estimates never act as measured cost or permission to continue.
- [A profile update misses a consumer] → Exercise CLI, saved-only diagnostics, report and recovery paths against cross-version and incomplete-evidence fixtures.

## Migration Plan

1. Implement the v3 software contract and independent verification with synthetic or temporary fixtures only. Preserve historical v1/v2 evidence and the actual ledger.
2. After software readiness, research maintains the immutable v3 protocol record and decides whether to proceed. Before any formal candidate, perform a fresh preflight using the existing batch/ledger and run the first candidate's measured cost gate.
3. Stop the bounded block if any gate fails or the cumulative 12-hour ceiling is reached. A failed 400-epoch readiness gate does not authorize more epochs, other models/data blocks or testing.
