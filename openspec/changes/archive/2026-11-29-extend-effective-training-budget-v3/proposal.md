## Why

The accepted D041 follow-up addresses the sole failed v2 readiness gate for r0/GRU. All three v2 a seeds passed the learning, baseline-improvement, completeness and a/b repetition gates, while the `b160` to `b200` validation-MSE reductions remained 15.40% to 17.99%. The v2 result remains `learning_ready=false`, and four-window testing was not reached. D041 accepts one bounded, fixed 400-epoch r0/GRU follow-up as a new scientific version. It does not claim that 400 epochs will pass or provide a new blind test because v1, v2 and the proposed follow-up reuse the validation period.

## What Changes

- **BREAKING**: Add the formal `P2-effective-training-L6-H3-v3` profile for r0/GRU only. Each v3 candidate and repetition starts from that seed's default initialization. No v1 or v2 checkpoint, partial trajectory or result may be continued, relabeled or counted as v3 evidence. In particular, a complete 200-epoch v2 trajectory fails v3 formal completeness and readiness.
- Inherit v2 in full, including its immutable v1/P01 basis, except for the D041 changes: fixed 400 epochs / 7,600 updates, fixed-parameter diagnostics at initialization and epochs 10/50/100/200/300/400, and a tail comparison of `b320` with `b400`. Keep the 1% maximum tail improvement and the at-least-2/3 a-seed rule.
- Preserve the finite `{1e-3, 3e-3}` seed-0 learning-rate screen, seed-0 winner reuse as a, all three seeds' a/b requirements, existing learning and repetition gates, selection-before-test boundary, and inherited CPU/resource limits. Only the r0/GRU block is in v3 scope. No automatic region, r2, LSTM, graph-comparison or longer-budget expansion is allowed.
- Keep the existing batch and ledger identities, cumulative 12-hour cap, prior measured/replayed entries and budget debits. Update the conservative 400-epoch fit estimate to `1.3*(setup+2*400*t)`, where `t` is the measured median complete-epoch time from epochs 6–10 of that same candidate. The earlier 400-epoch estimate is planning context only and cannot authorize execution or substitute for a fresh preflight and first-candidate cost gate.
- Bind v3 evidence to its own version and protocol content identity and its ordered inherited v2 and v1/P01 identities. Retain every v1/v2 run, failure, diagnostic and cost record unchanged. New outputs use unique v3 identities.
- Update the staged entry, focused synthetic/temporary regression coverage and README §4.7. Software validation must not access real research test-period data, write the real ledger or declare T006 complete.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `recurrent-forecasting-entry`: add a version-isolated 400-epoch r0/GRU formal profile, v3 diagnostic/readiness gates, fresh-initialization and lineage checks, and the existing cumulative resource controls.

## Impact

The affected surface is `benchmark/multivariate_time_series/temporal/`, `benchmark/multivariate_time_series/effective_temporal_training.py`, its recurrent tests and README §4.7. Existing v2-bound constants and checks cover protocol identity, epoch completeness, diagnostics, recovery and cost projection, so the implementation must update those consumers consistently.

The accepted research authority is D041 and the immutable protocol chain v2 → v1/P01. This OpenSpec change defines the software contract only. Research protocol records remain research-owned inputs and must not be edited by implementation or software verification. Apply and independent verification use synthetic or temporary evidence only. Formal v3 execution still requires the finalized immutable v3 research protocol, fresh research-side preflight, and a passing measured first-candidate cost gate. No result from this proposal or its software verification establishes scientific readiness or T006 completion.
