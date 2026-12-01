## Context

`temporal/protocol.py` currently exposes v3 as the single scientific profile. Its epoch count, ordered document identities and formal scope feed the CLI, fit configuration, selection, saved checks and recovery. `temporal/diagnostics.py` evaluates complete a/b evidence in one pass and uses v3's fixed tail boundaries. The runner can already stop at an epoch boundary, use the first ten epochs of a candidate as a cost sample, and check formal report eligibility before materializing test windows. The region reader already supports context-qualified nodes. [提案](proposal.md) · [现有规范](../../specs/recurrent-forecasting-entry/spec.md)

## Goals / Non-Goals

Reuse the recurrent training engine, data readers, saved evidence checks and continuing batch ledger. Resolve experiment parameters once at each entry point and pass them to the shared execution and evidence paths. Preserve the r0 v3 invocation and artifact format. Formal scope follows D045, and the extra configuration exercises the shared workflow with synthetic inputs.

## Decisions

### Validate and freeze one experiment configuration

Use versioned JSON and the existing canonical JSON and SHA-256 helpers. The configuration declares the scientific version and protocol identity, dataset granularity, mode, model and an ordered list of tiers. Each tier has a stable ID, epoch count, ordered diagnostic epochs and the two tail endpoints. Within the shared workflow, inherit initialization and selected-checkpoint diagnostics, optimizer, windows, seeds, thresholds and resource limits. Derive update totals from the epoch count and updates per epoch. Use the next entry in the ordered plan as the only possible follow-up. Keeping parameters and tier order in data allows the same rules to operate on any supported input loader and well-formed tier list.

Validate schema version, fields, supported dataset/mode/model, unique tier IDs, strictly increasing budgets and sufficient epochs for the ten-epoch sample. Require strictly increasing diagnostic epochs within each tier and include the final epoch. Require positive tail endpoints with the start before the end and the end equal to the tier budget. Reject unknown fields and malformed values before workers or test access. Formal region preflight also verifies the exact D045 scope, tier order and frozen configuration identity against the research-owned protocol. A syntactically valid configuration alone confers no formal eligibility.

Hash the normalized validated configuration with SHA-256 and archive that immutable snapshot with the evidence. Bind the hash of the frozen protocol and ordered ancestry `v4-region → v3 → v2 → v1`, with P01 definitions inherited via v1, separately from the configuration hash. At each public command, resolve the configuration or its saved snapshot and verify the hashes and tier ID of the consumed evidence before passing an immutable resolved configuration to training, cost estimation, selection, diagnostics, recovery, reporting and saved-only checks. Preserve data/split, node keys, effective settings, environment and run identities. A changed file at the same path cannot replace the saved configuration. Before formal work the research side freezes both the document and its configuration binding.

Route existing r0 v3 invocations and legacy evidence through the original v3 identity and fixed settings. Where execution code is shared, supply those settings internally and preserve the previous serialized fields and stage behavior. Existing artifacts require no configuration hash or migration to remain readable under v3.

### Evaluate stage admission from saved evidence

Keep public stage commands explicit and use one evaluator for staged configurations. Given the resolved plan, frozen selection, verified a-stage gate outcomes and budget evidence, determine which next operation is eligible. The evaluator consumes the existing validation gates and distinguishes pass, fail and incomplete for each. Include compatible Zero, LastValue and Ridge evidence. Fit and report check the same evidence links as diagnose. Full diagnostics verify all three independent a/b pairs before reporting readiness.

| Evidence | Next eligible step |
| --- | --- |
| Both seed-0 candidates complete in the current tier | Freeze selection by validation MSE and complete seed 1 and 2 a at the chosen rate. |
| All a-stage checks pass | Complete b for seeds 0, 1 and 2 in the current tier. |
| Complete a-stage evidence fails only the tail gate and the plan has a next tier | Preserve the current fits and diagnostics. Admit the next tier only if measured affordability covers its full matrix. |
| Any other a-stage failure or incomplete gate, a failed repeat, or a tail failure in the final tier | Stop and retain the current evidence. |
| Full same-tier a/b readiness passes | Allow the explicit four-window report and saved-only recomputation. |

Bind each transition to the qualifying predecessor, configuration hash, cost decision and ledger. Record use of the transition with the batch execution evidence under its existing locking controls so a fresh run or block ID cannot reopen it. Perform both seed-0 fits and all eligible a/b fits from their seeds' default initialization in the new tier. Within a tier, resume only a compatible interrupted run from the last complete epoch and retain replay costs. The D045 configuration begins at 400, permits one follow-up to 600 and completes at most four 400-epoch fits plus seven 600-epoch fits on that route.

### Project the work outstanding on the original ledger

Reuse the original T006 batch `p02-t006-effective-20261108-01` and its ledger and debit identities. For a next-tier pre-check, apply the next tier's epoch count to timings measured in its predecessor and check a full seven-fit matrix against the current remaining balance. For D045 this uses 400-epoch measurements to project the 600-epoch matrix. Each tier's first candidate has a new preflight and a new same-trajectory ten-epoch sample. At that sample gate the matrix includes the first candidate's outstanding work and all other fits still required for the tier. Apply `1.3*(setup+2*E*t)` with median complete-epoch time at epochs 6–10 and `E` from the resolved tier.

The current runner adds current elapsed time to cumulative spending and the cost helper projects whole fits. For region, when the current candidate's setup/sample is already charged, deduct its accounted portion from that candidate's projected outstanding cost within the estimate. Keep prior attempts, recovery, debits and verification in cumulative spending. Retain actual-time monitoring throughout, and save the projected and actual amounts with the preflight and stop evidence. Count the planned region fit matrix from the stage evidence so a caller's remaining-fit count cannot shrink the required projection.

### Protect report access and historical evidence

Check full same-tier readiness, the frozen winner and its consumed evidence, and resource/budget authorization before invoking the existing report path's test-array access. Use the inherited split, test starts `24..27`, aggregation and saved masks. Recompute and compare from saved outputs using the same resolved configuration and identity checks.

### Verify reuse with a separate synthetic configuration

After the shared workflow is implemented, add a temporary configuration for the existing r2 loader with `r2/count/GRU`, 20 and 30 epochs, diagnostics at 10/20 and 10/20/30, and tail endpoints 16/20 and 24/30. Run the same public entry points using synthetic data, temporary protocol evidence and a temporary ledger. Use deterministic synthetic validation evidence to exercise tail-only progression, both cost checks, same-tier recovery and a/b, and the explicit four-window report and saved-only recomputation. The combination requires only the new configuration and fixture inputs after implementation. The acceptance check requires the formal entry to reject this configuration.

## Risks / Trade-offs

- Equal scores or epoch counts can conceal a different configuration, tier, dataset or environment. Validate both hashes and exact source links before numerical comparison or test access.
- A pre-check based on 400-epoch measurements can underestimate 600-epoch cost. Require the new candidate's own measured cost gate and keep watchdog enforcement active.
- A missing a run or incompatible baseline could otherwise look like a tail-only failure. Require positive passes for every other a-stage gate before offering 600.

## Migration Plan

1. Validate region, configuration reuse and the existing r0 v3 workflow with synthetic data and temporary ledgers.
2. Before formal work, the research workflow freezes the protocol and configuration binding, accepts the independently verified software and authorizes execution. Perform a fresh preflight and measured cost gate under the original T006 ledger before proceeding with each tier.
