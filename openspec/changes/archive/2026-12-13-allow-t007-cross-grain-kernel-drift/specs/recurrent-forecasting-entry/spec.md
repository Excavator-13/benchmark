## MODIFIED Requirements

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
