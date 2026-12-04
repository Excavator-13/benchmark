# Design: Repair Staged Diagnostics Content Identity

## Context

`build_diagnostics` constructs the diagnostics body and hashes it. `run_diagnose` may then attach a configured `stage` result before wrapping and saving the report. The report-entry loader validates the digest against all diagnostics fields except `diagnostics_sha256`, so the staged payload fails validation even though the diagnostics body itself was unchanged.

## Decision

Finalize the complete diagnostics payload before calculating its content identity. For configured diagnostics, this includes the stage decision. Keep the report-entry check as the authoritative consumer-side integrity validation. The regression should exercise the normal diagnose writer and `load_block_diagnostics` path with temporary synthetic evidence, and independently recompute the hash over every saved diagnostics field other than the hash field.

The implementation may move identity calculation to the finalization point in `run_diagnose` or use a shared finalization helper, provided every returned and persisted diagnostics object has the same complete-content identity. The change should avoid broadening the identity format or bypassing consumer validation.

## Compatibility

Unstaged and historical diagnostics retain their current payload structure and acceptance behavior. Newly written staged diagnostics gain a valid hash for their complete content. Existing reports are immutable historical evidence and are not rewritten. No training, selection, readiness threshold, test-access, or scientific acceptance behavior changes.

## Validation

- Add a synthetic unit/integration regression covering stage inclusion in the final digest.
- Consume the written diagnose artifact through the report-entry loader and assert it succeeds.
- Run the focused recurrent diagnostics/report tests and relevant legacy regression coverage without accessing real test-period data.
