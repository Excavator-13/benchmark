# Repair Staged Diagnostics Content Identity

## Why

Configured T006 region/GRU diagnostics add the stage decision after `build_diagnostics` calculates `diagnostics_sha256`. The saved diagnose payload therefore contains content that is absent from its digest. `load_block_diagnostics`, the report-entry validator, recalculates identity over the complete payload and rejects the report with `diagnostics content identity is invalid`.

## What Changes

- Define the saved diagnostics identity over the complete final diagnostics content, including any configured stage decision.
- Add a synthetic regression that writes a diagnose result, confirms its digest covers all saved diagnostics fields, and loads it through the report entry.
- Preserve historical diagnostics reports, runs, checkpoints, and test results as evidence without rewriting them.

## Capabilities

### Modified Capabilities

- `recurrent-forecasting-entry`: Require the diagnostic content identity to match the complete saved payload and remain consumable by the report entry.

## Impact

- Affected implementation: `benchmark/multivariate_time_series/temporal/diagnostics.py` and the diagnostics/report entry in `benchmark/multivariate_time_series/temporal/runner.py`.
- Affected regression coverage: recurrent diagnostics and report-entry tests using synthetic evidence.
- No change to scientific gates, stage decisions, report metrics, historical artifacts, or real-data experiment state.
