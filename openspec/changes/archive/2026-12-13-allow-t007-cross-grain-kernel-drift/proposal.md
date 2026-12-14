## Why

Region passed real-data and CUDA preflight, but T007 blocked its cost samples because the cloud host reported a different Linux kernel than the completed r0 run. D057 allows the next granularity to use completed preceding-granularity evidence when the Linux kernel release is the sole runtime difference.

## What Changes

- Verify the immediately preceding granularity's saved evidence under the same batch, protocol, purpose and training settings. Accept a matching runtime or a runtime that differs solely in Linux kernel release.
- Record the previous and current kernel release in the new cost decision when the exception applies. Recheck that evidence when consuming the decision.
- Require each granularity's own passing preflight and cost samples, and use strict runtime identity for fits, a/b repeats and checkpoints within that granularity.

## Capabilities

### New Capabilities

### Modified Capabilities

- `recurrent-forecasting-entry` covers admission with a Linux kernel release difference between successive T007 granularities.

## Impact

The staged T007 controller, cost decision evidence and focused regression coverage change. The completed r0 receipts and existing ledger are reusable with the frozen scientific protocol and current CLI.
