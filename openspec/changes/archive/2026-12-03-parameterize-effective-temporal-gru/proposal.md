# Parameterize effective temporal GRU training

## Why

The current staged entry has a frozen r0/v3 profile and a frozen D045 region plan. Changing the target epoch, learning-rate candidate set, or supported T006 GRU granularity requires another software-scope change even though the training engine and validation gates are shared. The formal region `resume` command also reads `args.model`, which its parser does not define, so recovery fails before loading the parent.

Research decision D046 and protocol v5 define a reusable parameterized T006 GRU profile for `r0`, `region`, and `r1`, with registered learning-rate candidates and target epochs from 200 through 1200. Same-condition runs may extend a completed trajectory from its last complete state while preserving optimizer and random state, parent lineage, provenance, and cumulative accounting.

Research decision D047 authorizes opt-in CUDA for new v5 runs. CUDA requires a fresh execution identity and device-specific cost evidence.

## What changes

- Add validated, immutable plans for the v5 GRU profile and formal T006 granularity set, while preserving v1-v4 identities and behavior.
- Allow an explicitly requested continuation to increase the target epoch when all other conditions match. Record it as a linked child trajectory and apply the cost gate to remaining work.
- Ensure selection and readiness only combine candidates that followed the same registered initialization or continuation policy.
- Fix region resume model resolution and cover public CLI recovery.
- Keep CPU as the default and add v5 CUDA preflight, deterministic float32 execution, device provenance, and same-environment recovery and reporting.

## Capabilities

- `recurrent-forecasting-entry` gains parameterized T006 GRU plans, parent-linked epoch continuation, reliable formal resume, and opt-in CUDA.

## Non-goals

- Changing data definitions, split, preprocessing, model architecture, loss, readiness thresholds, test boundaries, resource limits, or graph methods.
- Reinterpreting or modifying historical protocol artifacts or runs.
- Authorizing or launching formal experiments. Research-side protocol and cost gates remain authoritative.
