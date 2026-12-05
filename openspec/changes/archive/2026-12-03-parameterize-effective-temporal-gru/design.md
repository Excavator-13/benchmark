# Design: Parameterized T006 GRU plans and continuation

## Context

The existing `temporal.plan.ExperimentPlan` resolves a frozen plan and tier at each command. `plan.require_formal_region_plan` pins formal region work to the D045 JSON hash and exactly 400/600 tiers. Formal v3 work is restricted to r0/GRU. `runner.run_fit` already carries the resolved plan through fit, cost, provenance, and recovery. `recovery.load_parent` validates source, environment, protocol, data, canonical keys, plan, tier, and continuing ledger, but rejects a completed parent when its checkpoint is at the parent target epoch. The `resume` parser does not define `model`, while `_run_stage` accesses `args.model` in its formal plan gate before loading the parent.

Research protocol v5 and D046 establish the accepted scientific boundaries. D047 adds CUDA as an execution condition for new v5 blocks. Research-side authorization still governs formal runs.

## Goals

- Resolve a parameterized v5 profile for `r0`, `region`, and `r1`, count mode, GRU, allowlisted learning-rate candidates, and target epochs 200–1200.
- Extend a compatible completed or interrupted trajectory to a greater target epoch without reinitializing model, optimizer, or RNG state.
- Preserve lineage, data/source/environment/protocol identity, and the original cumulative ledger through extension.
- Keep candidate selection and readiness cohorts scientifically coherent.
- Make formal resume model identity explicit or safely inherited from the validated parent.
- Support opt-in v5 CUDA training, recovery, and reporting with an execution identity that binds the device and software build.

## Non-goals

- Modifying the numerical definition of the GRU, optimizer, split, RMS scaling, losses, gates, reports, or resource caps.
- Extending an old v1-v4 trajectory into v5 or changing old serialized artifacts.
- Supporting LSTM, other modes or granularities, unregistered learning rates or epoch counts, cross-device recovery, or mixed precision.
- Using tests, synthetic verification, or software PASS as research authorization.

## Decisions

### Resolve and freeze a v5 parameter plan

Add a v5 profile identity and a versioned plan representation that names dataset, mode, model, ordered protocol documents, learning-rate candidates, target epoch, diagnostic checkpoints, tail interval, and continuation policy. Validate the allowlisted granularities (`r0`, `region`, `r1`), `count`, `GRU`, learning rates (`1e-4`, `3e-4`, `1e-3`, `3e-3`, `1e-2`), and target epoch range (200–1200) before output reservation or worker launch. Plans remain immutable snapshots with canonical hashes, and every produced artifact carries the plan and protocol identity.

Existing v1-v4 resolution remains available and preserves its frozen scopes and file formats. The v5 profile becomes the shared formal T006 path. A valid plan alone does not admit a formal experiment. Existing research-owned protocol binding and budget/resource checks still apply.

### Extend a completed trajectory through a linked child

Add an explicit continuation operation or equivalent explicit resume mode taking a parent and a higher target epoch. `recovery.load_parent` continues to validate parent provenance, code source, software environment, data content, canonical keys, split, model, optimizer settings, seed, learning rate, protocol, plan dimensions other than target epoch, and ledger ID/path/batch. The only permitted difference is a strictly larger target epoch within v5 bounds. Refuse equal or smaller targets, incompatible state, completed target checkpoints with no additional work, and any missing or running billing entry.

The child restores the parent's last complete training state, including model parameters, optimizer state, RNG state, update count, full history, best-checkpoint state, and next-window position. It retains all parent execution IDs and the same ledger. Child identity includes the parent run ID, parent recovery digest, source/data/environment/protocol identities, original plan identity, target plan identity, and target epoch. Parent artifacts remain immutable.

The child recomputes cost for remaining epochs using inherited measured samples only when source, hardware, software, thread count, and configuration are identical. It bills setup/recovery and new work in the shared ledger and applies the existing fit, cumulative, monitoring, memory, and disk limits. A sample or projection failure pauses at the last complete epoch. It cannot silently begin an independent initialization.

### Keep candidate cohorts consistent

Selection and readiness validate continuation lineage in addition to effective configuration. A cohort may consist of all-from-scratch runs at one target epoch or runs continued from compatible parents under one declared continuation policy. It cannot mix a continued winner with a fresh alternative as though they were equal-budget candidates. Selection considers only complete candidates at the requested target, uses validation original-unit MSE, and preserves the existing exact-tie rule. A candidate stopped by a cost gate is incomplete and cannot be selected as a complete trajectory.

### Fix public formal resume model resolution

Make the `resume` parser accept an optional `--model` or resolve the model from the validated parent plan before formal scope checking. If callers provide a model, require it to match the parent. Formal `region/count/GRU` resumes must proceed through the same public command path as fits, run preflight, and preserve inherited source/protocol and ledger checks. Missing `args.model` must never cause an uncaught `AttributeError`.

### Admit CUDA only for v5

Default execution uses CPU. A resolved v5 plan allows an explicit CUDA request. Preflight runs a CUDA operation to establish that the selected device can execute the installed PyTorch build and records the device, compute capability, CUDA runtime and available memory. A failed check blocks training before output reservation or worker launch. A fresh CUDA block begins from the registered seed initialization under a new run identity and collects its own cost sample on the original cumulative ledger.

Training and prediction use deterministic float32 on the selected device. Bind the device and relevant runtime and library settings to fit evidence and validate that identity before recovery, resumed or extended execution, and device-bound report prediction. Checkpoints retain model and optimizer state and the selected CUDA device's RNG state for recovery. CPU and CUDA evidence may be compared as separate execution conditions. Selection and a/b readiness use matching device and build identities within a cohort. Legacy CPU defaults and saved identities remain readable.

### Verify without formal data or ledger

Use synthetic fixtures, temporary plans, temporary ledgers, and test-access sentinels. Cover both recovery after interruption and continuation after a fully completed parent, mismatch refusal, saved-state equivalence to an uninterrupted longer trajectory, billing continuity, selection cohort consistency, resource/cost stops, and public formal region resume. Run existing temporal regression suites to demonstrate v1-v4 compatibility. For CUDA, check deterministic GRU forward and backward execution on actual compatible hardware, checkpoint recovery and prediction on that device, and the unavailable or incompatible device failure path. Keep fixtures and results outside formal research runs and the original T006 ledger.

## Risks and mitigations

- A changed plan may be mistaken for the same scientific condition. Bind both parent and child plan hashes, enumerate permitted field differences, and reject any extra mismatch.
- Continuing a selected checkpoint rather than the final training state would change the optimization path. Restore the last complete training state and retain best-checkpoint state separately for reporting.
- Mixing fresh and continued candidates can bias selection. Validate cohort continuation lineage and target epochs before selection or readiness.
- Parent execution costs may be incomplete. Require verified terminal billing and preserve the same ledger identity before continuation.
- Broader formal granularity support could bypass research decisions. Restrict scope to the v5 allowlist and keep research-side preflight, cost gates, and run-plan registration mandatory.
- A visible CUDA device may fail to execute a kernel with the installed PyTorch build. Run a kernel at preflight and exercise the actual GRU training path in independent verification.

## Rollout

1. Implement plan/profile and lineage validation while retaining all historical readers.
2. Implement explicit parent-linked continuation, formal resume parser repair, and opt-in CUDA execution.
3. Verify synthetic completed-parent and interrupted-parent continuations, budget behavior, candidate cohorts, CUDA execution, and historical regressions.
4. Independently verify the change before syncing the delta spec and archiving it.
5. Research-side software acceptance precedes any v5 formal preflight or fit.
