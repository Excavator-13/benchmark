# Implementation Verification

- Change: add-published-graph-comparison
- Schema: spec-driven
- Verdict: BLOCKED
- Verified at: 2026-12-11T19:35:40+08:00
- Implementation roots: `/Users/watuji/da_chuang/repos/benchmark`
- Verified revision: `d831180aed3c626b9541c6f81e3a7d6c839769e5`, plus the dirty worktree captured below

## Summary

All six implementation findings are verified resolved. The remaining gap is a successful T007 GRU/graph probe and checkpoint exercise on compatible CUDA hardware. This arm64 Mac has a CPU-only PyTorch build.

## Verification Basis

| Path or scope | Revision / content fingerprint / file inventory |
| --- | --- |
| Implementation and planning root | Single repository root, 2,920 tracked or non-ignored files. |
| Previous independent input snapshot | `6afbb8c9f627e5fd8c0d809a2c4bc4e93273c65b1ead01b36bfe6e3c8de7f52d` matches the prior report. The comparison found changes to T007 `resources.py`, `stages.py`, and `test_t007_guardrails.py`, and the shared T006 `resources.py`. Planning, protocol and reference data are unchanged. |
| Current `verification-state.json` | SHA-256 `657fc0101064b4c22bcf21caa67a6063f877611d2d699de576724fbb0a7f7093`. |
| Research inputs | Frozen T007 protocol, P01 §6.2, P02 effective-training §5 and T006 follow-up report and coverage bundles are included. |

Captured before and after with `python3 .agents/skills/openspec-e13-verify-change/scripts/verification_snapshot.py capture --root "$PWD" --output <outside-root-snapshot>`. The bundled `compare` returned 1 against the previous snapshot and 0 between this round's before/after snapshots. No custom exclusions. The script excludes Git metadata and workflow report, state and handoff files, and observes Git ignores. The repair touches the stage wrapper and shared RSS sampler, so this round reran the full T007 suite and T006 resource/recovery suite. Prior independent CLI, raw-graph and baseline checks remain applicable to the unchanged receipt bindings, data, graph and reporting behavior. Formal research training and real timing measurements are outside software verification.

## Apply Handoff Review

`implementation-notes.md` matches the change and root. It predates the repair. Its reminders were checked against the current worktree and the repair notes below.

| Reminder | Disposition |
| --- | --- |
| Compatible CUDA receipt | Still unverified. This host's PyTorch 2.14.1 build reports CUDA runtime `None` and `torch.cuda.is_available() == False`. CPU and unavailable-CUDA handling were exercised, and the injected graph-kernel failure has been verified resolved under V-003. See V-007 for the CUDA evidence needed. |
| Formal matrix and real r1 DDS cost | The 54-fit development cohort and three fixture samples were rerun. Real published graph mapping and coverage retain prior independent evidence. Full real-data timing and fitting belong to research execution. |
| Frozen SharedRidge inputs | Retained the previous independent read-only run of the real r0 P01 archive and r1 T006 JSON. V-005. |
| Test a/b failure path | Reran the injected b-prediction mismatch case; the saved pause preserves selection and leaves admission bytes unchanged. V-001. |
| Cross-granularity gate | Retained the previous separate-process checks of actual predecessor receipts and a shared ledger. This round reran the stage and admission regressions. V-002. |
| Live protocol, coverage bundle path and dirty tree | Current stage receipts recheck protocol/environment/graph identity. Three real graph fixtures retain their independently verified canonical keys and coverage bits. Snapshot comparison tracks the uncommitted source, and existing research edits remain part of the basis. |

## Checks

Python used `job-sdf-baseline` with `PYTHONPATH` set to the repo root and `PYTHONDONTWRITEBYTECODE=1`.

| Command or inspection | Result | Notes |
| --- | --- | --- |
| `openspec validate add-published-graph-comparison --type change --strict --json --no-interactive` | Pass | Zero issues. |
| From `benchmark/multivariate_time_series/tests`, `python -m unittest test_t007_protocol_matrix test_t007_data_graph test_t007_fusion_engine test_t007_cost_selection test_t007_report test_t007_guardrails test_t007_end_to_end test_temporal_resources_recovery -q` | 136 passed | 109 T007 and 27 T006 tests in 40.1 s. The initial sandboxed run hit macOS `sysctl` restrictions on process-tree sampling. The same suite passed outside the sandbox. |
| Separate `python -m benchmark.multivariate_time_series.published_graph_comparison` invocations on an 8-node, 40-epoch fixture | Reused | r0 preflight, sample, fit, validate, report and recompute all exited 0. Changed chunk/device/data cost requests exited 2. Region cost sample exited 2 before the predecessor report and recompute, then 0 after both passed. The shared ledger contained both grains. |
| Read-only `stages._baseline_predictions` with the real r0 archive and frozen r1 JSON | Reused | Validation MAE/MSE reproduced against recorded evidence. Four-window SharedRidge MAE/MSE were 274.765431/2,496,115.511330 for r0 and 27.471491/140,831.826936 for r1, consistent with the T006 follow-up. |
| Independent process sampler and device-probe fault injection | Pass | Injected `PermissionError` blocked both preflight and cost sampling with persisted diagnostics. Injected kernel `RuntimeError` replaced the prior passing preflight and wrote a pause. No sample was generated. V-003. |
| `torch.version.cuda` and `torch.cuda.is_available()` plus repository receipt search | Blocked | Runtime `None`, available `False`. No T007 compatible-CUDA pass receipt found. V-007. |
| Prior legacy regressions and raw graph reconstruction | Reused | 32 T006 tests passed, 14 graph tests passed and 54 baseline tests ran with two skips. Real r0/region/r1 reconstruction compared every edge, key and coverage bit with the offline reference. |

## Requirement Coverage

| Requirement / scenario | Evidence | Result |
| --- | --- | --- |
| Frozen comparison / Enumerate the formal cohort | Protocol matrix and projected loading tests. Fixed count/GRU settings, 54 conditions per grain, original splits and training-only RMS. | Pass |
| Frozen comparison / Reject incompatible fit evidence | T006 parent guard and separate-process wrong chunk/device/data checks. | Pass |
| Graph fusion / Alpha zero and isolated self prediction | Exact same-weight α=0 and zero isolated messages in CPU fusion tests, with 3,459 parameters. | Pass on CPU |
| Graph fusion / Incoming neighbor in a different chunk | Asymmetric fixture confirms full-context predictions and gradients, full-window denominator and one optimizer step. | Pass on CPU |
| Canonical graph / Match r1 evidence even when paths differ | Prior real Parquet edge/key/coverage reconstruction, current portable bundle tests and report graph identity guards. | Pass |
| Canonical graph / Reject invalid graph evidence | Source replay, degree changes, changed mask and duplicate control fixtures reject invalid evidence and preserve structural pauses. | Pass |
| Validation freeze / Resolve checkpoint and fusion ties | Earliest checkpoint and smaller α exact ties, b excluded from choice, exercised by the engine and selection tests. | Pass |
| Validation freeze / Incomplete or incompatible evidence | Modified b summary, damaged history, changed graph and settings, test-loader sentinel. | Pass |
| Validation freeze / Test outcomes change after selection | Projected fit input, frozen admission, injected b-test failure with original selection and persisted pause. | Pass |
| Device, cost and recovery / Pass preflight and ten-epoch gate | Three samples, cumulative projection, same-trajectory continuation, public phase receipts and predecessor check, checkpoint/ledger retry. | Pass on CPU with available monitoring |
| Device, cost and recovery / CUDA or budget admission fails | Resource overflow, contention, time limits, no-device refusal, missing RSS and kernel fault probes stopped as expected. Successful CUDA execution evidence remains required. | Failure paths pass, CUDA success blocked V-007 |
| Four-window report / Compute paired benefit from all controls | Real and fixture Ridge identity checks, raw/clipped and paired scoring, saved recomputation and corruption probes. | Pass |
| Four-window report / Graph fails benefit criterion | Zero/negative and group-only fixtures preserve claim scope. | Pass |

## Findings

### V-001: Validation admitted incompatible evidence before testing

- Category: implementation
- Severity: high
- Requirement: T007 validation freeze and report admission.
- Repair status: verified-resolved
- Repair notes: `stages.py` verifies both repetitions' checkpoint identities and digests, epoch histories, selected epoch, validation labels, reproduced predictions and metrics before test access. The admission binds the run and cost decision. `test_t007_end_to_end` passed the modified summary, damaged history, changed graph and chunk, test loader sentinel, and injected b mismatch checks. The mismatch persisted a pause with the original selection and left the admission byte-identical.
- Reverification notes: Reran the end-to-end fixture with a wrong b summary, damaged history, changed graph and changed chunk. Invalid inputs were refused before the test loader. A perturbed b forecast persisted a pause and preserved the frozen selection and admission bytes.

### V-002: Public cost admission did not bind its receipts or support progression

- Category: implementation
- Severity: high
- Requirement: T007 formal run identity and §4 phase admission.
- Repair status: verified-resolved
- Repair notes: `cli.py`, `stages.py` and `cost.py` bind run, runtime, preflight, sample and prior-grain evidence and return consistent CLI status. Separate `python -m benchmark.multivariate_time_series.published_graph_comparison` processes completed all seven r0 fixture stages and admitted region sampling from the actual r0 decision, validation, report and recomputation receipts. Changed chunk, device and data each returned exit 2 at the cost-sample entry. The batch directory retains the r0 paths and shared ledger, with region and r1 receipts under their respective subdirectories.
- Reverification notes: Independent CLI invocations produced six successful r0 stage exit codes and rejected all three incompatible requests. The region cost sample required actual preceding comparable evidence and used the same ledger.

### V-003: Preflight accepted missing RSS and omitted graph-probe failure evidence

- Category: implementation
- Severity: high
- Requirement: T007 §4 and the spec scenario “CUDA or budget admission fails”.
- Repair status: verified-resolved
- Repair notes: T007 `resources.py` requires process-tree RSS at startup and during monitoring. The shared T006 sampler's strict option reports unreadable live child RSS to T007. T007 `stages.py` records the phase and failing operation and writes a failed preflight receipt and pause for RSS and GRU/graph probe failures. The injected RSS error blocked preflight and cost sampling, and an injected kernel error replaced an earlier passing receipt and blocked cost sampling. The full T007 unittest suite passed 109 tests, including lock, child overflow, sample/resume budget, and checkpoint-to-ledger recovery cases. `python -m unittest test_temporal_resources_recovery -q` passed 27 tests. Both suites used normal macOS process-tree access because the sandbox denies the required sysctl call. OpenSpec strict validation passed. The real CUDA success probe and checkpoint exercise remain pending on compatible hardware. This host reports `torch.version.cuda is None` and `torch.cuda.is_available() == False`.
- Reverification notes: Injected a process-tree sampling `PermissionError` and confirmed preflight and cost sampling stopped, no samples were produced, and each persisted diagnosis named `sample_process_tree_rss` and the stage. After establishing a passing preflight, injected a graph-kernel `RuntimeError`. The passing receipt was replaced with `status=fail`, the pause named `gru_graph_probe`, and cost sampling was refused. The full resource, budget and recovery suite passed.

### V-004: Cached DDS evidence skipped structure verification

- Category: implementation
- Severity: high
- Requirement: T007 §2 published and shuffled graph identity.
- Repair status: verified-resolved
- Repair notes: `graph.py` checks cached edge structure, per-context degrees and changes, and audit identities and counts. `stages.py` persists published graph and DDS failures at the shared input loaders. `test_t007_data_graph` rejected source replay and reassigned edges with matching digests. `test_t007_guardrails` confirmed the altered published-neighbor mask and duplicate controls both persist structural pauses.
- Reverification notes: Reran cache source-replay and degree-change cases with matching digests, plus wrong mask and duplicate controls. They were refused with the required structural diagnostics.

### V-005: The report accepted SharedRidge from a different data identity

- Category: implementation
- Severity: high
- Requirement: T007 §5 frozen, identity-consistent references.
- Repair status: verified-resolved
- Repair notes: `stages.py` and `cli.py` ingest the sealed P01 archive and frozen T006 JSON, validate identity, split, available labels and validation scores, and record source digests and validation receipts. `test_t007_end_to_end` rejected wrong data SHA-256, mode and same-shape labels. A read-only Python check reproduced validation MAE/MSE from `p01-r0-sharedridge-002.tar.gz` and `ridge-r1-validation.json`, and all aggregate and per-window MAE/MSE/RMSE values against the T006 follow-up at relative tolerance 1e-12.
- Reverification notes: Wrong source/mode/labels were rejected by fixture checks. Independently used the actual r0 archive and r1 JSON and reproduced their frozen validation scores and four-window aggregate scores.

### V-006: Saved recomputation passed with changed coverage evidence

- Category: implementation
- Severity: high
- Requirement: T007 §5 independent report recomputation.
- Repair status: verified-resolved
- Repair notes: `artifacts.py`, `report.py`, `stages.py` and `cli.py` preserve saved mask types and hashes, include shuffled baseline differences and fit/cost provenance, and recompute all report sections including test repetition from saved a/b forecasts. `test_t007_end_to_end` and `test_t007_report` passed valid recomputation and rejected altered coverage, labels, keys and predictions. The separate-process CLI returned 4 for altered coverage and 0 for the restored inputs.
- Reverification notes: Valid CPU fixture recomputation and public CLI recompute passed. Altering coverage, labels, keys or predictions was refused. Saved report sections include test repetitions, baseline differences, costs and fit provenance.

### V-007: Compatible CUDA execution evidence is unavailable

- Category: environment
- Severity: high
- Requirement: T007 preflight and task 3.1's actual compatible-CUDA receipt; the checkpoint exercise carried forward from V-003.
- Evidence: On this arm64 host, PyTorch 2.14.1 reports `torch.version.cuda == None` and `torch.cuda.is_available() == False`. No T007 success receipt for the current implementation was found in the repository.
- Expected: On compatible CUDA hardware, preflight saves a passing `checks.probe` receipt for the actual device, software build, deterministic float32 settings, graph forward and backward, and optimizer update. Checkpoint continuation is verified on that device.
- Actual: CPU execution and failure paths are verified. The CUDA success path remains unexercised.
- Repair guidance: Run a T007 development fixture on a compatible CUDA host using the current verification basis. The required evidence is hardware execution.
- Acceptance checks: Run `python -m benchmark.multivariate_time_series.published_graph_comparison preflight --device cuda` with the normal small fixture arguments, record the successful `preflight.json`, then sample and resume a graph trajectory on the same device. Review the fresh receipt, graph checkpoint, continuation result and execution identity.
- Repair status: blocked
