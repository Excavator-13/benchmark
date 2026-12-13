# Implementation Verification

- Change: add-published-graph-comparison
- Schema: spec-driven
- Verdict: PASS
- Verified at: 2026-12-12T15:23:54+0800
- Implementation roots: `/Users/watuji/da_chuang/repos/benchmark`
- Verified revision: `70b657aacfa39fd06cb660ea080855057bd32cc3`, with the untracked CUDA receipt package captured below

## Summary

Independent verification passed. The RTX 2080 Ti development fixture completed CUDA graph preflight, all three ten-epoch cost samples, and same-device continuation of the published-graph trajectory from epoch 10 to epoch 12. V-001 through V-007 are verified resolved. The CUDA fixture evidence covers software behavior.

## Verification Basis

| Path or scope | Revision / content fingerprint / file inventory |
| --- | --- |
| Implementation and planning root | Single repository root, 2,945 tracked or non-ignored files. |
| Previous independent input snapshot | `657fc0101064b4c22bcf21caa67a6063f877611d2d699de576724fbb0a7f7093` matches the prior report. After mapping the five moved planning files to their archive paths, their hashes match. The main spec preserves its previous bytes and adds the archived delta. The execution evidence package is new. |
| Current `verification-state.json` | SHA-256 `9c1f67e57530170743ea9476f74dcbce502ffb58901161abff8251b4ffc1c6d5`. |
| Research inputs | Frozen T007 protocol, P01 §6.2, P02 effective-training §5, and T006 follow-up report and coverage bundles. The [CUDA fixture run package](../../../../research/reports/p02-t007-cuda-v007-20261212-01/report.md) supplies hardware evidence. |

Captured before and after with `python3 .agents/skills/openspec-e13-verify-change/scripts/verification_snapshot.py capture --root "$PWD" --output <outside-root-snapshot>`. The bundled `compare` returned 1 against the previous snapshot and 0 between this round's before/after snapshots. No custom exclusions. The script excludes Git metadata and workflow report, state and handoff files, and observes Git ignores. This incremental review validated the archived change and independently checked the new CUDA receipts and checkpoints. The prior CPU suite, negative tests, CLI progression, raw-graph and baseline checks were retained because the implementation, tests, controlling requirements and relevant data are byte-identical to the previous basis. The full research matrix and its timing remain research execution.

## Apply Handoff Review

`implementation-notes.md` matches the change and root. It predates the repair. Its reminders were checked against the current worktree and the repair notes below.

| Reminder | Disposition |
| --- | --- |
| Compatible CUDA receipt | Verified against the remote receipt package for the byte-matched implementation. The RTX 2080 Ti used CUDA 12.8 and PyTorch 2.8.0+cu128. V-007. |
| Formal matrix and real r1 DDS cost | Previous CPU evidence includes the 54-fit development cohort. The new CUDA receipts cover three ten-epoch fixture samples. Real published graph mapping and coverage retain prior independent evidence. Full real-data timing and fitting belong to research execution. |
| Frozen SharedRidge inputs | Retained the previous independent read-only run of the real r0 P01 archive and r1 T006 JSON. V-005. |
| Test a/b failure path | Retained the verified b-prediction mismatch case. The saved pause preserves selection and leaves admission bytes unchanged. V-001. |
| Cross-granularity gate | Retained the previous separate-process checks of actual predecessor receipts and a shared ledger. The unchanged stage and admission behavior retains the previous regression evidence. V-002. |
| Live protocol, coverage bundle path and dirty tree | Current stage receipts recheck protocol/environment/graph identity. Three real graph fixtures retain their independently verified canonical keys and coverage bits. The remote runtime manifest matches the committed source and protocol bytes and the previous independent snapshot. |

## Checks

Python used `job-sdf-baseline` with `PYTHONPATH` set to the repo root and `PYTHONDONTWRITEBYTECODE=1`.

| Command or inspection | Result | Notes |
| --- | --- | --- |
| `openspec validate add-published-graph-comparison --type change --strict --json --no-interactive` | Pass | Zero issues. A temporary link under the original change name allowed the CLI to validate the archive in place. |
| From `benchmark/multivariate_time_series/tests`, `python -m unittest test_t007_protocol_matrix test_t007_data_graph test_t007_fusion_engine test_t007_cost_selection test_t007_report test_t007_guardrails test_t007_end_to_end test_temporal_resources_recovery -q` | Reused | 109 T007 and 27 T006 tests passed in the previous round. The suite used normal macOS process-tree access. |
| Separate `python -m benchmark.multivariate_time_series.published_graph_comparison` invocations on an 8-node, 40-epoch fixture | Reused | r0 preflight, sample, fit, validate, report and recompute all exited 0. Changed chunk/device/data cost requests exited 2. Region cost sample exited 2 before the predecessor report and recompute, then 0 after both passed. The shared ledger contained both grains. |
| Read-only `stages._baseline_predictions` with the real r0 archive and frozen r1 JSON | Reused | Validation MAE/MSE reproduced against recorded evidence. Four-window SharedRidge MAE/MSE were 274.765431/2,496,115.511330 for r0 and 27.471491/140,831.826936 for r1, consistent with the T006 follow-up. |
| Independent process sampler and device-probe fault injection | Reused | Injected `PermissionError` blocked both preflight and cost sampling with persisted diagnostics. Injected kernel `RuntimeError` replaced the prior passing preflight and wrote a pause. No sample was generated. V-003. |
| CUDA source provenance and [preflight](../../../../research/reports/p02-t007-cuda-v007-20261212-01/receipts/run/preflight.json) | Pass | Compared all 34 manifest entries to Git blob IDs at the recorded commit, local bytes and prior SHA-256. Recomputed receipt digests and checked CLI output, resource admission, 3,459 parameters, deterministic float32, TF32 disabled, finite loss and gradient, and chunk, α=0 and isolated-node checks. |
| CUDA [cost decision](../../../../research/reports/p02-t007-cuda-v007-20261212-01/receipts/run/cost/decision-r0.json), [ledger](../../../../research/reports/p02-t007-cuda-v007-20261212-01/receipts/run/ledger.json) and [resume output](../../../../research/reports/p02-t007-cuda-v007-20261212-01/receipts/evidence/resume.stdout.json) | Pass | Recomputed medians and projections for the three samples. Ledger counts each sample epoch and resumed epochs 11–12 once. Independently checked checkpoint hashes, history prefix, CUDA RNG, model identity and Adam update counts of 190 and 228. Checkpoints were inspected locally with restricted loading. |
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
| Device, cost and recovery / Pass preflight and ten-epoch gate | CPU stage and recovery tests plus the real CUDA probe, three sample receipts and same-device epoch-10-to-12 continuation. | Pass |
| Device, cost and recovery / CUDA or budget admission fails | Resource overflow, contention, time limits, no-device refusal, missing RSS and kernel fault probes stopped as expected. V-003. | Pass |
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
- Original evidence: The arm64 verification host had a CPU-only PyTorch build. The repository had no T007 CUDA success receipt at that time.
- Expected: On compatible CUDA hardware, preflight saves a passing `checks.probe` receipt for the actual device, software build, deterministic float32 settings, graph forward and backward, and optimizer update. Checkpoint continuation is verified on that device.
- Actual: The supplied CUDA fixture passed preflight, cost sampling and same-device checkpoint continuation on the RTX 2080 Ti.
- Repair guidance: Run a T007 development fixture on a compatible CUDA host using the current verification basis. The required evidence is hardware execution.
- Acceptance checks: Run `python -m benchmark.multivariate_time_series.published_graph_comparison preflight --device cuda` with the normal small fixture arguments, record the successful `preflight.json`, then sample and resume a graph trajectory on the same device. Review the fresh receipt, graph checkpoint, continuation result and execution identity.
- Repair status: verified-resolved
- Reverification notes: The [Linux RTX 2080 Ti execution](../../../../research/reports/p02-t007-cuda-v007-20261212-01/report.md) used byte-matched code, fixture and protocols. Independently verified the successful cross-chunk GRU/graph forward, backward and optimizer receipt, all three ten-epoch samples, and the published-graph checkpoint continuation on the recorded CUDA device. Both binary checkpoints match their summary and receipt digests, preserve identical run conditions and the first ten history entries, include CUDA RNG state, and advance Adam from 190 to 228 updates.
