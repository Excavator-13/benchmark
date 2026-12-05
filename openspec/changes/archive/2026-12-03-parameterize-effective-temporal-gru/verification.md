# Implementation Verification

- Change: `parameterize-effective-temporal-gru`
- Schema: `spec-driven`
- Verdict: `PASS`
- Verified at: 2026-12-03, Asia/Shanghai
- Implementation roots: `E:\大创\benchmark`
- Verified revision: `bb63686a4aaa8d82624523d296740947b0d634d0`, with uncommitted change and research files

## Summary

Completed and interrupted CPU continuations passed. CUDA preflight, deterministic float32 fit, resumed fit and exact prediction comparison passed on the RTX 5060 Laptop GPU. The final CPU suite passed 230 tests, including historical compatibility, ledger preservation, cohort binding and saved-only diagnostics. Formal work remains subject to its live resource checks.

## Verification Basis

The bundled `python .agents/skills/openspec-e13-verify-change/scripts/verification_snapshot.py capture --root . --exclude 'benchmark/multivariate_time_series/tests/scratch/*' --output <temporary outside repo>` captured the common implementation and planning root. The exclusion covers old generated fixtures. The before snapshot and the snapshot after native testing both had SHA-256 `17504308d227ef49cfa4e77fadf97af91884641f3939398abbbd97a696c454a9`. After the final CPU run, `compare` reported only the apply-owned checkbox changes in `tasks.md`. The saved `verification-state.json` covers 2,688 files and has SHA-256 `2b47dfaf10080b4f3f4023a8c1679fbb64b1327a66a44fed21212ea817475f49`. All 27 checklist entries reflect completed work. The revised entry and evidence paths received incremental checks, supplemented by the complete temporal suite for inherited behavior. Synthetic outputs and their ledgers are workspace scratch artifacts.

The user ran `openspec validate parameterize-effective-temporal-gru --type change --strict --json --no-interactive` in regular PowerShell in `E:\大创\benchmark`. The current receipt has `valid: true`, `issues: []`, one pass and zero failures. `AGENTS.local.md` describes the local sandbox's schema lookup issue and the use of regular PowerShell output. The proposal, design, tasks, specification, research binding and handoff were read on disk.

## Apply Handoff Review

The handoff's continuation claims were checked with `ParametricContinuationTests` and scratch probes. The shared `r1` opt-in and CPU device-identity repair passed focused checks. Public model inheritance was exercised through real CLI preflight and a worker. Independent probes checked the controller and cohort reminders, including continuation history, staged report boundaries, and same-environment device recovery. V-001 through V-005 record the outcome of the corresponding rechecks.

## Checks

| Command or inspection | Result | Notes |
| --- | --- | --- |
| Current strict OpenSpec validation receipt | Pass | `valid: true`, zero issues. |
| `python -m unittest -v test_temporal_plan.ParametricContinuationTests` | Pass | 1 test in 166.634 s. A complete 200-epoch parent extended to 400, matched the uninterrupted validation MSE, and retained both plan hashes. The test also covered a parent stopped at epoch 2, combined epoch-10 billing, missing fixed diagnostics and a changed plan. |
| `scratch/cuda-reverify/verify_v5_interruption.py --added-tier` | Pass | An independently constructed 200-only parent stopped at epoch 2 and reached 400 when a new plan appended the target. |
| `scratch/cuda-reverify/verify_formal_v4_resume.py` | Pass | The public command inherited GRU and a scratch ledger from a formal fixture, resumed epoch 2 to 400, and rejected explicit LSTM without a child or parent mutation. |
| `scratch/cuda-reverify/verify_v5_cli_rejection.py --matching` | Pass | Changed data resulted in exit 2 with two original ledger entries and identical parent/ledger bytes. Matching data reached epoch 400 and added one entry. Wrong, replaced, missing and running billing identities and an incompatible recovery environment were refused. |
| `scratch/cuda-reverify/verify_v5_cohorts.py` | Pass | Frozen lineage is complete. Mixed ledgers, execution environments and continuation policies were refused. A paused candidate stayed incomplete, an exact tie chose the lower rate, and an incomplete report reached no data access. |
| Focused CLI, plan, diagnostics, selection, and evidence regression | Pass | 48 tests passed including the historical lightweight dependency test. An independent formal v5 diagnosis with model and data imports blocked rejected the wrong dataset and published matching plan-bound incomplete evidence. |
| `python -m unittest discover -v -s benchmark/multivariate_time_series/tests -p 'test_temporal*.py'` | Pass | Final stable temporal suite passed 230/230 in 2672.299 seconds. The scratch `sitecustomize.py` lets test directories inherit the workspace's Windows ACL. |
| `scratch/cuda-reverify/verify_cuda_smoke.py --incompatible-runtime` | Pass | RTX 5060 Laptop with PyTorch `2.6.0+cu124` returned `no kernel image`, reserved no child, and preserved the scratch ledger. |
| `scratch/cuda-reverify/verify_cuda_smoke.py --development` with isolated `2.7.1+cu128` | Pass | Actual CUDA kernel and deterministic float32 GPU fit. The public resume inherited the seed and ledger from epoch 2 and reached 200. Validation predictions exactly matched the uninterrupted public CUDA fit. Explicit CPU override and changed cuBLAS workspace were refused without child creation. |
| Formal synthetic CUDA preflight with live resource readings | Resource gate refused | The CUDA kernel passed and reported 7,359,954,944 free VRAM bytes. Concurrent tests left 3,737,427,968 free host RAM bytes, below the 6 GiB threshold. The successful synthetic smoke used development-only fixture readings for preflight. |
| Shared nograph suite and scoped `r1` checks | Pass with test environment adjustment | The wider run executed 288 tests, with three skips and a single Windows tmp ACL failure. That minimal-dependency check passed independently on all three historical schemas after applying inherited ACLs in its test subprocess. The current data and protocol suites passed 50/50. |
| `git diff --check` | Pass | No whitespace errors. |

The native smoke command was run from the repository root with `PYTHONPATH` set to `E:\大创\benchmark\scratch\t006-gpu-packages;E:\大创\benchmark\scratch\cuda-reverify;E:\大创\benchmark;E:\大创\benchmark\benchmark\multivariate_time_series\tests`, followed by `python -u scratch/cuda-reverify/verify_cuda_smoke.py --development`. The package prefix selects `2.7.1+cu128`. The scratch scripts use fixture data and separate ledgers. Removing `--development` uses the live formal resource gate on the same synthetic data.

## Requirement Coverage

| Requirement / scenario | Evidence | Result |
| --- | --- | --- |
| Parameterized T006 GRU plans, valid scope and range, invalid scope/range | Plan validation, research binding inspection and direct `r1` load | Pass for tested paths. |
| Historical plan, CPU evidence and legacy CUDA rejection | Full temporal suite, current shared baseline scope suite, public v4 fixture and artifact inspection | Pass. |
| Completed parent extension and interrupted recovery | Exact validation MSE for 200→400; interrupted 2→400; inherited scores, hashes and execution IDs | Pass. |
| Changed condition, non-increasing target or unverifiable billing | Missing diagnostic and changed-plan fixtures, parent ledger/environment mismatch matrix, public changed-data probe | Pass. V-003 verified resolved. |
| Complete cohorts, mixed cohorts and paused candidate readiness | Frozen lineage, rate candidates, exact tie, mixed ledger/runtime/policy and paused candidate, report sentinel | Pass. V-004 verified resolved. |
| Public formal resume model inheritance, explicit model conflict and historical incompatibility | Real v4 fixture and focused rejection cases | Model inheritance and conflict passed. Historical and plan validation paths exercised in focused tests. |
| CUDA opt-in, actual preflight, fp32 fit and original-environment recovery | Actual `cu124` incompatibility refusal and `cu128` native preflight, fit, recovered checkpoint, and exact prediction probe | Pass for the native synthetic fixture. |
| Incompatible device and runtime identities | Actual CUDA parent mismatches, saved mixed-device/build selection and a/b identity tests, and CUDA report environment sentinel before test access | Pass. |

## Findings

### V-001: Native CUDA execution remains unverified

- Category: environment
- Severity: high
- Requirement: V5 supports opt-in CUDA with a bound execution environment.
- Evidence: The RTX 5060 Laptop GPU has compute capability 12.0. The real public CUDA fit refused the incompatible PyTorch `2.6.0+cu124` kernel in preflight. A CUDA 12.8 build is being prepared.
- Expected: Run a CUDA preflight kernel and a seeds-preserving CUDA fit and recovery.
- Actual: Native incompatible-device refusal passed. PyTorch `2.7.1+cu128` executed hardware preflight, deterministic float32 fit and CUDA recovery on the same GPU.
- Acceptance checks: Run `scratch/cuda-reverify/verify_cuda_smoke.py` with the compatible build and record actual kernel, fit, checkpoint, device mismatch and exact recovered prediction results.
- Repair status: verified-resolved
- Reverification notes: The public CUDA resume reached epoch 200, and the saved validation array was exactly equal to the uninterrupted CUDA reference. The fixture verified parent identity, CUDA RNG tensor, float32 checkpoint weights and disabled TF32, and rejected both CPU override and incompatible cuBLAS workspace configuration. The formal synthetic preflight separately confirmed the CUDA kernel and refused insufficient live host RAM.

### V-002: Final broad historical regression remains unverified

- Category: environment
- Severity: medium
- Requirement: V1–v4 compatibility and inherited resource/budget gates.
- Evidence: The public formal resume passed. The Windows temp-directory problem was isolated using a workspace-local fixture override. The initial 227-test temporal run overlapped repairs and failed two timing-sensitive tests and one historical diagnostics dependency test. All three passed in the stable 230-test rerun.
- Expected: Run relevant broad suites on a stable revision with writable scratch fixtures.
- Actual: The stable full temporal regression passed 230/230. The one shared baseline subprocess affected by the Windows temporary-directory ACL passed with the scratch fixture adjustment.
- Repair status: verified-resolved

### V-003: Rejected public continuation consumes ledger time

- Category: implementation
- Severity: high
- Requirement: A continuation changes another effective condition.
- Evidence: `scratch/cuda-reverify/verify_v5_cli_rejection.py` pauses a v5 parent at epoch 2 and invokes the public CLI for 400 epochs with changed Parquet contents. The worker reports a data/protocol identity mismatch. No child appears and the parent hash remains unchanged. The ledger changes from two to three entries.
- Expected: Reject the request while preserving the parent and ledger.
- Actual: The controller records an execution before the worker performs its parent data check.
- Repair guidance: Check the resumed v5 data identity before controller billing registration. Preserve validation in the worker.
- Acceptance checks: The same probe reaches the data mismatch, exits nonzero, creates no child, and preserves the exact parent and ledger bytes. A matching public request still resumes.
- Repair status: verified-resolved
- Repair notes: `cli.py` now compares v5 preflight data identity with the saved parent before opening bookkeeping or reserving a worker. The worker still checks its own effective condition. `test_temporal_cli` passed the controller regression. In `verify_v5_cli_rejection.py`, the changed Parquet request exited 2, preserved both original ledger entries and exact parent/ledger bytes, and created no child. The same public probe with matching Parquet data resumed from epoch 2 through 400, retained the parent hash and recorded the successful child on the same ledger.
- Reverification notes: Independent scratch probe passed both cases after the diagnosis repair. The unchanged parent and ledger were checked by digest/byte comparison, and the matching child reached epoch 400 with exactly one additional entry.

### V-004: V5 selection and readiness do not bind the same ledger or freeze full parent lineage

- Category: implementation
- Severity: high
- Requirement: Continued candidates retain comparable selection and readiness identity.
- Evidence: `scratch/cuda-reverify/verify_v5_cohorts.py` generated plan-bound evidence with two distinct ledger IDs. Selection returned `frozen` and the readiness identity gate returned `pass`. A normal continued frozen selection stored only `continuation` and `parent_target_epoch`; the parent run ID, parent plan hash and parent checkpoint digest were absent.
- Expected: Bind one ledger throughout selection and readiness, and record the complete parent lineage for continued candidates.
- Actual: The saved selection can mix ledgers and does not freeze the complete parent identity.
- Repair guidance: Carry the ledger and parent lineage through v5 selection and readiness, check consistent identities, and preserve historical readers.
- Acceptance checks: The probe rejects mixed ledger candidates and readiness evidence. A valid continued selection freezes the parent identifiers and continues to reject mixed fresh/continued evidence before test access.
- Repair status: verified-resolved
- Repair notes: `checks.py`, `selection.py`, `diagnostics.py`, and `runner.py` now bind v5 evidence to one ledger and runtime environment, retain the complete parent lineage and compare the winner against its frozen identity. Resuming a continued run at the same target keeps both the immediate parent and the original continuation point. `verify_v5_cohorts.py` rejected both mixed-ledger cases, retained the parent IDs, and passed pre-test report gating. Focused `test_temporal_plan` cases passed for changed winner lineage, same-target interruption of a continuation, and historical v4 evidence.
- Reverification notes: The independent cohort probe preserved complete parent identity and rejected mixed ledger, CPU/CUDA and mismatched CUDA builds. The current focused suite passed the same-tier-recovery lineage and modified lineage checks.

### V-005: Historical saved-only diagnostics import model dependencies

- Category: implementation
- Severity: medium
- Requirement: A historical profile is invoked. The historical CLI path and saved artifacts retain their compatibility.
- Evidence: `python -m unittest -v test_temporal_repairs.SavedEvidenceRepairTests.test_cli_diagnose_needs_no_model_or_data_dependencies` fails with a public diagnostics error of `blocked dependency: torch`. The parent revision dispatches directly to the lightweight `diagnostics` module; the change dispatches through `runner`, which imports training, checkpoint and model modules at import time.
- Expected: Public saved-only diagnostics keep their existing dependency footprint and respect the v5 formal plan checks.
- Actual: Older valid evidence cannot be diagnosed in the historical minimal environment.
- Repair guidance: Keep the CLI entry on the saved-only diagnostics path and move or reuse its formal plan validation there.
- Acceptance checks: The existing historical minimal-dependency test returns 0. A formal v5 diagnosis still validates its plan and loaded evidence.
- Repair status: verified-resolved
- Repair notes: `cli.py` dispatches directly to the saved-only diagnostics module after running the shared lightweight formal validation. `runner.py` retains its caller entry through the same validation. All five `test_temporal_repairs.SavedEvidenceRepairTests` passed, including the subprocess that blocks torch, pandas, pyarrow and psutil. A formal v5 CLI regression rejected a mismatching dataset and passed the evidence identity gate with its bound screening run and temporary ledger.
- Reverification notes: The historical guarded subprocess and the independent formal v5 `verify_v5_minimal_diagnose.py` scratch probe both passed.
