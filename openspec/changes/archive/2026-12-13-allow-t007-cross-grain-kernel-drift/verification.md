# Implementation Verification

- Change: `allow-t007-cross-grain-kernel-drift`
- Schema: `spec-driven`
- Verdict: PASS
- Verified at: 2026-12-13T02:14:37Z
- Implementation roots: `/Users/watuji/da_chuang/repos/benchmark`
- Verified revision: `023fb8bff0d390f9685d6048d4324bfe3e48aa51` with uncommitted implementation and research files captured in the verification state

## Summary

The saved r0 evidence admits the recorded Region runtime when the Linux kernel release is the sole difference. All 117 T007 tests passed. The original invalid receipt and Unicode digest cases each wrote the required pause before sampling and invalidated the prior cost decision. V-001 and V-002 are verified resolved.

## Verification Basis

| Path or scope | Revision / content fingerprint / file inventory |
| --- | --- |
| Implementation and planning root | `verification-state.json` SHA-256 `e5be078ba5b16cab1ee0aa2671fc1e10972337cbceff4fd00003378cfef4d9c7`, 2,964 files |
| Saved r0 inputs | The previous verification matched the six preceding receipts and shared ledger against `research/runs/p02-t007-r0-20261212T074123Z/region/r0-input-sha256.txt` and the three frozen protocol documents against the r0 run identity. The recorded inputs and protocol documents are unchanged. |
| Local Region preflight fixture | The saved Region run and preflight are ignored by Git and the snapshot. The CLI regression used byte copies and rechecked the preflight digest and the matching run and control identities. |

Incremental independent review of the V-002 repair. The prior snapshot matches its reported SHA-256. The bundled comparison against the pre-check snapshot identified changes only to `stages.py` and `test_t007_guardrails.py`. Captured before and after with `python3 .agents/skills/openspec-e13-verify-change/scripts/verification_snapshot.py capture --root "$PWD" --output <temporary-json>` and ran the same script's `compare <before> <after>`. The comparison found no changes during verification. No custom exclusions. The script follows Git ignores and excludes the workflow handoff, report and state files.

The existing CUDA graph probe and same-device recovery paths retain hardware coverage from the [original independent verification](../archive/2026-12-11-add-published-graph-comparison/verification.md). Current verification traced the changed admission path and reran the full CPU suite. Region CUDA training and cost measurements remain research execution.

## Apply Handoff Review

`implementation-notes.md` names the current change, root and base revision and predates the repairs. The implementation map remains applicable to the original change. The exact-match case, recorded Linux pair and negative runtime cases passed again. The Region CLI test ran without a skip using the saved receipts, mocked training and temporary outputs. The V-001 and V-002 repairs were both tested independently.

## Checks

| Command or inspection | Result | Notes |
| --- | --- | --- |
| `openspec validate allow-t007-cross-grain-kernel-drift --type change --strict --json --no-interactive` | Pass | Zero issues. |
| `/opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest discover -s benchmark/multivariate_time_series/tests -p 'test_t007*.py' -q` | Pass | 117 tests, no skips. The suite ran with normal process-tree RSS access. |
| Focused preceding-runtime, preceding-decision and cross-granularity tests | Pass | Seven tests ran, including the saved Region CLI fixture. |
| Temporary CLI probe with three invalid preceding receipt shapes | Pass | A truncated r0 recomputation receipt, a top-level JSON array and a report with an array as `admission` each wrote `pause.json` with `reason=previous_granularity`, launched zero samples and blocked fitting with a previously valid decision. |
| Temporary CLI probe with an escaped lone Unicode surrogate in a preceding report | Pass | The CLI returned a protocol failure and wrote `pause.json` with `reason=previous_granularity` before any sample call. Fitting was rejected with the prior decision. Restoring the original report made that decision valid again. |
| `git diff --check` | Pass | No whitespace errors. |

## Requirement Coverage

| Requirement / scenario | Evidence | Result |
| --- | --- | --- |
| T007 enforces device, cost and recovery admission / Pass preflight and the ten-epoch cost gate | `run_cost_sample`, `_require_decision` and `run_fit` retain local preflight and cost admission. `StagedEndToEndTests` completed the CPU fixture. Guardrail tests covered sample recovery and single billing. Original CUDA evidence covers the device-specific path. | Pass |
| Start a new granularity on a host with a different Linux kernel | `PrecedingRuntimeTests` and `CrossGranularityCostTests` used releases `5.4.0-182-generic` and `5.4.0-126-generic`. The Region CLI reached three mocked ten-epoch trajectories, recorded both releases, and charged 30 sample epochs to the shared ledger. The r1 fixture verified direct Region predecessor selection. | Pass |
| Refuse incompatible preceding evidence | `PrecedingRuntimeTests` and `PrecedingDecisionTests` covered runtime, settings, receipt and decision mismatches. Independent CLI probes confirmed the pause for truncated and non-object receipts and a report with an escaped lone surrogate. | Pass (V-001 and V-002 resolved) |
| Refuse a within-granularity runtime change | `_require_preflight` still compares the full identity before cost sampling and via `_require_decision` before fitting. The same-granularity kernel test blocks sampling. The fixture suite covers a/b and checkpoint identity and recovery checks. | Pass |
| CUDA or budget admission fails | Existing CUDA unavailable and failed probe tests, guardrail resource and time tests, and cost projection limits passed. | Pass |

## Findings

### V-001: Invalid preceding JSON bypasses the pause receipt

- Category: implementation
- Severity: medium
- Requirement: “Refuse incompatible preceding evidence” in `specs/recurrent-forecasting-entry/spec.md`.
- Evidence: `stages.py:946` reads all preceding receipts before `run_cost_sample` can write its `previous_granularity` pause at `stages.py:839`. Reproduced with temporary fixtures by creating a completed r0 batch with `_write_completed_predecessor`, replacing its recomputation receipt with `b'{'` or `b'[]'`, and invoking `cli.main` for `cost-sample --dataset region` with a passing local preflight.
- Expected: The Region cost stage stops before launching a sample and writes a pause for the invalid preceding evidence.
- Actual: The truncated receipt raises `ProtocolError` during reading. The array reaches `.get()` and raises `AttributeError`. The CLI exits in both cases with no sample calls and no pause receipt.
- Repair guidance: Route unreadable and structurally invalid preceding receipts through the existing incompatible-evidence handling, preserving the digest and runtime comparisons for valid objects.
- Acceptance checks: Exercise the staged cost entry with truncated JSON and a valid JSON non-object in temporary preceding receipts. Assert that it starts no sample and writes `pause.json` with `reason=previous_granularity`. Rerun the current T007 suite.
- Repair status: verified-resolved
- Repair notes: Updated `benchmark/multivariate_time_series/published_graph_comparison/stages.py` so unreadable preceding receipts and receipts with invalid object shapes use the existing incompatible-evidence path. Added a CLI regression in `benchmark/multivariate_time_series/tests/test_t007_guardrails.py` for truncated JSON, a JSON array, and a report with a non-object admission. Before the repair all three cases lacked a pause receipt. After the repair all three wrote `pause.json` with `reason=previous_granularity`, launched no sample, and blocked fitting with a saved decision. From the repository root, `PYTHONPATH=.:benchmark/multivariate_time_series/tests /opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest test_t007_guardrails.PrecedingDecisionTests test_t007_guardrails.CrossGranularityCostTests -v` passed all 6 focused tests. `/opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest discover -s benchmark/multivariate_time_series/tests -p 'test_t007*.py' -q` passed all 117 tests with normal process-tree RSS access. Strict OpenSpec validation and `git diff --check` also passed.
- Reverification notes: The two original recomputation receipt failures and the invalid nested report object now take the `previous_granularity` pause path with zero samples. A previously valid Region cost decision was refused after each preceding receipt was replaced. Both the focused and full suites passed.

### V-002: An invalid Unicode escape bypasses the pause during digest computation

- Category: implementation
- Severity: low
- Requirement: "Refuse incompatible preceding evidence" in `specs/recurrent-forecasting-entry/spec.md`.
- Evidence: In a temporary completed r0 fixture, add a field with `chr(0xd800)` to the saved report and serialize it with `json.dumps(report, ensure_ascii=True)`. With the normal linked `admission_id` and a passing local preflight, run `cost-sample --dataset region` against that batch. The JSON loader returns a dictionary. The report digest in `_previous_evidence` then raises `UnicodeEncodeError` while encoding the canonical JSON as UTF-8.
- Expected: The invalid receipt stops sampling and produces `pause.json` with `reason=previous_granularity`.
- Actual: The CLI exits with code 1 and `kind=UnicodeEncodeError`, launches zero samples and leaves no pause receipt.
- Repair guidance: Treat receipt content that cannot be encoded for digest comparison as invalid preceding evidence. Preserve the existing strict digest checks for valid receipts.
- Acceptance checks: Repeat the temporary CLI probe using an escaped lone surrogate in a preceding report, assert the expected pause and zero sample calls, and confirm the valid saved r0 receipts still admit Region.
- Repair status: verified-resolved
- Repair notes: Updated `benchmark/multivariate_time_series/published_graph_comparison/stages.py` to return incompatible preceding evidence on a Unicode encoding error during receipt validation. The existing canonical digest comparisons still apply to encodable receipts. Extended the CLI regression in `benchmark/multivariate_time_series/tests/test_t007_guardrails.py` with an escaped lone surrogate in a linked report. The new case reproduced the missing pause before the repair. After the repair it wrote `pause.json` with `reason=previous_granularity`, launched zero samples, and blocked fitting with a saved decision. From the repository root, `PYTHONPATH=.:benchmark/multivariate_time_series/tests /opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest test_t007_guardrails.PrecedingRuntimeTests test_t007_guardrails.PrecedingDecisionTests test_t007_guardrails.CrossGranularityCostTests -v` passed all seven tests, including Region admission using the saved r0 receipts. `/opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest discover -s benchmark/multivariate_time_series/tests -p 'test_t007*.py' -q` passed all 117 tests with normal process-tree RSS access. Strict OpenSpec validation and `git diff --check` passed.
- Reverification notes: The original linked-report reproduction now writes the expected pause, launches zero samples and rejects the prior decision. Replacing the temporary damaged report with its original bytes revalidates the decision. The unchanged published r0 receipts also pass the Region CLI fixture.
