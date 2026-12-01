# Implementation Notes

- Change: `extend-effective-training-budget-v3`
- Schema: `spec-driven`
- Store: local
- Implementation roots: `E:\大创\benchmark`
- Updated: 2026-11-29
- Implementation revision: unavailable; worktree is dirty
- Progress: 12/12 tasks complete; independent OpenSpec verification remains

## Implementation Map

| Task / requirement / scenario | Code and tests | Decisions / context |
| ----------------------------- | -------------- | ------------------- |
| 1.1, 1.2 protocol lineage and formal scope | `benchmark/multivariate_time_series/temporal/protocol.py`, `runner.py`, `cli.py`, checkpoint and recovery identity consumers | Identity order is v3, pinned v2, inherited v1. Formal work requires the research-owned `protocol-v3.md`. No research protocol was created or changed. |
| 2.1 trajectory controls | `benchmark/multivariate_time_series/temporal/protocol.py`, `engine.py`, `checkpoints.py`; `tests/test_temporal_engine.py`, `tests/test_temporal_data.py`, `tests/test_temporal_selection_diagnostics.py` | Shared protocol constants govern exact completeness, update count, diagnostic points and immutable checkpoint validation. |
| 2.2 saved readiness and tail gate | `benchmark/multivariate_time_series/temporal/diagnostics.py`; `tests/test_temporal_selection_diagnostics.py`, `tests/test_temporal_repairs.py` | Tail report now exposes `b320` and `b400`. The 1% and 2-of-3 thresholds are inherited unchanged. |
| 2.3 selection and test boundary | `benchmark/multivariate_time_series/temporal/selection.py`, `report.py`, `runner.py`; existing selection/report regression tests | Existing seed-0 candidate ordering, exact-tie rule, linked winner and explicit report stage remain in use. |
| 3.1 cost estimate and limits | `benchmark/multivariate_time_series/temporal/resources.py`, `protocol.py`; `tests/test_temporal_resources_recovery.py` | Epoch default now projects `1.3*(setup+2*400*t)`. Existing ledger and measured-sample gates remain in place. |
| 3.2 recovery identity | `benchmark/multivariate_time_series/temporal/checkpoints.py`, `recovery.py`, `runner.py` | Existing atomic epoch-boundary recovery validates the bound protocol payload, parent identity and cumulative ledger. |
| 3.3 public description | `benchmark/multivariate_time_series/temporal/cli.py`, `benchmark/multivariate_time_series/effective_temporal_training.py`, `README.md` section 4.7 | Public entry now identifies v3 and describes 400 epochs, formal scope, lineage and cost boundaries. |

## Checks Run

| Command | Working directory / setup | Result / evidence | Run time or revision |
| ------- | ------------------------- | ----------------- | -------------------- |
| `python -m unittest discover -s benchmark/multivariate_time_series/tests` | `E:\大创\benchmark`; synthetic temporary fixtures | 154 tests ran. The run reported 18 failures and 3 errors against the then-current v2 assertions and missing-protocol assumptions. Failures included 200-epoch fixture expectations and a controller timestamp race. The long suite was not rerun after updating relevant assertions. | 2026-11-29 |
| `python -m unittest discover -s benchmark/multivariate_time_series/tests -p test_temporal_selection_diagnostics.py -k budget_tail` | `E:\大创\benchmark`; elevated temporary-fixture access | Passed after updating the synthetic histories to 400 epochs. | 2026-11-29 |
| `python -m unittest discover -s benchmark/multivariate_time_series/tests -p test_temporal_repairs.py -k SavedEvidenceRepairTests` | `E:\大创\benchmark`; elevated temporary-fixture access | 5 tests passed. | 2026-11-29 |
| `python -m unittest discover -s benchmark/multivariate_time_series/tests -p test_effective_temporal_training.py -k versions_and_config_alias` | `E:\大创\benchmark` | Passed. | 2026-11-29 |
| `python -m unittest discover -s benchmark/multivariate_time_series/tests -p test_temporal_engine.py -k configuration_violations` | `E:\大创\benchmark` | Passed. | 2026-11-29 |
| `python -m unittest discover -s benchmark/multivariate_time_series/tests` | `E:\大创\benchmark`; synthetic temporary fixtures | Passed, 158 tests. | 2026-11-29 |
| `python -m unittest discover -s benchmark/nograph_baseline/tests` | `E:\大创\benchmark`; synthetic temporary fixtures | Passed, 287 tests with 3 skipped. CLI usage errors printed by negative tests were expected. | 2026-11-29 |
| `python -m unittest discover -s benchmark/multivariate_time_series/tests -p test_temporal_resources_recovery.py -k v2_recovery_state` | `E:\大创\benchmark`; synthetic interrupted parent and temporary ledger | Passed. Cross-version resume state was rejected and the parent tree stayed unchanged. | 2026-11-29 |
| Four focused regression tests for fresh fit, tail boundary, cross-version checkpoint and test-access sentinel | `E:\大创\benchmark`; synthetic temporary fixtures | Passed after correcting assertions found by the full suite. | 2026-11-29 |
| `python -m compileall -q benchmark/multivariate_time_series` | `E:\大创\benchmark` | Passed. Existing `Crossformer.py` syntax warnings were emitted. | 2026-11-29 |
| Direct protocol, identity, cost and tail smoke check | `E:\大创\benchmark` | Passed with 400 epochs, 7,600 updates, required diagnostic epochs, ordered v2/v1 hashes, 400-epoch estimate and `b320`/`b400` output. | 2026-11-29 |

## Verification Reminders

- No unresolved software verification gaps identified. The test suites used synthetic or temporary evidence only and did not access real research test-period data or write the real ledger.
- The repository does not yet contain `research/phases/P02/protocol-v3.md`. Formal v3 operations are intentionally rejected until the research-owned protocol is finalized and present.
- OpenSpec CLI validation was not run per the requested sandbox workflow. Run `openspec validate --change "extend-effective-training-budget-v3" --json` in the regular PowerShell window and return its output for the final artifact check.
- Software changes and tests do not declare T006 complete.
