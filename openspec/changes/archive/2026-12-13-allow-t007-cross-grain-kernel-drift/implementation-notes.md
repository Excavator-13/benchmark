# Implementation Notes

- Change: `allow-t007-cross-grain-kernel-drift`
- Schema: `spec-driven`
- Store: local
- Implementation root: `/Users/watuji/da_chuang/repos/benchmark`
- Updated: 2026-12-13T01:31:00Z
- Implementation revision: `023fb8bff0d390f9685d6048d4324bfe3e48aa51` with uncommitted implementation and pre-existing research changes
- Progress: 4/4 tasks complete. Independent verification is pending.

## Implementation Map

| Task and scenario | Code and tests | Decisions and evidence |
| --- | --- | --- |
| 1.1, start on a different Linux kernel and refuse incompatible runtimes | `benchmark/multivariate_time_series/published_graph_comparison/stages.py` (`_linux_platform_parts`, `_preceding_runtime_evidence`, `_previous_evidence`), `benchmark/multivariate_time_series/tests/test_t007_guardrails.py` (`PrecedingRuntimeTests`) | Exact equality takes the existing path. For differing identities, require matching runtime fields and a Linux platform string with one identifiable architecture adjacent to the libc suffix. |
| 1.2, bind and recheck evidence for fitting | `stages.py` (`_previous_evidence`, `run_cost_sample`, `_require_decision`), `test_t007_guardrails.py` (`PrecedingDecisionTests`) | Kernel drift adds `previous_evidence[grain].kernel_releases` with `previous` and `current` values. The existing decision digest covers the pair. Consumption rebuilds the evidence and requires a verified predecessor for later granularities. Exact-match receipt shape is preserved. |
| 2.1, staged Region cost admission and Region-to-r1 predecessor selection | `test_t007_guardrails.py` (`CrossGranularityCostTests`) | CLI test uses byte copies of the original r0 receipts, ledger and Region preflight. The mocked trajectory verifies three ten-epoch samples, 30 Region epoch charges and preserved r0 charges in the same ledger. The r1 fixture checks that Region is the required predecessor. |
| 2.2, within-granularity identity and frozen inputs | `test_t007_guardrails.py` (`PreflightRefusalTests.test_same_granularity_rejects_a_kernel_change_after_preflight`) | The same-granularity cost stage checks the full preflight identity before starting a sample. SHA-256 checks cover the saved r0 inputs and all three frozen protocol documents. |

## Checks Run

All commands ran from the implementation root during this apply session.

| Command | Result and setup |
| --- | --- |
| `PYTHONPATH=.:benchmark/multivariate_time_series/tests /opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest test_t007_guardrails.PrecedingRuntimeTests -v` | 1 test passed. |
| `PYTHONPATH=.:benchmark/multivariate_time_series/tests /opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest test_t007_guardrails.PrecedingDecisionTests -v` | 3 tests passed on rerun. Earlier runs exposed the fixture's decision-write order and sandbox-denied RSS sampling. Fixed the fixture write order and stubbed process-tree RSS for those focused tests. |
| `PYTHONPATH=.:benchmark/multivariate_time_series/tests /opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest test_t007_guardrails.CrossGranularityCostTests -v` | 2 tests passed, including the local cloud artifacts test. |
| `/opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest discover -s benchmark/multivariate_time_series/tests -p 'test_t007*.py' -v` | 116 tests passed in 35.411 seconds, with no skips. Ran outside the macOS sandbox so the existing resource tests could inspect real process-tree RSS. |
| `shasum -a 256 -c /tmp/t007-cross-grain-inputs-before.sha256` | All 12 files matched the pre-edit snapshot. The seven r0 batch inputs also matched `research/runs/p02-t007-r0-20261212T074123Z/region/r0-input-sha256.txt` after stripping the cloud worktree prefix. The three protocol digests matched the saved r0 `run.json` protocol identity. |
| `git diff --check` and `openspec validate allow-t007-cross-grain-kernel-drift --strict` | Passed. |

## Verification Reminders

- The Linux platform string includes the release, architecture and libc. Some hosts also report a processor field. Verify that ambiguous strings and non-release changes are rejected and that exact matches need no release pair.
- The Region CLI regression needs local artifacts under `research/runs/p02-t007-r0-20261212T074123Z/` and skips when any are absent. It ran here with the recorded runtime and preflight, mocked input reconstruction and training, and temporary outputs. Region CUDA training and real cost measurements were outside this apply run.
