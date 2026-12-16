# Implementation Verification

- Change: implement-t012-evolvegcnh-ablation
- Schema: spec-driven
- Verdict: PASS
- Verified at: 2026-12-16 22:31:30 CST (Asia/Shanghai)
- Implementation roots: `/Users/watuji/da_chuang/repos/benchmark`
- Verified revision: `711f02c8b0f4e0f1ed81be31916e514ec064737d` plus the dirty T012 implementation and repairs recorded by the snapshot.

## Summary

All eight findings are verified resolved. After the original sample attempts finish, destination-specific cost sampling produces isolated, charged measurements and allows a remaining trajectory to resume its original checkpoint.

All 55 T012 tests passed. The prior focused T008 and full T008/T006/T007 compatibility checks remain applicable to the unchanged legacy paths. Fresh r1, region and r0 CPU fixtures completed all 18 trajectories at 150 epochs and each recomputed with maximum absolute difference 0.0. Real CUDA, physical cross-machine runs and formal 500-epoch training remain unmeasured.

## Verification Basis

| Path or scope | Revision / content fingerprint / file inventory |
| --- | --- |
| Planning and scientific protocol | Current OpenSpec `contextFiles` and T012 v2 §§1–7. Snapshot comparison showed no change to these inputs. |
| Prior verification state | SHA-256 `121cb28210353301272240817f794111439c135d5ca2fbe1c8fb4ac8c0783fc9`, matching the prior report. |
| Modified implementation | `ablation/runner.py`, `cost.py`, `checks.py` and `tests/test_t012_recovery_cost_gates.py`. No additions or deletions in the snapshot comparison. |
| Prior CPU regression and immutable evidence | Reused the prior independent T006/T007 and graph regression results for unchanged code and dependencies. The unchanged fixture archive hash was checked again. |

Incremental verification of the affected cost, recovery and saved-delivery paths. Reused prior independent graph, model and compatibility evidence for unchanged code and execution conditions. Same repository root for implementation and planning. CPython 3.11 in `job-sdf-baseline`, CPU. No custom exclusions. The snapshot script includes tracked and non-ignored untracked files and omits workflow handoff, verification report and state files.

- Capture: `python3 .agents/skills/openspec-e13-verify-change/scripts/verification_snapshot.py capture --root /Users/watuji/da_chuang/repos/benchmark --output <before-or-after.json>`
- Compare: `python3 .agents/skills/openspec-e13-verify-change/scripts/verification_snapshot.py compare <prior-or-before.json> <before-or-after.json>`
- Prior/current comparison exit 1, four modified files. Before/after comparison exit 0, unchanged inputs during verification.
- `verification-state.json` SHA-256 `78d4bde0a1d3af2881d14078643fd5056fa05ab924ddad1c85b538236f8c3562` (3274 entries).

## Apply Handoff Review

The handoff identifies this change and repository. Its original implementation results predate these repairs. The original archive remains valid evidence for 150-epoch CPU fixtures. The archived runs use the earlier implementation, and fresh fixtures were generated for the repaired path.

| Reminder | Independent disposition |
| --- | --- |
| 1. Archive checksum and extraction | `shasum -a 256 -c fixture-deliveries.tar.gz.sha256` passed. Extracted fixture tests passed. The full digest in reminder 1 remains authoritative for that file. |
| 2. Fixture scope | Fresh 8-node 150-epoch CPU fixtures confirm complete histories. Formal budget, matrix and tail settings were checked by tests, with formal training and published datasets unmeasured. |
| 3. Hardware and migration | CPU numeric replay and simulated migration thresholds passed. Replayed both checkpoints of a simulated move. Simulated destination remeasurement after the three source pairs finish now permits the original checkpoint to resume. Physical hardware migration was not exercised. |
| 4. T008 compatibility | Defaults and shared paths unchanged in the repair snapshot. Retained the independent 13 focused tests from the previous run and the earlier staged compatibility evidence. |
| 5. Graph README contract baseline | Unchanged README and graph code. Prior independent checks reproduced the five existing documentation failures, with no current T012 dependency on them. |
| 6. Archived recompute | Saved-only checks on extracted evidence passed and omitted provenance was rejected. Reran report and recompute end to end against new deliveries. A copied delivery with destination remeasurement also passed, with either missing timing or billing evidence rejected. |

## Checks

| Command or inspection | Result | Notes |
| --- | --- | --- |
| `openspec validate implement-t012-evolvegcnh-ablation --type change --strict --json --no-interactive` | PASS | One change, zero issues. |
| `git diff --check` | PASS | No whitespace defects in the tracked worktree diff. |
| `python -m unittest discover -s benchmark/evolvegcn_h_comparison/ablation/tests -p 'test_t012_*.py' -v` | PASS | 55 tests in 20.396 s. |
| Prior focused T008 plan, data, model and engine checks | Retained | 13 tests passed in the previous independent verification, with relevant code unchanged. |
| Invoke `ablation.tests.make_fixture_evidence.main(["r1", "region", "r0"])` with `EVIDENCE_ROOT` set to a fresh temp directory, then recompute each delivery | PASS | All three CLI workflows completed 18 trajectories over 150 epochs. Saved-only maximum absolute difference was 0.0 for each. |
| Independent late destination change probe and focused edge-case tests | PASS | A missing projection blocked training. Three measurement-only fits reused the original conditions and billed the shared ledger. The original source checkpoints remained byte-identical, and the remaining trajectory continued from epoch 6 to 12. The focused tests covered both simulated backend directions and only two remaining updates on an original sample. |
| Fresh r1 delivery copied and rebuilt with destination remeasurement | PASS | Saved-only maximum absolute difference was 0.0. Removing `epoch-timing.json` or `billing.json` separately produced a failure naming the missing path. |
| Prior full T008/T006/T007 regression | Retained | Prior 375 passed and 4 skipped on unchanged legacy paths. No claim of a fresh full legacy run. |

## Requirement Coverage

| Requirement / scenario | Evidence | Result |
| --- | --- | --- |
| Protocol-isolated workflow · Start directly from r1, Resolve the frozen matrix, Run without T008 outputs | Current matrix/isolation tests and three fresh CLI flows, r1 first. | Pass. |
| Common grid · Canonicalize a context-qualified graph, Reject incompatible graph evidence | Current data/graph tests and fresh CPU fixtures. Existing frozen graph evidence binding remains unchanged. | Pass for software scope. |
| One recurrent path · Swap edges under fixed inputs and parameters, Traverse tied snapshots and independent splits | Current model and engine tests plus actual full fixture histories. | Pass on CPU. |
| Measured cost and validation evidence · Continue sampled trajectories, Fail a pre-report gate | Current budget, timing, resource and stage checks passed. Late destination measurements were isolated, charged and reused without double billing. | Pass. |
| Validation evidence · Freeze the selected epochs before test access | Current locked/forged selection tests, freeze and per-epoch evidence exercised on all grains. | Pass. |
| Recovery · Move a valid checkpoint, Stop invalid migration | Checkpoint replay, tolerance rejection, ledger identity and atomic recovery covered by the current suite and retained evidence. Independent late-device test resumed the original attempt after bounded measurement. | Pass for CPU fixtures and simulated changes. Physical migration unmeasured. |
| Reports · Score the complete saved matrix, Preserve zero denominators and failed checks | Current claims and report tests, per-round environment grouping, all three fresh recomputes and the copied delivery with additional device timings. | Pass. |
| Independent evidence · Deliver a partial copy, Verify all grains without formal execution | Provenance omission tests, missing measurement files and original missing weight/history/label tests passed. Fresh CPU fixtures used the shared CLI with no predecessor-grain receipt. | Pass for the fixture scope. |

## Findings

### V-001: Explicit resume bypasses the three-pair admission gate
- Category: implementation
- Severity: high
- Requirement: T012 gates execution by measured cost and validation evidence. T012 v2 §4.3. Design decision 3 and task 4.1.
- Repair status: verified-resolved
- Repair notes: `ablation/runner.py` shares fit and resume stage admission and requires an on-disk recovery checkpoint for resume. `test_resume_requires_stage_admission_and_existing_attempt` blocked premature a and b, rejected a nonexistent attempt, and completed a valid sampled resume.
- Reverification notes: Reran `test_resume_requires_stage_admission_and_existing_attempt`. Both premature stage requests and a nonexistent explicit attempt were rejected before updates. A permitted sampled checkpoint resumed on the original attempt.

### V-002: The second migration can skip checkpoint replay
- Category: implementation
- Severity: high
- Requirement: Auditable cross-machine recovery. T012 v2 §5 requires verification of the specific checkpoint before an update on migration.
- Repair status: verified-resolved
- Repair notes: `ablation/runner.py` compares the restored checkpoint environment with the destination and records the exact checkpoint seal and both environments. The expanded migration test observed replay for A and B on the same simulated destination. A failed tolerance check for B kept its checkpoint byte-for-byte, and a subsequent passing replay resumed B.
- Reverification notes: Reran `test_migration_environment_diff_records_replay_and_original_artifacts`. A and B each replayed on the same simulated destination. B's failing replay left its checkpoint unchanged. Its later passing replay resumed.

### V-003: Destination device cannot be sampled after the original three trajectories finish

- Category: implementation
- Severity: high
- Requirement: Measured cost and auditable cross-machine recovery. T012 v2 §§4.2 and 5.
- Repair status: verified-resolved
- Repair notes: `ablation/runner.py` and `ablation/cost.py` now run bounded, charged timing measurements for the original A, B and C0 conditions in a separate directory when the original attempts are complete or have too few rounds left. The shared ledger preserves source charges, and the measurements leave existing run attempts and checkpoints intact. `ablation/checks.py` requires the timing and billing records in saved deliveries. The cost and recovery tests simulated CPU-to-CUDA and CUDA-to-CPU timing keys, confirmed admission and continuation from epoch 6 after all three source pairs finished, and confirmed continuation from epoch 10 with only two updates left on a source sample. All 55 tests passed with `python -m unittest discover -s benchmark/evolvegcn_h_comparison/ablation/tests -p 'test_t012_*.py' -q`. Saved-only recomputation of a copied r1 delivery with added destination measurements returned zero difference and rejected an omitted timing file. Strict OpenSpec validation passed. Hardware execution used CPU.
- Reverification notes: With a 12-epoch CPU fixture and a five-epoch sample, completed all three a/b pairs, paused `a-s1-B` at epoch 6 and changed only the timing-device key to a previously unseen value. The cost gate initially refused resume. `run_cost_sample` then produced three isolated, bounded and charged measurements, kept the ledger ID and existing entries, and preserved all four checkpoint hashes before resume. `run_resume` completed epoch 12 on attempt 1. The two current targeted tests also passed for both simulated CPU/CUDA directions and a source checkpoint at epoch 10 of 12. A separately copied r1 fixture with the resulting timing and billing evidence recomputed exactly and rejected omission of either file. All compute in these tests used CPU.

### V-004: Missing inherited ledger resets cumulative spending
- Category: implementation
- Severity: high
- Requirement: Auditable cost linkage and recovery integrity. T012 v2 §§4–5.
- Repair status: verified-resolved
- Repair notes: `ablation/ledger.py` and `ablation/runner.py` check inherited identity, charged prefix and execution charge independently of the ledger path. The recovery regression rejected missing, substituted and truncated ledgers. A copied delivery retained its original ledger identity and entries and appended the resumed segment.
- Reverification notes: Reran `test_resume_requires_inherited_ledger_and_accepts_relocation`. Missing, replaced and truncated ledgers blocked. A complete relocated ledger retained its original ID and charges.

### V-005: Resume and training skip current resource checks
- Category: implementation
- Severity: high
- Requirement: Resource limits, available memory and disk, and environment-specific resource admission. T012 v2 §4.1–2, design decision 3, task 3.1.
- Repair status: verified-resolved
- Repair notes: `ablation/runner.py` measures current resources at admission and before each update, records the failing check and preserves the last complete round. The regression blocked resume with exhausted RAM, paused an active fit on a simulated disk drop after epoch 6, resumed that checkpoint, and exercised the VRAM failure branch with mocked CUDA memory.
- Reverification notes: Reran `test_resource_drop_pauses_resume_and_active_fit_at_last_checkpoint`. Low RAM blocked resume, a disk drop paused active training at the committed round, and a mocked low-VRAM check failed. The disk case resumed from the retained checkpoint.

### V-006: Incomplete provenance delivery still passes saved-only verification
- Category: implementation
- Severity: medium
- Requirement: T012 reports and recomputes the frozen comparison, and verifies completeness from the actual submitted directory. T012 v2 §§6–7, tasks 4.4 and 5.2.
- Repair status: verified-resolved
- Repair notes: `ablation/checks.py` and `ablation/report.py` bind root and selected-trajectory provenance. Saved-only recompute validates command history, source and protocol hashes, graph files, the ledger, and trajectory billing links. Tests passed a complete moved copy and rejected omission of individual command, ledger, environment, source, protocol, diff, billing and provenance evidence. Fresh r1, region and r0 CLI deliveries also recomputed with zero difference.
- Reverification notes: Reran `test_required_provenance_missing_from_delivery_copy` on an extracted copy. Omitting command history, ledger, environment log, source and protocol snapshots, source diff, billing or trajectory provenance each failed with the missing path.

### V-007: Same-backend machines collapse in the confounding check
- Category: implementation
- Severity: high
- Requirement: T012 outputs only conditional comparisons under complete environment and branch confounding. T012 v2 §§5–6.
- Repair status: verified-resolved
- Repair notes: `ablation/evidence.py`, `ablation/report.py`, `ablation/checks.py`, `ablation/claims.py` and `ablation/runner.py` associate measured rounds with their actual training environments and rederive confounding from saved evidence. The report and recompute regression exercised disjoint, shared and mixed simulated CUDA hosts. Only the disjoint case was conditional-only.
- Reverification notes: Reran `test_report_and_recompute_resolve_actual_training_environments`. The report and recompute used per-round simulated host evidence. Disjoint CUDA hosts restricted attribution, while shared and mixed cases retained their separate outcomes.

### V-008: Interrupted checksum publication makes the last round unreadable
- Category: implementation
- Severity: medium
- Requirement: Latest checkpoint and corresponding evidence are atomically recoverable. T012 v2 §5, task 3.3.
- Repair status: verified-resolved
- Repair notes: `ablation/state.py` atomically publishes one checkpoint file with its checksum. `ablation/runner.py` materializes best weights from the best state embedded in the committed recovery checkpoint. Fault injection recovered epoch 5 after interrupted checksum publication and finalized epoch 8 after best publication failed without taking another update. The full T012 unittest suite passed 53 tests and the focused T008 plan/model/data unittest suite passed 13 tests. Strict OpenSpec validation passed.
- Reverification notes: Reran `test_publication_failures_leave_coherent_recovery`. Failure while sealing a new checkpoint left the preceding complete epoch usable. Failure while publishing best weights after the final round allowed finalization from the committed checkpoint without another update.
