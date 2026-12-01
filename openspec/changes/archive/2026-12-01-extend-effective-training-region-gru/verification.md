# Implementation Verification

- Change: extend-effective-training-region-gru
- Schema: spec-driven
- Verdict: PASS
- Verified at: 2026-12-01T20:11:30+08:00
- Implementation roots: `/Users/watuji/da_chuang/repos/benchmark` (`benchmark/multivariate_time_series`)
- Verified revision: `5a7b4580d77bb326be4fb79d0af3ef7a3e483a08` with modified and untracked implementation, tests, and change tasks recorded in the snapshot.

## Summary

V-001 through V-007 are verified resolved. Follow-up admission binds the predecessor's source, canonical nodes and split. The public 600-epoch fit and resume reject a changed source before launching a worker, and matching data reach the cost gate. The host suite passed with two Windows-only skips. Verification used synthetic data and temporary ledgers. This verdict establishes software readiness for the recorded inputs. Formal execution requires the research-side frozen protocol and configuration binding and authorization.

## Verification Basis

| Path or scope | Revision / content fingerprint / file inventory |
| --- | --- |
| Proposal, design, recurrent-forecasting-entry delta, tasks | Current apply context files. Tasks marked 12/12 complete. |
| D045 and `research/phases/P02/protocol-v4-region.md` | Current research rules and draft protocol. |
| Implementation, tests, dependency declarations and planning inputs | Repo-local OpenSpec and implementation root `/Users/watuji/da_chuang/repos/benchmark`. Snapshot inventories 2,662 files. |

Incremental review focused on follow-up identity and its effects on stage admission, preflight and recovery. Reran the full temporal suite because the implementation affects the shared entry paths. The prior snapshot matched the report's SHA-256 `68c082565a0a674aa4e6eb2285b3211969bd57e01dd6e71b8b5ad8722043cc63`. The bundled comparison identified changes in `temporal/cli.py`, `temporal/runner.py`, `temporal/stages.py` and `tests/test_temporal_region_flow.py`. Retained prior independent coverage and dispositions for unchanged behavior. Before and after checks, ran `python3 .agents/skills/openspec-e13-verify-change/scripts/verification_snapshot.py capture --root "$PWD" --output <before-or-after.json>`, then `verification_snapshot.py compare <before.json> <after.json>` with the same script. Verification inputs were identical before and after. No custom exclusions. Default Git inventory and workflow report, state and handoff exclusions apply. Final `verification-state.json` SHA-256 is `dc5474a952603927de271f5cc0c3d4f5100d791db4b0b4143bb53ccf799b11bc`.

## Apply Handoff Review

`implementation-notes.md` identifies the selected project and base commit. Its implementation map predates the repairs. The repair notes below guided independent checks. The V-007 note was verified with the public synthetic regression, a direct identity probe and inspection of the worker check before run reservation.

| Reminder | Disposition |
| --- | --- |
| Formal protocol and configuration freeze | The note describing presence-only checks is stale. Current preflight rejects the draft or missing/mismatched binding. V-002 resolved. |
| Literal D045 configuration hash and formatting behavior | Confirmed by `PlanValidationTests` and the shipped plan. |
| Fixed 400/600 trajectories and 20-epoch region fit | Confirmed by `test_fixed_complete_trajectories_keep_the_tier_identity` and `test_fit_consumes_the_resolved_tier_and_saves_the_region_identity`. |
| Transition entries debit zero and v3 ledgers remain readable | Confirmed by transition and legacy ledger tests. The canonical decision binds the predecessor's data identity. V-001 and V-007 resolved. |
| Configured reporting requires readiness in development | Confirmed by `ReportGateTests`. The formal 600 fixture now passes and stale linked evidence fails before test access, V-006 resolved. |
| Explicit tier and cross-tier refusal | Confirmed by `PlanValidationTests`, `PlanBindingTests`, and the report tier refusal test. |
| Caller-provided completed-fit evidence for projection | The note about caller-provided counts is stale. The ledger determines completed slots and duplicate inputs cannot reduce the projection, V-005 resolved. |
| Compatible Ridge required for a | Confirmed by the missing and incompatible baseline fixture tests. |
| Temporary absolute protocol paths for r2 | Confirmed in the fixture. The new public test reaches 30 epochs, resumes a paused candidate, selects and exercises the 30-epoch report on deterministic saved readiness evidence under the same plan and ledger. |

## Checks

| Command or inspection | Result | Notes |
| --- | --- | --- |
| `openspec validate extend-effective-training-region-gru --type change --strict --json --no-interactive` | Pass | One valid change, zero issues. |
| `PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/Caskroom/miniconda/base/envs/job-sdf-baseline/bin/python -m unittest discover -s benchmark/multivariate_time_series/tests -p 'test_*.py' -v` | Pass on host | 223 passed and two skipped for Windows alias and file sharing semantics. Runtime 174.992 seconds. |
| Public stage, successor fit and publication retry | Pass | Canonical decision reaches the 600-epoch sample. The stored decision can be republished to its original destination after a write failure. |
| Formal-policy preflight, b admission, matrix accounting and report tests | Pass | Temporary frozen binding and original-ledger stand-in exercise the formal policy. Failed repetition stops b. Duplicate matrix references and omitted optional references preserve projection and caps. Formal 600 report and saved-only recomputation succeed, with stale linked evidence refused before data access. |
| `RegionFlowTests.test_published_follow_up_reaches_a_fresh_cost_sample` | Pass | Public 600 fit rejects changed contents with matching keys and rejects changed keys before run creation. A direct worker call rejects changed contents. Matching fit reaches epoch 10, changed-source resume fails preflight, and matching resume retains the epoch-10 parent link and cost evidence. |
| Direct `stages.verify_transition_data` probe | Pass | Matching identity passes. Individually changed source hash, node key hash or split fails. Missing source or predecessor identity fails. |
| `git diff --check` and before/after snapshot comparison | Pass | No whitespace errors in tracked changes and no verification input changes. |

## Requirement Coverage

| Requirement / scenario | Evidence | Result |
| --- | --- | --- |
| Validated configuration. Malformed tier and changed configuration with the same protocol | `PlanValidationTests` and `PlanBindingTests` exercise malformed budgets, diagnostic and tail fields, formatting, same-path changes, missing and tampered snapshots. | Pass. Formal freeze rechecked under V-002. |
| Original r0 v3 input has no configuration hash | Existing CLI, artifact, selection, report and recovery regression tests ran on the host. | Pass. |
| Reusable stage rules. A configured next tier is blocked | `AStageGateTests`, `TransitionTests` and `RegionFlowTests` check eligible and ineligible outcomes, missing evidence, exhausted balance, current b gating and predecessor data identity. | Pass. |
| Another supported combination runs from configuration alone | `test_public_r2_follow_up_and_same_tier_resume` uses a temporary r2 20/30 plan, runs the 30-epoch fit, resumes at epoch 5, selects, and uses deterministic saved a/b evidence for readiness, four-window reporting and recomputation. Formal refusal and actual 20-epoch fits are separately covered. | Pass for the configured fixture. |
| Region identity. Equal scores across protocol/tier and different conditions | `PlanBindingTests` and `RegionFlowTests` cover same-tier compatibility and rejection of mixed evidence. Public fit and direct checks reject successor source, key and split differences. | Pass V-007. |
| Region identity. Formal scope or protocol invalid | `test_formal_preflight_checks_frozen_binding_and_original_ledger` covers draft, absent binding, mismatched hash and ancestry, and wrong ledger path, batch and identity. | Pass V-002, V-004. |
| Region identity. Interrupted same-tier run | `ResumeBindingTests` covers continuation equivalence and retained costs. Public r2 resume continues from epoch 5. Public region resume rejects changed data and accepts the matching epoch-10 parent. | Pass. |
| Fixed trajectories. Selection ties, truncated 600 trajectory, held-out changes | `PlanPropagationTests`, `RegionFlowTests` and existing data/engine/selection regressions exercise 7,600 and 11,400 update identities, 600 diagnostics and completeness, immutable checkpoints, seed-0 ties and reuse, 27-month RMS, and test-window isolation. | Pass for synthetic trajectory and training fixtures. |
| Region a-stage. Passed a with absent b, tail intervals disagree, tail plus another missing or failing gate | `AStageGateTests`, `RepetitionGateTests` and the public b fit checks cover threshold outcomes, stale a evidence, early refusal in both tiers and partial repetition failure. | Pass V-003. |
| Region a-stage. Only 400 tail failed, follow-up fails or requested again | `TransitionTests` and the public stage/fit tests exercise one-shot admission, publication retry, fresh sample, final-tier refusal and node identity. | Pass V-001 and V-007. |
| Cost and resources. Historical spending blocks follow-up, fresh measurement invalidates projection, watchdog stops | Cost projection and resource tests exercise current balance, same-trajectory sample, replay, cap and watchdog behavior. The successor cost gate explicitly stops at epoch 10 when the new estimate fails. | Pass V-004 and V-005. |
| Region testing. Early or incompatible report and unequal windows | `ReportGateTests` and `test_formal_600_four_window_report_and_stale_evidence` cover refusal, stale b evidence before test access, four starts, metrics and saved-only recompute. | Pass V-006. |
| V3 selection and readiness. Validation failure, test isolation, four windows, ties and missing repeat | Existing v3 CLI, report, selection and diagnostics regressions pass in the host run. The delta preserves the v3 scope. | Pass. |

## Findings

### V-001: Published transition cannot admit the follow-up fit

- Category: implementation
- Severity: high
- Requirement: Reusable validation and follow-up stage rules. Only the 400-epoch tail gate fails.
- Evidence: Use `RegionFlowTests._tier_evidence("400", tail_fails=True)`, then `_stage("400", block, a_runs, {}, admission)`. Supply the resulting file and that fixture's ledger to `fit --purpose development --plan <D045 plan> --tier 600 --data-name region --admission <file> --ledger <fixture-ledger> --batch-id p02-t006`. The stage exits 0 and the fit exits 2.
- Expected: A successful stage publishes verifiable evidence for the same transition recorded in the ledger.
- Actual: `cli.py:1195` records the first digest, then adds transition metadata. `cli.py:1211` hashes again with the old digest still in the payload. The consumer hashes with the digest field excluded and rejects the published artifact. The ledger digest also differs from the final digest.
- Repair guidance: Use a common canonical decision payload for publication and ledger verification. Preserve the one-shot property across publication failure or retry.
- Acceptance checks: Take the admitted 400-to-600 public path with the original temporary ledger. Verify the next worker reaches fresh preflight and sampling. Repeat the equivalent r2 20-to-30 flow from configuration alone and verify same-tier recovery, a/b and four-window recompute.
- Repair status: verified-resolved
- Reverification notes: The public 400-to-600 regression reaches the ten-epoch sample, and the publication retry restores the same decision only at its recorded destination. The r2 public flow also uses the admission to fit and resume under tier 30. V-007 tracks a distinct mismatch between successor and predecessor data.
- Repair notes: `cli.py`, `stages.py`, and `runner.py` use one canonical digest for the published decision and the original ledger record. Publication retry restores the stored decision at its original destination. `test_temporal_region_flow.py` and `test_temporal_stage_rules.py` cover publication failure and retry, a public 400-to-600 worker reaching the new ten-epoch cost gate, and public r2 20-to-30 fit, resume from epoch 5, and selection. Deterministic saved a/b fixtures under the same r2 plan and temporary ledger exercise readiness, four-window reporting, and saved-only recomputation. Host unittest discovery ran 225 tests, with 223 passing and two Windows-only skips.

### V-002: Formal entry accepts an unfrozen protocol

- Category: implementation
- Severity: high
- Requirement: Region protocol and tier identity. Formal region scope or protocol is invalid.
- Evidence: The shipped plan passed the public formal preflight probe with synthetic region Parquet. `research/phases/P02/protocol-v4-region.md:1` marks the file as a draft. `plan.py:420` pins the plan hash, while `protocol.py:286` checks presence and a freshly computed hash.
- Expected: Formal admission verifies a frozen binding between the approved region protocol lineage and configuration.
- Actual: The current on-disk draft is treated as finalized. The computed file hashes are not checked against a frozen protocol/configuration binding.
- Repair guidance: Verify the research-owned frozen binding at formal entry and retain temporary protocol identity for synthetic checks.
- Acceptance checks: Public formal preflight rejects the draft, absent or mismatched frozen binding, and modified bound ancestry. Use temporary approved evidence for a positive configuration check.
- Repair status: verified-resolved
- Reverification notes: The temporary formal-policy regression rejected the draft, missing freeze, changed plan hash, and changed ancestry. A matching temporary binding admitted preflight.
- Repair notes: `protocol.py` and `plan.py` require the research-owned `protocol-v4-region.binding.json` with the plan SHA-256 and ordered protocol document identities. `test_temporal_plan.py`, `test_temporal_region_flow.py`, and `temporal_plan_fixtures.py` cover public rejection of the draft, an absent binding, a mismatched plan hash, and changed ancestry, plus positive preflight with temporary approved evidence. Host unittest discovery ran 225 tests, with 223 passing and two Windows-only skips.

### V-003: b admission does not enforce the current a-stage and repetition outcome

- Category: implementation
- Severity: high
- Requirement: Region a-stage admission and one bounded follow-up. Three a runs pass but b is absent. The follow-up fails or is requested again.
- Evidence: With passing 400 a evidence from `RegionFlowTests._tier_evidence`, supply one matching seed-1 b generated by `synthetic_plan_run(..., validation_mae=90.0, repeat_role="b")` and omit the other b runs. Public `stage` returned `readiness=fail` and `next=b`. `stages.py:234` and `:284` gate stop on whether every b is present. `cli.py:697` uses an `elif` for b admission, so the follow-up branch never checks a successor a-stage pass.
- Expected: A failed repetition stops the tier. Every b fit requires verified a-stage evidence for its own tier and frozen conditions.
- Actual: With a known failing pair and missing pairs, further b remains eligible. Follow-up b checks only the predecessor transition. On the initial tier, the decision check compares the plan/tier and next label, without checking that the requested fit uses the linked frozen selection and conditions.
- Repair guidance: Require both transition eligibility and same-tier b admission where applicable, bind b to the consumed selection and conditions, and stop as soon as a required pair fails.
- Acceptance checks: Exercise early b refusal in both tiers, stale or mismatched b admission, and a failed pair while another pair is absent. A valid same-tier b fit proceeds only after its own a gate.
- Repair status: verified-resolved
- Reverification notes: Public stage stopped with one failed pair and two absent pairs. The b controls refused missing admission in both tiers and refused stale a evidence, cross-tier admission and a mismatched rate. Valid same-tier b reached its fresh cost sample.
- Repair notes: `stages.py`, `cli.py`, and `runner.py` recheck the frozen selection, linked runs, Ridge evidence and same-seed fit conditions for b. Successor b also requires the predecessor transition. Recorded b outcomes participate in each subsequent admission, and a failed pair stops the tier with other pairs absent. `test_temporal_region_flow.py` covers early refusal in both tiers, cross-tier and mismatched settings, stale saved a evidence, partial repetition failure and an admitted same-tier b reaching its cost sample. Host unittest discovery ran 225 tests, with 223 passing and two Windows-only skips.

### V-004: Formal region preflight accepts an unrelated batch ledger

- Category: implementation
- Severity: high
- Requirement: Region tiers enforce continuing ledger and resource gates.
- Evidence: The formal preflight probe used `--ledger <temp>/unrelated.json --batch-id unrelated` with a temporary `resources.Ledger` containing one second. The command returned `status=pass` and 43,199 seconds remaining. `cli.py:387` and `runner.py:1005` pass caller-selected ledger and batch values through.
- Expected: Formal stages preserve the original T006 batch and ledger identity and account against its historical spending.
- Actual: A fresh unrelated ledger can substitute for the continuing ledger in formal preflight. The configured fit path uses the same caller-selected ledger and batch.
- Repair guidance: Verify the original ledger and batch identity throughout formal stages and recovery, and keep temporary-ledger validation on synthetic paths.
- Acceptance checks: Using temporary ledger fixtures, reject alternate path/batch/ledger identity in formal controls and confirm current historical spending and budget debits constrain every subsequent stage.
- Repair status: verified-resolved
- Reverification notes: Temporary formal-policy regression rejected alternate path, batch and identity. Historical usage was included in the accepted ledger and exhaustion stopped preflight. The successor and resumed fit retained the same temporary ledger.
- Repair notes: `resources.py`, `cli.py`, and `runner.py` bind formal region preflight, fit, recovery and live stage accounting to the original T006 path, batch and ledger ID, and check that formal saved inputs carry that binding. `test_temporal_region_flow.py` substitutes temporary ledgers and checks alternate path, batch and ID refusal, accounting for historical charges, exhaustion after a debit, and the same ledger on successor fit and recovery. Host unittest discovery ran 225 tests, with 223 passing and two Windows-only skips.

### V-005: Completed fits used for projection and caps are not authoritative

- Category: implementation
- Severity: high
- Requirement: Region tiers enforce continuing ledger and resource gates. Maximum seven fits per tier and eleven on the follow-up route.
- Evidence: `runner._validated_tier_evidence([a_runs[0]] * 6, plan, plan.tier("400"))` returns six entries from one completed fixture run. `runner.py:487` uses the list length for the cap and outstanding matrix. Omitting the list presents a count of zero on a new invocation.
- Expected: Count distinct, verified, matrix-eligible completed fits bound to the experiment and ledger. Stop at the configured cap and project the actual remaining matrix.
- Actual: Duplicate evidence can reduce the seven-fit projection to one, and omitted evidence can leave the cap ineffective. No check there binds a completion to a distinct matrix role or continuing batch history.
- Repair guidance: Reconcile completed matrix slots against authoritative saved or ledger evidence, deduplicate identities and enforce tier and route caps across invocations.
- Acceptance checks: Repeated paths cannot decrease projection. Omitting prior completions cannot permit an eighth same-tier fit or a twelfth fit on the follow-up route.
- Repair status: verified-resolved
- Reverification notes: The r2 successor projected seven fits initially and six after one recorded complete slot despite six copies of the same optional reference. Ledger-backed cap tests refused eighth and twelfth fits with the optional evidence omitted.
- Repair notes: `resources.py`, `runner.py`, and `cli.py` record completed matrix slots on the continuing ledger and reconcile the linked run, status, history, and evidence hash. Optional paths serve as references to recorded completions. The r2 worker and resume fixture in `test_temporal_region_flow.py` exercises repeated references to the same fit and projects seven fits for the first slot and six after one recorded completion. `test_temporal_stage_rules.py` verifies that omitting all supplied evidence still refuses an eighth tier fit and a twelfth D045 route fit. Host unittest discovery ran 225 tests, with 223 passing and two Windows-only skips.

### V-006: Formal 600-epoch report uses the v3 epoch limit

- Category: implementation
- Severity: high
- Requirement: Region testing follows full same-tier readiness. Four test windows have unequal errors.
- Evidence: Build a `FitConfig` from the shipped 600 tier's epoch count and diagnostic epochs. `cfg.deviations(tier=tier)` is empty. Calling `report.formal_report_blockers(purpose="formal", config=cfg, ...)` produces `formal reporting requires complete protocol controls: epochs=600 (protocol 400)`. `runner.py:1386` invokes this helper, which calls `config.deviations()` at `report.py:247` without the tier.
- Expected: A ready 600-epoch configuration passes the configuration check and can produce an explicit four-window report with verified evidence and budget.
- Actual: The formal report refuses the 600-epoch fit before reading synthetic test arrays, even if all other blockers are cleared.
- Repair guidance: Use the resolved tier during formal report admission and keep legacy r0 v3 evaluation on its original controls.
- Acceptance checks: Use a complete formal-policy synthetic 600 fixture to exercise the public report path, four-window aggregation and saved-only recomputation. Failed or incompatible evidence must still leave the sentinel untouched.
- Repair status: verified-resolved
- Reverification notes: Public formal-policy 600 reporting passed under the frozen fixture, saved four windows with unequal errors, and recomputed MAE, MSE and RMSE. A stale linked b caused refusal before the loader sentinel was touched.
- Repair notes: `report.py`, `runner.py`, and `selection.py` use the resolved tier for formal controls. Configured reporting checks the frozen winner and every linked a/b run before test access. `test_temporal_region_flow.py` exercises public formal 600-tier reporting under temporary approved evidence and ledger, verifies aggregate MAE, MSE, RMSE and element counts for unequal test windows, recomputes from saved arrays, and confirms the data-access sentinel stays untouched with stale non-winner evidence. Host unittest discovery ran 225 tests, with 223 passing and two Windows-only skips.

### V-007: A recorded follow-up accepts different region nodes

- Category: implementation
- Severity: high
- Requirement: Region protocol and tier identity. The region protocol fixes validation windows and node identity. The next tier must use the qualifying predecessor's evidence.
- Evidence: Built complete 400-epoch screening and a fixtures with three canonical nodes from `fx.in_memory("region", 3, seed=21)`, a matching Ridge fixture and a tail-only failure. Public `stage` returned exit 0 and `next-tier`. Passed its unedited admission and the same temporary ledger to `runner.run_fit` as a 600-epoch seed-0 screening fit, with `fx.in_memory("region", 4, seed=22)` as data and a controlled sampler. The canonical node key hashes differed. It ran to epoch 10 and stopped with `cost_stop` under the deliberately high sample estimate. The existing public positive fixture `test_published_follow_up_reaches_a_fresh_cost_sample` also pairs predecessor fixture keys with a different successor Parquet.
- Expected: A successor fit keeps the qualifying predecessor's region data, canonical nodes and split. Changed identity fails before training or cost sampling. The successor still initializes and selects weights independently.
- Actual: `runner.py:536` validates the transition and current balance. `stages.py:470` checks the decision digest, ledger and cost, and returns without comparing successor data or keys against the qualifying predecessor. The tier's new fit can begin on different nodes.
- Repair guidance: Carry and verify the qualifying predecessor's data, canonical node and split identities during successor admission. Retain the same check for recovery through that transition.
- Acceptance checks: With synthetic Parquet and a temporary ledger, qualify a 400-epoch run, change source contents or canonical keys, and confirm public 600 fit refuses before a worker trains or produces a cost sample. Confirm same-identity data still admits a new screening fit and same-tier recovery.
- Repair status: verified-resolved
- Reverification notes: Confirmed that the ledger-bound decision carries the qualifying predecessor's dataset, mode, source, keys and split, and that the check runs in preflight and again before worker run reservation. Public synthetic fit and resume, the independent split and identity probe, and the configuration-reuse regression passed.
- Repair notes: `stages.py` stores the qualifying seed-0 predecessor's source hash, canonical node key hash, dataset, mode and split in the ledger-bound decision. `cli.py` and `runner.py` compare that identity during fit and resume preflight, and the worker repeats the check on the data it loads. `test_temporal_region_flow.py` uses one synthetic 400-epoch qualification to exercise changed-content and changed-key Parquet rejection before launch, worker rejection before run creation, and matching-source 600-epoch fit and resume through their cost gates. The focused r2 case completed a matching-source resume. A direct probe rejected changed split and missing identity. Host unittest discovery ran 225 tests with 223 passing and two Windows-only skips. Strict OpenSpec validation and `git diff --check` passed.
