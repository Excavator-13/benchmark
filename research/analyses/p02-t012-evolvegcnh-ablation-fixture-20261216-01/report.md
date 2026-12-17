# P02-T012 EvolveGCN-H ablation — fixture software-delivery evidence

Date: 2026-12-16 (Asia/Shanghai). Scope: **software delivery verification for the T012
v2 workflow**, not a formal scientific experiment result.

## Archive and reproduction

The three actual fixture delivery directories (`r1`, `region`, `r0`) are kept as one
archive to avoid thousands of generated files in the repository:

- `research/analyses/p02-t012-evolvegcnh-ablation-fixture-20261216-01/fixture-deliveries.tar.gz`
  (`sha256 a64a46952ec9399a335622afcfcf49fce114ab87310fac111ecbf67d2b06248e`).
- Each grain root contains `config.json`, the synthetic `fixture/` inputs (`demand.parquet`,
  `graph.parquet`, `coverage.npz`), `delivery/`, `logs/` (each CLI invocation's argv,
  return code, stdout/stderr and elapsed time), `summary.json`, and `recompute-cli.json`.
  The archive's top-level directories are `r1/`, `region/`, `r0/`.

Unpack and re-check offline:

```bash
cd /Users/watuji/da_chuang/repos/benchmark
(cd research/analyses/p02-t012-evolvegcnh-ablation-fixture-20261216-01 && sha256sum -c fixture-deliveries.tar.gz.sha256)
mkdir -p scratch/t012-fixture-evidence
tar -xzf research/analyses/p02-t012-evolvegcnh-ablation-fixture-20261216-01/fixture-deliveries.tar.gz \
  -C scratch/t012-fixture-evidence
python -m benchmark.evolvegcn_h_comparison ablation recompute \
  --delivery-dir scratch/t012-fixture-evidence/r1/delivery
```

`ablation recompute` is saved-only: it does not read the fixture input Parquet files,
retrain, or import `torch`, `pandas`, `pyarrow`, `torch_geometric` or
`torch_geometric_temporal`. The test suite re-extracts the archive automatically when the
three delivery roots are absent.

To regenerate the fixture deliveries from scratch (r1 first, then region, r0):

```bash
python -u -m benchmark.evolvegcn_h_comparison.ablation.tests.make_fixture_evidence r1 --force
python -u -m benchmark.evolvegcn_h_comparison.ablation.tests.make_fixture_evidence region r0 --force
```

The generator drives the real CLI for every stage: `preflight -> cost-sample -> resume
a-s0-A -> fit a-s0-B, a-s0-C0 -> fit b-s0-A, b-s0-B, b-s0-C0 -> fit remaining 12 a ->
select -> report -> recompute`. r1 was generated first from an empty evidence root; no
T008 run directory, selection, weight, prediction or repetition receipt is provided or
read at any stage.

## Fixture budget and actual results

Fixture budget: 8 nodes, one context, all-node 12-month sine signal
`10 + 5*sin(2*pi*t/12)`, **150 epochs** (shortened fixture budget), 10-epoch cost sample
(epochs 6–10 median), CPU only. The formal frozen constants (500 epochs, 400/500 tail,
9,000 updates per grain, learning rates 0.003 for r0 and 0.01 for region/r1, 15 a + 3 b)
are asserted by the plan/protocol tests and were **not** trained at formal scale here.

| grain | frozen lr | fixture epochs | trajectories | validation gates | test unlocked | claims | recompute |
| ----- | --------: | -------------: | -----------: | ----------------- | ------------- | ------ | --------- |
| r1 | 0.01 | 150 | 18 (15 a + 3 b) | pass (completeness, init pairing, 3 validation repeats, A learning/beyond-zero/400-500-equivalent tail) | yes | valid_no_gain (formal conclusion allowed) | passed |
| region | 0.01 | 150 | 18 | pass | yes | valid_no_gain | passed |
| r0 | 0.003 | 150 | 18 | pass | yes | valid_no_gain | passed |

- Gate details per grain: `selection.json` → `validation_gates.gates` has
  `completeness=pass`, `init_pairing=pass`, `validation_repetition=pass` (3/3 pairs,
  same backend), `A_learning=pass` (`learning=pass`, `beyond_zero=pass`,
  `budget_tail=pass`). All three C graphs are distinct and preserve per-node in/out degree.
- Benefit rules: `report.json` → `claims` reports `valid_no_gain` with
  `formal_conclusion_allowed=true` (complete valid zero/negative outcomes are reportable).
  The fixture is not evidence of a real graph benefit.
- Every delivered `runs/<id>/attempt-01/` keeps `history.json` (150 contiguous epochs,
  one update per epoch, train loss, validation MSE/MAE, pre-clip gradient norm and
  clipping decision, TopK saturation, validation-prediction link), `gradients.json`,
  `scores.json`, `metrics.json`, `init-digest.json`, `identity.json`, `provenance.json`,
  `arrays.npz` (best validation predictions and labels), `weights/best.pt` and
  `recovery/last.pt` (with sha256 sidecars), per-run graph evidence, and cost/ledger data.
  `selection.json` freezes all 18 selected epochs, hashes and the gate receipt.
  `report/arrays.npz` holds the 4-window test inputs/targets, keys, months, group masks,
  baselines, per-trajectory predictions and validation evidence; `report/report.json`
  and `report/artifacts-sha256.json` are the sealed report and manifest.
- `report.json` includes the required disclosures: the test period was previously viewed;
  the graph construction cutoff is unknown; branch A retains full-graph TopK and shared
  weight evolution; the common learning rate was selected on the T008 real graph for seed 0
  and may favor B; stable benefits need the separate P01 five-seed evidence.
  It reports full-grid MAE/MSE/RMSE, window/horizon/activity/coverage groups with sample
  counts, negative-prediction rate, clipping sensitivity, costs by device, and the 3
  designated a/b test repeats.

## §7 software-delivery evidence index

Commands are in `logs/*.json` inside the archive; the command lines are also recorded in
each delivery's `commands.jsonl`. Test names below belong to the 44-test T012 suite
(`logs/t012-tests.log`, exit 0):

- Matrix and key mapping, three learning rates, 18 fits / 500 epochs / 9,000 updates and
  the 400/500 tail constants: `test_frozen_matrix_for_all_grains`,
  `test_validation_gates_pass_and_all_grains_share_formal_constants`,
  `test_config_rejects_frozen_overrides_and_wrong_namespace`,
  `test_t008_config_checkpoint_and_delivery_are_rejected`.
- Data alignment, L6/H3 windows, 27-month float64 RMS, test-label sentinel: 
  `test_reordered_rows_cross_context_duplicate_skills_and_float64_rms`.
- Graph mapping, coverage, edge direction, one unit loop per node, isolated nodes, empty
  contexts, swap counts, per-node in/out degree, three distinct controls, cross-trajectory
  reuse and rejection paths: `test_graph_branches_loops_degree_empty_context_distinctness_and_reuse`,
  `test_graph_audit_rejection_paths`, `test_preflight_graph_failure_records_pause`.
- A equals self-only convolution, B changes output, evolved weight is edge-independent,
  isolated nodes, tied TopK by global node order: 
  `test_self_loop_convolution_equivalence_weight_evolution_and_isolated_nodes`,
  `test_explicit_loops_are_equivalent_to_auto_self_loops`,
  `test_topk_global_tie_breaks_by_canonical_node_order`.
- Full-sequence prediction, weight carry, initial-weight gradient, init digest, 315
  parameters, FP32/cold start, selected-to-test and four-window carry:
  `test_full_trajectory_history_links_topk_init_pairing_and_fixed_scores`,
  `test_validation_and_test_cold_start_and_four_window_state_carry`.
- Per-epoch records, TopK saturation, validation prediction link, earliest-tie selection,
  initial best / exact tie / later best / non-finite pause:
  `test_best_selection_tie_cases_and_non_finite_pause`.
- Preflight/probe/resource/dependency/limit/output-conflict stop behaviour:
  `test_compute_probe_records_identity_neighbor_update_and_precision`,
  `test_dependency_and_resource_failures_pause`,
  `test_static_only_preflight_and_missing_limits_pause`,
  `test_output_conflict_and_frozen_override`.
- Cost formula, 30% report reserve, spend/time limits, limit-adjustment history, device
  switch projection, sample continuation, failed/reworked attempt charging:
  `test_projection_formula_known_timings`,
  `test_admission_spend_limit_and_report_reserve`,
  `test_limit_history_is_appended_without_resetting_ledger`,
  `test_device_switch_updates_projection_and_keeps_previous`,
  `test_failed_and_reworked_attempts_are_charged`,
  `test_sampled_attempt_is_continued_in_same_attempt`.
- Checkpoint resume equality with a continuous run, corruption, wrong identity/seed/graph,
  failed-attempt retention, earliest-completed reuse:
  `test_resume_after_interrupt_equals_continuous_run`,
  `test_checkpoint_roundtrip_corruption_and_identity_rejection`,
  `test_failed_attempts_kept_and_earliest_complete_attempt_reused`.
- Migration environment differences, replay pass/fail, CPU/CUDA thresholds, max prediction
  diff, original artifacts retained, precision/semantic-change block:
  `test_migration_environment_diff_records_replay_and_original_artifacts`,
  `test_replay_thresholds_cpu_and_cuda_and_identity_semantic_change_blocks`.
- Validation repeat admission, copied trajectory rejection, wrong backend, missing pair,
  cross-GPU-model same-backend evidence, cross CPU/CUDA separately:
  `test_validation_pair_gate_pass_cross_backend_missing_pair_and_copied_trajectory`.
- Learning/beyond-zero/tail controlled curves and zero-target handling:
  `test_learning_gates_controlled_curves_zero_target_and_tail`.
- Saved-evidence report/recompute, mean-of-C-MAEs (not mean prediction), zero denominator,
  negative outcome, RMSE constraint, group-only claim, confounding, missing seed:
  `test_overall_gain_uses_mean_c_mae_and_seed_paired_benefit`,
  `test_zero_denominator_is_non_assessable_and_seeds_are_not_dropped`,
  `test_complete_negative_outcome_is_valid`,
  `test_rmse_constraint_blocks_overall_gain`,
  `test_group_only_claim_is_scoped_without_dropping_other_results`,
  `test_missing_seed_is_incomplete_not_negative`,
  `test_environment_branch_confounding_is_detected`,
  `test_r1_report_contains_required_evidence_and_disclosures`,
  `test_baseline_identity_mismatch_is_rejected`,
  `test_report_is_locked_for_invalid_validation_evidence_or_changed_test_sample`.
- Offline recompute (blocked torch/pandas imports, source fixture removed), missing
  trajectory/epoch/weight/prediction/label/summary-only copies, tampered report/array,
  forged selection receipt: 
  `test_recompute_passes_and_does_not_need_torch_pandas_or_source_inputs`,
  `test_missing_trajectory_epoch_weight_prediction_or_label_blocks`,
  `test_tampered_report_array_or_forged_selection_receipt_is_rejected`.

## Regression checks (same session)

- T007 published-graph comparison: **117 passed, 31 subtests passed** (40.21 s).
- T006 / multivariate-time-series: **241 passed, 3 skipped, 172 subtests passed** (184.42 s).
- T008 fast modules (plan/protocol, data/graph/modes, model/engine): **13 passed** (1.44 s).
- T008 staged flow (`test_staged_flow_and_isolation`): **4 passed** (51.54 s).
- `graph_method` (including the existing EvolveGCN-H entry): **167 passed, 8 skipped,
  5 failed** — the 5 failures are the pre-existing `DocumentationContractTests`
  README/option contract failures already recorded in the archived T008 verification;
  `benchmark/graph_method` was not modified by T012.
- Full command outputs are in `logs/regression.log` and `logs/t008-staged.log`.

## Real, simulated, untested

- **Real this session:** single host macOS CPU (`job-sdf-baseline` Python 3.11,
  torch 2.14.1 CPU), 3 grains × 18 complete fixture fits (150 epochs each), real CLI
  preflight → cost-sample → resume/fit → select → report → recompute. No CUDA device was
  available.
- **Simulated differences (test fixtures, not hardware observations):** hostname / kernel
  / GPU-model strings changed in an environment segment to exercise migration replay;
  cross-CPU/CUDA and cross-GPU-model pair comparisons in the repeat gate; CPU/CUDA
  replay tolerances via synthetic prediction perturbation.
- **Untested / not claimed:** actual CUDA execution, AMP/TF32 runtime observation on a GPU,
  real cross-machine migration, real published r0/region/r1 formal runs, 500-epoch formal
  learning/tail outcomes, real VRAM measurements, and any scientific conclusion about
  graph benefit. Formal runs require the separately configured budget after this
  software verification.
