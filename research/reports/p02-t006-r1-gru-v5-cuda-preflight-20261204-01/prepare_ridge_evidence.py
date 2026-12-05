"""Fit the P01 shared Ridge reference for r1 using only train and validation windows."""

import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter


def main():
    started = perf_counter()
    import numpy as np

    from benchmark.multivariate_time_series.temporal import data, diagnostics, resources
    from benchmark.nograph_baseline import metrics, protocol, ridge

    evidence_dir = Path(__file__).resolve().parent
    destination = evidence_dir / "ridge-r1-validation.json"
    if destination.exists():
        raise FileExistsError(destination)
    preflight = json.loads((evidence_dir / "preflight-retry-02.json").read_text(encoding="utf-8"))
    naive = json.loads((evidence_dir / "validation-baselines.json").read_text(encoding="utf-8"))
    demand = data.load_temporal_data("r1", demand_path=Path("dataset/demand/r1.parquet"))
    identity = demand.identity()
    if identity != naive["data_identity"] or identity != preflight["checks"]["data"]["identity"]:
        raise ValueError("Ridge input must match the r1 preflight and LastValue evidence")

    definition = protocol.MAIN_SPLIT
    validation_starts = list(definition.validation_starts)
    validation_months = list(definition.target_months_for("validation"))
    if validation_starts != naive["validation_starts"] or validation_months != naive["validation_target_months"]:
        raise ValueError("Ridge and LastValue validation windows differ")

    signal = demand.demand.signal
    stats = ridge.compute_training_stats(signal, definition=definition)
    x_train, y_train = ridge.build_design(signal, stats, definition.train_starts)
    x_val, y_val = ridge.build_design(signal, stats, validation_starts)
    frozen = ridge.select_lambda(ridge.fit_candidates(x_train, y_train, x_val, y_val, stats))
    winner = frozen["selected_candidate"]
    prediction = ridge.predict_from_standardized(x_val, stats, winner["W"], winner["b"])
    validation_targets = demand.fit_arrays().validation_targets
    checked = metrics.error_metrics(prediction.reshape(validation_targets.shape), validation_targets)
    for name in ("MAE", "MSE"):
        np.testing.assert_allclose(checked[name], winner[f"validation_{name}"], rtol=1e-12, atol=1e-12)

    payload = {
        "dataset": identity["dataset"],
        "mode": identity["mode"],
        "data_sha256": identity["source_sha256"],
        "node_keys_sha256": identity["node_keys_sha256"],
        "split": {
            "train_starts": list(definition.train_starts),
            "validation_starts": validation_starts,
            "validation_target_months": validation_months,
        },
        "preprocessing": {
            "definition": "per-node standardization",
            "training_months": list(stats.train_observation_months),
            "ddof": 0,
            "constant_node_std": 1.0,
        },
        "selection": {
            "lambda": frozen["selected_lambda"],
            "selected_on": "validation",
            "metric": frozen["selection_metric"],
            "tie_break": frozen["tie_break"],
            "candidate_table": frozen["candidate_table"],
        },
        "validation": {name: float(winner[f"validation_{name}"]) for name in ("MAE", "MSE")},
        "raw_target_recompute": {name: checked[name] for name in ("MAE", "MSE", "elements")},
        "test_labels_used": frozen["test_labels_used"],
        "model": {
            "backend": winner["backend"],
            "solver_version": winner["solver_version"],
            "alpha": winner["alpha"],
            "M": winner["M"],
            "W": winner["W"].tolist(),
            "b": winner["b"].tolist(),
        },
        "source": {
            "data_path": identity["source_path"],
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "python": sys.version.split()[0],
            "device": "cpu",
        },
    }
    compatibility = diagnostics._baseline_compatibility(
        {0: {
            "dataset": identity["dataset"],
            "data_sha256": identity["source_sha256"],
            "keys_sha256": identity["node_keys_sha256"],
            "baselines": {"scores": naive["scores"]},
        }},
        payload,
    )
    if compatibility["status"] != diagnostics.PASS:
        raise ValueError(compatibility["reasons"])
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    resources.record_helper_cost(
        ledger_path=resources.T006_LEDGER_PATH,
        batch_id=resources.T006_BATCH_ID,
        execution_id=f"ridge-validation@{evidence_dir.name}",
        seconds=perf_counter() - started,
        reason="r1 shared Ridge validation reference",
    )
    print(json.dumps({"lambda": frozen["selected_lambda"], **payload["validation"]}))


if __name__ == "__main__":
    main()
