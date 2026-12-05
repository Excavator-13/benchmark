"""Verify r1 LastValue on the P02 validation window with the P01 implementation."""

import json
from pathlib import Path
from time import perf_counter


def main():
    started = perf_counter()
    from benchmark.multivariate_time_series.temporal import data, resources
    from benchmark.nograph_baseline import baselines, metrics

    evidence_dir = Path(__file__).resolve().parent
    preflight = json.loads((evidence_dir / "preflight.json").read_text(encoding="utf-8"))
    demand = data.load_temporal_data("r1", demand_path=Path("dataset/demand/r1.parquet"))
    identity = demand.identity()
    if identity != preflight["checks"]["data"]["identity"]:
        raise ValueError("r1 demand identity differs from the formal preflight")

    arrays = demand.fit_arrays()
    validation = data.naive_validation_baselines(arrays)
    p01_predictions = baselines.naive_predictions(demand.demand.signal, arrays.validation_starts)
    p01_last_value = metrics.error_metrics(p01_predictions["LastValue"], arrays.validation_targets)
    for metric in ("MAE", "MSE", "elements"):
        if p01_last_value[metric] != validation["scores"]["LastValue"][metric]:
            raise ValueError(f"P01/P02 LastValue mismatch for {metric}")
    payload = {
        "data_identity": identity,
        "source_commit": preflight["checks"]["source"]["commit"],
        "validation_starts": validation["starts"],
        "validation_target_months": validation["validation_target_months"],
        "unit": "original count",
        "test_labels_used": validation["test_labels_used"],
        "scores": {name: validation["scores"][name] for name in ("Zero", "LastValue")},
        "p01_last_value_exact_match": True,
    }
    with (evidence_dir / "validation-baselines.json").open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    resources.record_helper_cost(
        ledger_path=resources.T006_LEDGER_PATH,
        batch_id=resources.T006_BATCH_ID,
        execution_id=f"validation-baselines@{evidence_dir.name}",
        seconds=perf_counter() - started,
        reason="r1 validation LastValue and Zero evidence",
    )
    print(json.dumps(payload["scores"]))


if __name__ == "__main__":
    main()
