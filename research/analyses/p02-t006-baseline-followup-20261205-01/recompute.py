"""Compare frozen four-window predictions and derive published graph masks."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.multivariate_time_series.temporal import data, diagnostics
from benchmark.nograph_baseline import baselines, coverage, metrics, protocol, ridge


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
ROOT = RESEARCH.parent
REPORTS = RESEARCH / "reports"
R1_EVIDENCE = REPORTS / "p02-t006-r1-gru-v5-cuda-preflight-20261204-01"
BATCH = REPORTS / "p02-t006-execution-20261108-01"
TEST_RUNS = {
    "r0": ("p02-t006-r0-gru-v3-test-report-20261129-01",
           BATCH / "recompute-r0-gru-v3-test-20261129-01.json"),
    "region": ("p02-t006-region-gru-v5-cuda-600-test-report-20261203-01",
               BATCH / "recompute-region-gru-v5-cuda-600-20261203-01.json"),
    "r1": ("p02-t006-r1-gru-v5-cuda-600-test-report-20261204-01",
           R1_EVIDENCE / "recompute-r1-test-20261204-01.json"),
}


def read_json(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(value).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def published_mask(demand):
    name = demand.dataset
    path = ROOT / "dataset" / "graph" / f"{name}.parquet"
    if name != "r1":
        result = coverage.load_graph_coverage(name, demand.node_keys, graph_path=path)
        return result.mask, {**result.provenance, "source_path": str(path.relative_to(ROOT))}

    # Use the same context-qualified endpoint rule on the r1 canonical keys.
    graph = pd.read_parquet(path)
    columns = ["r1_id", "row_id", "col_id"]
    require(list(graph.columns) == columns and not graph.empty, "Invalid r1 graph schema")
    require(all(pd.api.types.is_integer_dtype(dtype) for dtype in graph.dtypes)
            and not graph.isna().any().any(), "Invalid r1 graph endpoint values")
    index = pd.MultiIndex.from_arrays(demand.node_keys.T)
    source = index.get_indexer(pd.MultiIndex.from_frame(graph[["r1_id", "row_id"]]))
    target = index.get_indexer(pd.MultiIndex.from_frame(graph[["r1_id", "col_id"]]))
    require((source >= 0).all() and (target >= 0).all(), "Unmatched r1 graph endpoints")
    nonself = source != target
    edges = np.unique(np.column_stack((source[nonself], target[nonself])), axis=0)
    symmetric = np.array_equal(edges, np.unique(edges[:, ::-1], axis=0))
    mask = np.zeros(demand.node_count, dtype=bool)
    mask[edges.ravel()] = True
    return mask, {
        "definition": coverage.COVERAGE_DEFINITION,
        "source": "raw_graph_parquet",
        "source_path": str(path.relative_to(ROOT)),
        "source_sha256": digest(path.read_bytes()),
        "graph_columns": columns,
        "directed_source_rows": len(graph),
        "self_loop_rows": int((~nonself).sum()),
        "unique_nonself_edges": len(edges),
        "duplicate_nonself_rows": int(nonself.sum()) - len(edges),
        "reverse_edge_symmetric": bool(symmetric),
        "node_keys_sha256": demand.keys_sha256,
        "key_columns": list(demand.key_columns),
        "used_for_forecasting": False,
    }


def archived_predictions(demand, windows, last_value):
    run = f"p01-{demand.dataset}-sharedridge-002"
    path = RESEARCH / "archives" / f"{run}.tar.gz"
    with tarfile.open(path, "r:gz") as archive:
        hashes = json.load(archive.extractfile(f"{run}/artifacts-sha256.json"))["files"]

        def read(member):
            content = archive.extractfile(f"{run}/{member}").read()
            require(digest(content) == hashes[member], f"Archive member differs: {member}")
            return content

        identity = json.loads(read("provenance.json"))
        for key in ("dataset", "mode", "source_sha256", "node_keys_sha256"):
            require(identity[key] == demand.identity()[key], f"Archive identity differs: {key}")
        split = json.loads(read("windows.json"))
        require(tuple(split["splits"]["test"]) == windows.starts
                and split["input_length"] == protocol.INPUT_LENGTH
                and split["horizon"] == protocol.HORIZON, "Archive windows differ")
        np.testing.assert_array_equal(np.load(io.BytesIO(read("gold/test.npy"))),
                                      windows.test_targets)
        archived_last = np.load(io.BytesIO(read("predictions/LastValue/test.npy")))
        np.testing.assert_array_equal(archived_last, last_value)
        shared_ridge = np.load(io.BytesIO(read("predictions/SharedRidge/test.npy")))
    return shared_ridge, str(path.relative_to(ROOT))


def r1_ridge(demand, windows):
    path = R1_EVIDENCE / "ridge-r1-validation.json"
    frozen = read_json(path)
    require(frozen["data_sha256"] == demand.identity()["source_sha256"]
            and frozen["node_keys_sha256"] == demand.keys_sha256
            and frozen["test_labels_used"] is False
            and frozen["split"]["train_starts"] == list(protocol.MAIN_SPLIT.train_starts)
            and frozen["split"]["validation_starts"] == list(protocol.MAIN_SPLIT.validation_starts),
            "r1 Ridge training or validation identity differs")
    stats = ridge.compute_training_stats(demand.signal, definition=protocol.MAIN_SPLIT)
    weights, bias = (np.asarray(frozen["model"][name]) for name in ("W", "b"))
    fit = demand.fit_arrays()
    prediction = ridge.predict_original(fit.validation_inputs[0], stats, weights, bias)
    scores = metrics.error_metrics(prediction, fit.validation_targets[0])
    for metric in ("MAE", "MSE"):
        np.testing.assert_allclose(scores[metric], frozen["validation"][metric], rtol=1e-12)
    prediction = np.stack([
        ridge.predict_original(inputs, stats, weights, bias) for inputs in windows.test_inputs
    ])
    return prediction, str(path.relative_to(ROOT))


def scores(prediction, windows, activity, neighbors):
    gold = windows.test_targets
    overall = metrics.error_metrics(prediction, gold)
    groups = {}
    for name, masks in (("activity_groups", activity), ("neighbor_groups", neighbors)):
        groups[name] = metrics.masked_group_metrics(
            prediction, gold, masks,
            global_absolute=overall["absolute_error_sum"],
            global_squared=overall["squared_error_sum"],
        )
    return {**overall, **groups, "windows": metrics.window_metrics(prediction, gold, windows.starts),
            "horizons": metrics.horizon_metrics(prediction, gold)}


def verify_array(content, receipt, name):
    require(digest(content) == receipt[name]["sha256"], f"Saved array differs: {name}")


def compare(name, runs, output):
    run_id, receipt_path = TEST_RUNS[name]
    directory = RESEARCH / "runs" / run_id
    identity = read_json(directory / "provenance.json")["data"]
    report = read_json(directory / "report.json")
    receipt = read_json(receipt_path)["inputs"]["arrays"]
    demand = data.load_temporal_data(name, demand_path=ROOT / "dataset" / "demand" / f"{name}.parquet")
    for key in ("dataset", "mode", "source_sha256", "node_keys_sha256", "key_columns"):
        require(identity[key] == demand.identity()[key], f"GRU identity differs: {name} {key}")
    windows = demand.report_arrays()
    expected = report["test_windows"]
    require(list(windows.starts) == expected["starts"]
            and list(windows.test_targets.shape) == expected["array_shape"]
            and expected["input_length"] == protocol.INPUT_LENGTH
            and expected["horizon"] == protocol.HORIZON, "GRU windows differ")
    for key, array in (("keys.npy", windows.node_keys), ("test/gold.npy", windows.test_targets)):
        content = io.BytesIO()
        np.save(content, array, allow_pickle=False)
        verify_array(content.getvalue(), receipt, key)

    mask, provenance = published_mask(demand)
    bundle = output / f"{name}-neighbors.npz"
    metadata = {
        "dataset": name,
        "nodes": demand.node_count,
        "key_columns": list(demand.key_columns),
        "definition": coverage.COVERAGE_DEFINITION,
        "definition_id": coverage.COVERAGE_DEFINITION_ID,
        "provenance": provenance,
    }
    np.savez_compressed(bundle, mask=mask, node_keys=windows.node_keys,
                        metadata=np.array(json.dumps(metadata, sort_keys=True)))
    neighbors = coverage.coverage_groups(mask)
    activity = {key.removeprefix("activity_"): value for key, value in demand.training_masks().items()
                if key.startswith("activity_")}
    report_metrics = report["metrics"]
    gru = {key: report_metrics[key] for key in
           (*metrics.error_metrics(windows.test_targets, windows.test_targets),
            "activity_groups", "neighbor_groups", "windows", "horizons")}
    for group, group_mask in activity.items():
        require(gru["activity_groups"][group]["elements"] ==
                int(group_mask.sum()) * len(windows.starts) * protocol.HORIZON,
                f"Activity group size differs: {name} {group}")
    split = {"windows": expected, "node_keys_sha256": demand.keys_sha256,
             "source_sha256": identity["source_sha256"]}
    last_value = baselines.naive_predictions(demand.signal, windows.starts)["LastValue"]
    ridge_prediction, source = (r1_ridge(demand, windows) if name == "r1"
                                else archived_predictions(demand, windows, last_value))
    predictions = {"LastValue": last_value, "Ridge": ridge_prediction}
    methods = {method: scores(prediction, windows, activity, neighbors)
               for method, prediction in predictions.items()}
    prediction_path = runs / run_id / "test" / "prediction.npy"
    gru_source = "saved formal report"
    gru_prediction = None
    if prediction_path.is_file():
        content = prediction_path.read_bytes()
        verify_array(content, receipt, "test/prediction.npy")
        gru_prediction = np.load(io.BytesIO(content), allow_pickle=False)
        recomputed = scores(gru_prediction, windows, activity, neighbors)
        for metric in ("MAE", "MSE", "RMSE"):
            np.testing.assert_allclose(recomputed[metric], gru[metric], rtol=1e-12)
        gru = recomputed
        gru_source = "verified saved test prediction"
    methods["GRU"] = gru
    deltas = {}
    for baseline in ("LastValue", "Ridge"):
        other = methods[baseline]
        deltas[baseline] = {
            "overall": {metric: gru[metric] - other[metric] for metric in ("MAE", "MSE")},
            "activity_groups": {
                group: {metric: (gru["activity_groups"][group][error_sum] -
                                 other["activity_groups"][group][error_sum]) / gru["elements"]
                        for metric, error_sum in (("MAE", "absolute_error_sum"),
                                                  ("MSE", "squared_error_sum"))}
                for group in activity
            },
        }
        for metric in ("MAE", "MSE"):
            np.testing.assert_allclose(
                sum(group[metric] for group in deltas[baseline]["activity_groups"].values()),
                deltas[baseline]["overall"][metric], rtol=1e-12, atol=1e-12,
            )
        if gru_prediction is not None:
            gold = windows.test_targets
            gru_error = np.abs(gru_prediction.astype(np.float64) - gold)
            other_error = np.abs(predictions[baseline].astype(np.float64) - gold)
            deltas[baseline]["paired_node_counts"] = {}
            for metric, left, right in (("MAE", gru_error, other_error),
                                        ("MSE", gru_error**2, other_error**2)):
                difference = (left - right).sum(axis=(0, 2))
                deltas[baseline]["paired_node_counts"][metric] = {
                    "higher": int((difference > 0).sum()),
                    "lower": int((difference < 0).sum()),
                    "equal": int((difference == 0).sum()),
                }
    return {"identity": split, "GRU_source": gru_source, "Ridge_source": source,
            "coverage": {**provenance, "bundle": bundle.name, "bundle_sha256": digest(bundle.read_bytes()),
                         "groups": {key: {"nodes": int(value.sum()), "fraction": float(value.mean()),
                                          "elements": int(value.sum()) * len(windows.starts) * protocol.HORIZON}
                                    for key, value in neighbors.items()}},
            "metrics": methods, "GRU_minus_baseline": deltas}


def seed2_history(runs):
    stage = read_json(R1_EVIDENCE / "stage-r1-ab-20261204-01.json")
    result = {}
    for role in ("a", "b"):
        entry = stage["inputs"][f"{role}_runs"]["2"]
        directory = runs / entry["run_id"]
        path = directory / "history.json"
        if not path.is_file():
            result[role] = {"status": "unavailable", "file": f"{entry['run_id']}/history.json"}
            continue
        require(diagnostics.evidence_sha256(directory) == entry["evidence_sha256"],
                f"Seed 2/{role} source evidence differs from the frozen stage")
        rows = read_json(path)["epochs"]
        require([row["epoch"] for row in rows] == list(range(1, 601)),
                f"Incomplete seed 2/{role} history")
        best = np.minimum.accumulate([row["validation_MSE"] for row in rows])
        result[role] = {"status": "available", "epochs": [
            {"epoch": row["epoch"], "MSE": row["validation_MSE"], "MAE": row["validation_MAE"],
             "best_MSE_through_epoch": float(best[row["epoch"] - 1])}
            for row in rows[399:]
        ]}
    if all(result[role]["status"] == "available" for role in ("a", "b")):
        result["max_absolute_difference_400_to_600"] = {
            metric: max(abs(left[metric] - right[metric]) for left, right in
                        zip(result["a"]["epochs"], result["b"]["epochs"]))
            for metric in ("MSE", "MAE", "best_MSE_through_epoch")
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--runs", type=Path, default=RESEARCH / "runs",
                        help="Original run root containing optional saved arrays and histories")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {name: compare(name, args.runs, args.out) for name in TEST_RUNS}
    result["r1_seed2_history"] = seed2_history(args.runs)
    (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
