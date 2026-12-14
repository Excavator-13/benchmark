"""三粒度需求与发布图规范加载、非自环覆盖掩码与三种图模式测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from benchmark.evolvegcn_h_comparison import checks, data as ev_data, graph as ev_graph, protocol
from benchmark.nograph_baseline import ridge as p01_ridge

from benchmark.evolvegcn_h_comparison.tests.fixtures import write_synthetic_parquet_pair


class DataGraphAndModesTests(unittest.TestCase):
    def test_published_datasets_and_graphs_match_protocol_assertions(self) -> None:
        expected = {
            "r0": (2335, 60804, 314),
            "region": (16345, 218840, 2185),
            "r1": (32690, 200736, 3756),
        }
        for name, (nodes, edges, covered) in expected.items():
            adapter = ev_data.load_demand_data(name, mode="count", require_published_shape=True)
            self.assertEqual(adapter.node_count, nodes)
            src_graph = ev_graph.load_source_graph(adapter, require_published_shape=True)
            self.assertEqual(src_graph.edge_count, edges)
            self.assertEqual(src_graph.covered_node_count, covered)
            self.assertAlmostEqual(src_graph.symmetry_rate, 1.0, places=12)

    def test_unaligned_fixture_reorders_identically_and_rejects_bad_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ordered = write_synthetic_parquet_pair(
                tmp / "ordered", contexts=(2, 10), skills_per_ctx=8, reorder_keys=False
            )
            shuffled_rows = write_synthetic_parquet_pair(
                tmp / "reordered", contexts=(10, 2), skills_per_ctx=8, reorder_keys=True
            )
            d1 = ev_data.load_demand_data("region", demand_path=ordered["demand_path"], require_published_shape=False)
            d2 = ev_data.load_demand_data("region", demand_path=shuffled_rows["demand_path"], require_published_shape=False)
            self.assertTrue(np.array_equal(d1.node_keys, d2.node_keys))
            self.assertTrue(np.allclose(d1.signal, d2.signal))

            g1 = ev_graph.load_source_graph(d1, graph_path=ordered["graph_path"], require_published_shape=False)
            g2 = ev_graph.load_source_graph(d2, graph_path=shuffled_rows["graph_path"], require_published_shape=False)
            self.assertEqual(g1.source_edges_sha256, g2.source_edges_sha256)
            self.assertEqual(g1.coverage_sha256, g2.coverage_sha256)

            # 拒绝 N < 6
            tiny_keys = [(0, i) for i in range(5)]
            tiny_sig = np.ones((5, 36), dtype=np.float64)
            with self.assertRaises(protocol.ProtocolError):
                ev_data.from_arrays("r0", tiny_keys, tiny_sig)

            # 拒绝权重列、自环边、未知端点
            bad_weight_path = tmp / "bad_weight.parquet"
            g_df = pd.read_parquet(ordered["graph_path"])
            g_df["edge_weight"] = 1.0
            g_df.to_parquet(bad_weight_path, index=False)
            with self.assertRaises(ev_graph.GraphError):
                ev_graph.load_source_graph(d1, graph_path=bad_weight_path, require_published_shape=False)

            bad_loop_path = tmp / "bad_loop.parquet"
            g_loop = pd.concat(
                [pd.read_parquet(ordered["graph_path"]), pd.DataFrame([{"region_id": 2, "row_id": 0, "col_id": 0}])],
                ignore_index=True,
            )
            g_loop.to_parquet(bad_loop_path, index=False)
            with self.assertRaises(ev_graph.GraphError):
                ev_graph.load_source_graph(d1, graph_path=bad_loop_path, require_published_shape=False)

            bad_end_path = tmp / "bad_endpoint.parquet"
            g_end = pd.concat(
                [pd.read_parquet(ordered["graph_path"]), pd.DataFrame([{"region_id": 2, "row_id": 0, "col_id": 999}])],
                ignore_index=True,
            )
            g_end.to_parquet(bad_end_path, index=False)
            with self.assertRaises(ev_graph.GraphError):
                ev_graph.load_source_graph(d1, graph_path=bad_end_path, require_published_shape=False)

    def test_graph_modes_real_no_edge_and_dds_v2_shuffled_preserve_coverage_and_degree(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pair = write_synthetic_parquet_pair(tmp, contexts=(0, 1), skills_per_ctx=8, active_skills_per_ctx=6)
            adapter = ev_data.load_demand_data("region", demand_path=pair["demand_path"], require_published_shape=False)
            src = ev_graph.load_source_graph(adapter, graph_path=pair["graph_path"], require_published_shape=False)

            real_g = ev_graph.resolve_execution_graph(src, graph_mode="real")
            no_edge_g = ev_graph.resolve_execution_graph(src, graph_mode="no_edge")
            self.assertEqual(no_edge_g.exec_edge_count, 0)
            self.assertEqual(no_edge_g.edge_index_array().shape, (2, 0))
            self.assertEqual(real_g.coverage_sha256, no_edge_g.coverage_sha256)

            # real/no_edge 不允许携带 shuffle_seed
            with self.assertRaises(protocol.ProtocolError):
                ev_graph.resolve_execution_graph(src, graph_mode="real", shuffle_seed=0)
            with self.assertRaises(protocol.ProtocolError):
                ev_graph.resolve_execution_graph(src, graph_mode="no_edge", shuffle_seed=0)
            # shuffled 缺失或越界报错
            with self.assertRaises(protocol.ProtocolError):
                ev_graph.resolve_execution_graph(src, graph_mode="shuffled", shuffle_seed=None)
            with self.assertRaises(protocol.ProtocolError):
                ev_graph.resolve_execution_graph(src, graph_mode="shuffled", shuffle_seed=3)

            # shuffled 0/1/2 可复现、严格保持出入度、不改变原始源图覆盖掩码
            shuf_hashes = set()
            n = src.node_count
            src_out = np.bincount(src.edges[:, 0], minlength=n)
            src_in = np.bincount(src.edges[:, 1], minlength=n)
            for s_seed in (0, 1, 2):
                g_s1 = ev_graph.resolve_execution_graph(src, graph_mode="shuffled", shuffle_seed=s_seed)
                g_s2 = ev_graph.resolve_execution_graph(src, graph_mode="shuffled", shuffle_seed=s_seed)
                self.assertEqual(g_s1.exec_edges_sha256, g_s2.exec_edges_sha256)
                self.assertNotEqual(g_s1.exec_edges_sha256, src.source_edges_sha256)
                self.assertEqual(g_s1.coverage_sha256, src.coverage_sha256)
                shuf_hashes.add(g_s1.exec_edges_sha256)
                self.assertTrue(np.array_equal(np.bincount(g_s1.exec_edges[:, 0], minlength=n), src_out))
                self.assertTrue(np.array_equal(np.bincount(g_s1.exec_edges[:, 1], minlength=n), src_in))
            self.assertEqual(len(shuf_hashes), 3)

            # 单边不可交换上下文必须报错拒绝
            keys = [(0, i) for i in range(6)]
            sig = np.ones((6, 36), dtype=np.float64)
            d_single = ev_data.from_arrays("r0", keys, sig)
            g_single = ev_graph.source_graph_from_edges(d_single, [(0, 1)])
            with self.assertRaises(ev_graph.GraphError):
                ev_graph.resolve_execution_graph(g_single, graph_mode="shuffled", shuffle_seed=0)

    def test_evaluate_report_baselines_large_count_roundtrip_and_misalignment_rejection(self) -> None:
        # 构造多上下文 (0, 1, 2) x 4 技能 = 12 节点，包含 ~1.8e4 量级（17849..17981）的整数计数节点、
        # 常规计数节点与全零节点；其中 skill == 0 使用可确定复现 float64 标准化/反标准化往返
        # 1-ULP (~3.64e-12 > 1e-12) 误差的 36 月整数序列。
        ulp_series = np.array(
            [
                278, 333, 111, 390, 278, 208, 6, 67, 356, 203, 358, 480,
                323, 370, 305, 150, 36, 306, 123, 60, 287, 305, 197, 314,
                496, 379, 461, 17948, 17928, 17970, 17961, 17924, 17863, 17889, 17895, 17866,
            ],
            dtype=np.float64,
        )
        keys = [(ctx, skill) for ctx in (0, 1, 2) for skill in range(4)]
        months = np.arange(36, dtype=np.float64)
        rows = []
        for ctx, skill in keys:
            if skill == 0:
                rows.append(ulp_series.copy() if ctx == 0 else ulp_series + float(ctx))
            elif skill == 1:
                series = 17860.0 + 45.0 * np.cos(0.29 * months + 0.7 * ctx) + 1.5 * months
                rows.append(np.round(series))
            elif skill == 2:
                rows.append(np.round(12.0 + 3.0 * np.sin(0.25 * months + ctx) + ctx))
            else:
                rows.append(np.zeros(36, dtype=np.float64))
        signal = np.stack(rows, axis=0)

        adapter = ev_data.from_arrays("region", keys, signal, mode="count")
        ridge_ref = ev_data.fit_shared_ridge_reference(adapter)
        report_arrays = adapter.report_arrays()

        # 显式断言该构造确实触发了旧版纯绝对容差 (atol=1e-12, rtol=0.0) 会误拒的 ULP 往返误差
        stats = ridge_ref["stats"]
        _, y_test_std = p01_ridge.build_design(adapter.signal, stats, report_arrays.starts)
        y_test_orig = stats.inverse_nodes_last(y_test_std.reshape(report_arrays.test_targets.shape))
        max_abs_err = float(np.max(np.abs(y_test_orig - report_arrays.test_targets)))
        self.assertGreater(max_abs_err, 1e-12)
        self.assertLess(max_abs_err, 1e-9)

        preds = ev_data.evaluate_report_baselines(adapter, report_arrays, ridge_ref)
        self.assertEqual(set(preds.keys()), {"LastValue", "SharedRidge"})
        for name in ("LastValue", "SharedRidge"):
            arr = preds[name]
            self.assertEqual(arr.shape, report_arrays.test_targets.shape)
            self.assertEqual(arr.dtype, np.float64)
            self.assertTrue(np.all(np.isfinite(arr)))
        expected_last = np.repeat(report_arrays.test_inputs[:, :, -1:], 3, axis=2)
        self.assertTrue(np.array_equal(preds["LastValue"], expected_last))

        # 真实布局错位或数值偏差仍必须被严格拒绝
        tampered = report_arrays.test_targets.copy()
        tampered[0, 0, 0] += 1.0
        bad_layouts = [
            ev_data.ReportArrays(
                test_inputs=report_arrays.test_inputs,
                test_targets=report_arrays.test_targets[::-1].copy(),
                starts=report_arrays.starts,
                node_keys=report_arrays.node_keys,
            ),
            ev_data.ReportArrays(
                test_inputs=report_arrays.test_inputs,
                test_targets=report_arrays.test_targets[:, ::-1, :].copy(),
                starts=report_arrays.starts,
                node_keys=report_arrays.node_keys,
            ),
            ev_data.ReportArrays(
                test_inputs=report_arrays.test_inputs,
                test_targets=tampered,
                starts=report_arrays.starts,
                node_keys=report_arrays.node_keys,
            ),
        ]
        for bad_report in bad_layouts:
            with self.assertRaisesRegex(
                protocol.ProtocolError,
                "SharedRidge test target layout does not match ReportArrays",
            ):
                ev_data.evaluate_report_baselines(adapter, bad_report, ridge_ref)
