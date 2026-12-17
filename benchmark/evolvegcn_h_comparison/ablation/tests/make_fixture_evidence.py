"""Generate small-sample T012 fixture deliveries for all three grains.

Run from the repository root with the benchmark Python environment::

    python -m benchmark.evolvegcn_h_comparison.ablation.tests.make_fixture_evidence r1

Each grain gets an isolated fixture namespace (small 8-node sine signal, 150
epochs, 10-epoch cost sample) and is driven through the real CLI entry:
preflight -> cost-sample -> resume/fit -> select -> report -> recompute.
The r1 grain can be generated first without any T008 run directory or receipt.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .. import protocol as ab_protocol
from . import fixtures as fx

REPO = ab_protocol.t008_artifacts.repo_root()
EVIDENCE_ROOT = (
    REPO / "research" / "analyses" / "p02-t012-evolvegcnh-ablation-fixture-20261216-01"
)
GRAIN_ORDER: Sequence[str] = ("r1", "region", "r0")
FIXTURE_EPOCHS = 150
FIXTURE_SAMPLE_EPOCHS = 10
LIMITS = {
    "time_seconds": 300,
    "ram_bytes": 4 * 1024**3,
    "disk_bytes": 5 * 1024**3,
    "spend_seconds": 3600,
}


def _run(cmd: List[str], *, cwd: Path, log: Path) -> Dict[str, Any]:
    started = time.time()
    proc = subprocess.run(
        cmd, cwd=str(cwd), capture_output=True, text=True, timeout=7200
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        json.dumps(
            {
                "argv": cmd,
                "cwd": str(cwd),
                "returncode": proc.returncode,
                "seconds": time.time() - started,
                "stdout": proc.stdout[-20000:],
                "stderr": proc.stderr[-5000:],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}"
        )
    return json.loads(proc.stdout)


def generate_grain(grain: str, *, force: bool = False) -> Dict[str, Any]:
    grain_dir = EVIDENCE_ROOT / grain
    if grain_dir.exists():
        if not force:
            raise SystemExit(f"{grain_dir} exists; pass --force to regenerate")
        shutil.rmtree(grain_dir)
    grain_dir.mkdir(parents=True)
    fixture = fx.build_ablation_fixture(
        grain_dir / "fixture",
        grain=grain,
        contexts=(0,),
        skills_per_ctx=8,
        signal_kind="sine",
    )
    payload = fx.make_config_payload(
        fixture,
        output_root=grain_dir / "delivery",
        epochs=FIXTURE_EPOCHS,
        sample_epochs=FIXTURE_SAMPLE_EPOCHS,
        limits=LIMITS,
    )
    # Relative paths keep the archived config usable after extraction elsewhere.
    payload["output_root"] = "delivery"
    payload["demand_path"] = "fixture/demand.parquet"
    payload["graph_path"] = "fixture/graph.parquet"
    payload["coverage_path"] = "fixture/coverage.npz"
    config_path = grain_dir / "config.json"
    config_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logs = grain_dir / "logs"
    base = [sys.executable, "-m", "benchmark.evolvegcn_h_comparison", "ablation"]
    cfg = ["--config", str(config_path)]

    summary: Dict[str, Any] = {"grain": grain, "commands": []}

    def run(stage: str, extra: List[str]) -> Dict[str, Any]:
        cmd = base + [stage] + cfg + extra
        result = _run(cmd, cwd=REPO, log=logs / f"{stage}.json")
        summary["commands"].append({"stage": stage, "argv": cmd, "returncode": 0})
        return result

    run("preflight", [])
    run("cost-sample", [])
    # r1 is generated first: no T008 run directory or prior-grain receipt exists.
    run("resume", ["--trajectory", "a-s0-A"])
    for tid in ("a-s0-B", "a-s0-C0"):
        run("fit", ["--trajectory", tid])
    for tid in ("b-s0-A", "b-s0-B", "b-s0-C0"):
        run("fit", ["--trajectory", tid])
    for seed in (0, 1, 2):
        for label in ("A", "B", "C0", "C1", "C2"):
            tid = f"a-s{seed}-{label}"
            if tid in ("a-s0-A", "a-s0-B", "a-s0-C0"):
                continue
            run("fit", ["--trajectory", tid])
    selection = run("select", [])
    report = run("report", [])
    delivery = grain_dir / "delivery"
    recompute_out = grain_dir / "recompute-cli.json"
    if recompute_out.exists():
        recompute_out.unlink()
    recompute = _run(
        base + ["recompute", "--delivery-dir", str(delivery), "--output", str(recompute_out)],
        cwd=REPO,
        log=logs / "recompute.json",
    )
    summary.update(
        {
            "fixture": {
                "nodes": 8,
                "contexts": [0],
                "epochs": FIXTURE_EPOCHS,
                "sample_epochs": FIXTURE_SAMPLE_EPOCHS,
                "signal": "all-node 12-month sine (10 + 5 sin(2*pi*t/12))",
                "device": "cpu",
            },
            "selection_validation_status": selection.get("validation_status"),
            "test_unlocked": selection.get("test_unlocked"),
            "claims_status": report.get("claims_status"),
            "claims_scope": report.get("scope"),
            "formal_conclusion_allowed": report.get("formal_conclusion_allowed"),
            "recompute_passed": bool(recompute.get("passed")),
            "recompute_cli": str(recompute_out),
        }
    )
    (grain_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def main(argv: Sequence[str]) -> int:
    args = list(argv)
    force = "--force" in args
    args = [a for a in args if a != "--force"]
    grains = [a for a in args if a in ab_protocol.GRAINS] or list(GRAIN_ORDER)
    for grain in grains:
        generate_grain(grain, force=force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
