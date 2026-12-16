"""T012 compute probe: stable TopK, identity/neighbor conv, one update, finiteness."""

from __future__ import annotations

import time
from typing import Any, Dict

from .. import model as ev_model
from .. import protocol as t008_protocol


def run_compute_probe(device: str) -> Dict[str, Any]:
    started = time.perf_counter()
    try:
        import torch

        ev_model.set_determinism(0, 1, str(device))
        n = 8
        cfg = t008_protocol.FitConfig(
            seed=0,
            learning_rate=0.01,
            epochs=500,
            device=str(device),
            graph_mode="real",
            diagnostic_epochs=(500,),
        )
        model = ev_model.build_model(n, cfg, add_self_loops=False)
        twin = ev_model.build_model(n, cfg, add_self_loops=True)
        twin.load_state_dict(model.state_dict())

        # Stable TopK: all-equal node scores arrive as a tied cutoff.  The layer's
        # actual _summarize must pick the first six canonical node indices.
        ones = torch.ones((n, 6), dtype=torch.float32, device=device)
        with torch.no_grad():
            summary = model.recurrent._summarize(ones)
            select = model.recurrent.pooling_layer.select
            score = select.act(
                (ones * select.weight).sum(dim=-1) / select.weight.norm(p=2, dim=-1)
            )
            expected = ones[torch.tensor(list(range(6)), device=device)] * score[:6, None]
            stable_topk = bool(torch.allclose(summary, expected, atol=1e-6, rtol=1e-5))

        indices = torch.arange(n, device=device, dtype=torch.long)
        loops = torch.stack([indices, indices], dim=0)
        edge_loops = loops
        edge_empty = torch.zeros((2, 0), dtype=torch.long, device=device)
        edge_neighbor = torch.cat(
            [loops, torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device=device)], dim=1
        )
        x = (
            torch.arange(2 * n * 6, dtype=torch.float32, device=device)
            .reshape(2, n, 6)
            / 20.0
            + 0.25
        )
        model.eval()
        with torch.no_grad():
            pred_loops, _ = model.forward_sequence(x, edge_loops)
            pred_empty_auto, _ = twin.forward_sequence(x, edge_empty)
            pred_neighbor, _ = model.forward_sequence(x, edge_neighbor)
            pred_loops_repeat, _ = model.forward_sequence(x, edge_loops)
        identity_ok = bool(
            torch.allclose(pred_loops, pred_empty_auto, atol=1e-5, rtol=1e-5)
        )
        neighbor_delta = float((pred_neighbor - pred_loops).abs().max().item())
        neighbor_ok = bool(neighbor_delta > 0.0)
        deterministic_ok = bool(torch.equal(pred_loops, pred_loops_repeat))
        finite_predictions = bool(torch.isfinite(pred_loops).all().item())

        # One backward/Adam update on the explicit-loop graph.
        model.train()
        optimizer = ev_model.build_optimizer(model, 0.01)
        optimizer.zero_grad(set_to_none=True)
        pred_train, _ = model.forward_sequence(x, edge_loops)
        loss = (pred_train ** 2).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        grad_norm = float(sum(float(g.norm().item()) ** 2 for g in grads) ** 0.5)
        grad_finite = bool(all(torch.isfinite(g).all().item() for g in grads))
        before = {name: t.detach().clone() for name, t in model.state_dict().items()}
        optimizer.step()
        changed = any(
            not torch.equal(before[name], value.detach())
            for name, value in model.state_dict().items()
        )
        finite_params = bool(
            all(torch.isfinite(p).all().item() for p in model.parameters())
        )
        initial_grad = model.recurrent.initial_weight.grad
        initial_grad_ok = bool(
            initial_grad is not None
            and torch.isfinite(initial_grad).all().item()
            and float(initial_grad.norm().item()) > 0.0
        )

        precision = {
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "num_threads": int(torch.get_num_threads()),
            "default_dtype": str(torch.get_default_dtype()),
            "matmul_allow_tf32": (
                bool(torch.backends.cuda.matmul.allow_tf32)
                if hasattr(torch.backends.cuda, "matmul")
                else None
            ),
            "cudnn_allow_tf32": (
                bool(torch.backends.cudnn.allow_tf32)
                if hasattr(torch.backends.cudnn, "allow_tf32")
                else None
            ),
            "amp_enabled": False,
        }
        checks = {
            "stable_topk": stable_topk,
            "identity_convolution": identity_ok,
            "known_neighbor_delta": neighbor_delta,
            "known_neighbor_changes_output": neighbor_ok,
            "deterministic_repeat": deterministic_ok,
            "finite_predictions": finite_predictions,
            "finite_gradients": grad_finite,
            "finite_parameters": finite_params,
            "initial_weight_gradient_reaches": initial_grad_ok,
            "one_backward_update_changes_parameters": bool(changed),
            "grad_norm": grad_norm,
        }
        passed = all(
            bool(v)
            for k, v in checks.items()
            if isinstance(v, bool) and k != "known_neighbor_changes_output"
        ) and neighbor_ok
        return {
            "status": "pass" if passed else "fail",
            "device": str(device),
            "checks": checks,
            "precision": precision,
            "elapsed_seconds": float(time.perf_counter() - started),
            "reason": None if passed else "compute probe failed",
        }
    except Exception as exc:  # pragma: no cover - depends on installed runtime
        return {
            "status": "fail",
            "device": str(device),
            "checks": {},
            "precision": {},
            "elapsed_seconds": float(time.perf_counter() - started),
            "reason": f"{type(exc).__name__}: {exc}",
        }
