"""
Builds transportation-flow samples in the same NAR sample format as
gap_dataset.py: input instance + primal-dual execution trace {S^(t)} +
final output y = A(x). See flow_pd.py for the algorithm/model mapping.
"""

from __future__ import annotations

import numpy as np

from src.dataset.algorithms.flow_pd import (
    FlowInstance,
    generate_flow_instance,
    solve_flow_exact,
    solve_flow_lagrangian_pd,
    repair_to_feasible_flow,
)


def build_flow_sample(n_sources: int, n_sinks: int, seed: int, max_pd_iters: int = 60) -> dict:
    instance = generate_flow_instance(n_sources=n_sources, n_sinks=n_sinks, seed=seed)

    trace, best_sink, pd_obj_raw = solve_flow_lagrangian_pd(instance, max_iters=max_pd_iters)
    x_pd, pd_obj, feasible = repair_to_feasible_flow(instance, best_sink)

    x_exact, exact_obj, u, v = solve_flow_exact(instance)

    trace_arrays = {
        "v": np.stack([s.v for s in trace]),                # (T, n_sinks)
        "best_sink": np.stack([s.best_sink for s in trace]),  # (T, n_sources)
        "demand": np.stack([s.demand for s in trace]),        # (T, n_sinks)
        "overflow": np.stack([s.overflow for s in trace]),    # (T, n_sinks)
    }

    return {
        "n_sources": n_sources,
        "n_sinks": n_sinks,
        "seed": seed,
        # ---- input x -----------------------------------------------------
        "cost": instance.cost,
        "supply": instance.supply,
        "capacity": instance.capacity,
        # ---- algorithm trace {S^(t)}_{t=0}^{T} ----------------------------
        "trace": trace_arrays,
        "num_steps": len(trace),
        # ---- output y = A(x) (exact LP optimum, since transportation LP is
        # polynomial -- no small/large split needed, unlike GAP) -----------
        "y_flow": x_exact,                # (n_sources, n_sinks) float
        "y_objective": float(exact_obj),
        "pd_repair_flow": x_pd,
        "pd_repair_objective": float(pd_obj),
        "pd_repair_feasible": bool(feasible),
    }


def build_flow_dataset(n_instances: int, n_sources_range=(4, 10), n_sinks_range=(2, 5), seed0: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed0)
    dataset = []
    for k in range(n_instances):
        n_sources = int(rng.integers(n_sources_range[0], n_sources_range[1] + 1))
        n_sinks = int(rng.integers(n_sinks_range[0], n_sinks_range[1] + 1))
        dataset.append(build_flow_sample(n_sources, n_sinks, seed=seed0 + k))
    return dataset


if __name__ == "__main__":
    samples = build_flow_dataset(n_instances=5, seed0=42)
    for s in samples:
        print(
            f"n_sources={s['n_sources']:2d} n_sinks={s['n_sinks']:2d} "
            f"exact_obj={s['y_objective']:8.3f} pd_repair_obj={s['pd_repair_objective']:8.3f} "
            f"steps={s['num_steps']}"
        )
