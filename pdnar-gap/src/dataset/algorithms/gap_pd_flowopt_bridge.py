"""
Bridge: apply PDNAR's GAP primal-dual formalism (gap_pd.py) to the *real*
GAP instances produced by the "Optimization of flows" project
(flowopt.gap_vrp_solver / flowopt.core / flowopt.dataset), instead of the
synthetic random instances in gap_pd.generate_gap_instance.

The real problem has a 2D agent resource (daily km budget AND shift-hour
budget, flowopt.core.MAX_DAILY_KM_BY_TYPE / MAX_SHIFT_HOURS_BY_TYPE) where
gap_pd.GAPInstance only has one. Rather than dropping a constraint, this
module:
  * reuses flowopt's own real cost/resource/compatibility functions
    (_cost_ij, _resource_ij, _is_compatible) and its 2D knapsack DP
    (_knapsack_2d) so numbers here are exactly the same "тонна*км" costs
    and the same feasibility rules as the project's own GAP-Lagrangean
    solver -- not a re-derivation that could silently drift from it;
  * mirrors gap_pd.GAPStep / gap_pd.solve_gap_lagrangian_pd structurally
    (same subgradient loop, same trace format) so the same downstream
    NAR/GNN pipeline (gap_bipartite.py) applies, just with a 4-feature
    agent node (km_capacity, h_capacity, remaining_km, remaining_h)
    instead of gap_pd's 2-feature node.

Requires flowopt's `src/` on sys.path (pip install -e Optimization-of-flows,
or sys.path.insert(0, ".../Optimization-of-flows/src")).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from flowopt.dataset import RoutingDataset, Task
from flowopt import core
from flowopt.gap_vrp_solver import (
    _cost_ij,
    _resource_ij,
    _is_compatible,
    _knapsack_2d,
    MAX_DAILY_KM,
    MAX_SHIFT_HOURS,
)


# --------------------------------------------------------------------------- #
# Real GAP instance (2D resource): agents x tasks matrices built from the
# project's own real distance graph.
# --------------------------------------------------------------------------- #

@dataclass
class RealGAPInstance:
    n_agents: int
    n_tasks: int
    agent_ids: list[str]
    task_ids: list[str]
    cost: np.ndarray        # (n_agents, n_tasks) ton*km, inf if incompatible
    res_km: np.ndarray      # (n_agents, n_tasks) km if agent i alone serves task j
    res_h: np.ndarray       # (n_agents, n_tasks) hours, same
    km_cap: np.ndarray      # (n_agents,)
    h_cap: np.ndarray       # (n_agents,)
    compatible: np.ndarray  # (n_agents, n_tasks) bool


def build_real_gap_instance(
    dataset: RoutingDataset,
    graph,
    cache: dict,
    states: list[core.AgentState],
    tasks: list[Task],
) -> RealGAPInstance:
    m, n = len(states), len(tasks)
    cost = np.full((m, n), np.inf)
    res_km = np.full((m, n), np.inf)
    res_h = np.full((m, n), np.inf)
    compatible = np.zeros((m, n), dtype=bool)
    km_cap = np.array([MAX_DAILY_KM.get(s.vehicle_type, 130.0) for s in states])
    h_cap = np.array([MAX_SHIFT_HOURS.get(s.vehicle_type, 10.0) for s in states])

    for i, state in enumerate(states):
        for j, task in enumerate(tasks):
            if not _is_compatible(dataset, state, task):
                continue
            compatible[i, j] = True
            cost[i, j] = _cost_ij(task, state, graph, cache)
            km, h = _resource_ij(task, state, graph, cache)
            res_km[i, j] = km
            res_h[i, j] = h

    return RealGAPInstance(
        n_agents=m,
        n_tasks=n,
        agent_ids=[s.agent_id for s in states],
        task_ids=[t.task_id for t in tasks],
        cost=cost,
        res_km=res_km,
        res_h=res_h,
        km_cap=km_cap,
        h_cap=h_cap,
        compatible=compatible,
    )


# --------------------------------------------------------------------------- #
# Trace-recording primal-dual loop, structurally identical to
# gap_pd.solve_gap_lagrangian_pd (same GAPStep-shaped trace, same
# subgradient rule), but the per-agent subproblem is flowopt's own 2D
# knapsack (_knapsack_2d) over (km, hours) instead of gap_pd's 1D DP.
# --------------------------------------------------------------------------- #

@dataclass
class RealGAPStep:
    iteration: int
    mu: np.ndarray                  # (n_tasks,)
    x: np.ndarray                   # (n_agents, n_tasks) bool
    count: np.ndarray               # (n_tasks,)
    remaining_km: np.ndarray        # (n_agents,)
    remaining_h: np.ndarray         # (n_agents,)


def solve_real_gap_lagrangian_pd(
    instance: RealGAPInstance,
    max_iters: int = 60,
    step0: float = 1.0,
    record_trace: bool = True,
):
    m, n = instance.n_agents, instance.n_tasks
    mu = np.zeros(n)
    trace: list[RealGAPStep] = []
    x = np.zeros((m, n), dtype=bool)

    for t in range(max_iters):
        remaining_km = instance.km_cap.copy()
        remaining_h = instance.h_cap.copy()
        for i in range(m):
            free_j = np.where(
                instance.compatible[i]
                & np.isfinite(instance.cost[i])
                & np.isfinite(instance.res_km[i])
                & np.isfinite(instance.res_h[i])
            )[0]
            if len(free_j) == 0:
                continue
            adj = [instance.cost[i, j] - mu[j] for j in free_j]
            wts_km = [instance.res_km[i, j] for j in free_j]
            wts_h = [instance.res_h[i, j] for j in free_j]
            sel_idx, _val = _knapsack_2d(
                adj, wts_km, wts_h, instance.km_cap[i], instance.h_cap[i]
            )
            x[i] = False
            for k in sel_idx:
                j = free_j[k]
                x[i, j] = True
                remaining_km[i] -= instance.res_km[i, j]
                remaining_h[i] -= instance.res_h[i, j]

        count = x.sum(axis=0)

        if record_trace:
            trace.append(
                RealGAPStep(
                    iteration=t,
                    mu=mu.copy(),
                    x=x.copy(),
                    count=count.copy(),
                    remaining_km=remaining_km.copy(),
                    remaining_h=remaining_h.copy(),
                )
            )

        if np.all(count == 1):
            break

        step = step0 / np.sqrt(t + 1)
        mu = np.maximum(mu + step * (1 - count), 0.0)

    assignment, objective = _greedy_repair_2d(instance, x)
    return trace, assignment, objective


def _greedy_repair_2d(instance: RealGAPInstance, x: np.ndarray):
    """2D-capacity-aware analogue of gap_pd._greedy_repair."""
    m, n = instance.n_agents, instance.n_tasks
    remaining_km = instance.km_cap.copy()
    remaining_h = instance.h_cap.copy()
    assignment: dict[int, int] = {}

    def feasible(i, j):
        return (
            instance.compatible[i, j]
            and instance.res_km[i, j] <= remaining_km[i] + 1e-9
            and instance.res_h[i, j] <= remaining_h[i] + 1e-9
        )

    for j in range(n):
        agents_selecting = np.where(x[:, j])[0]
        if len(agents_selecting) == 0:
            continue
        for i in sorted(agents_selecting, key=lambda i: instance.cost[i, j]):
            if feasible(i, j):
                assignment[j] = i
                remaining_km[i] -= instance.res_km[i, j]
                remaining_h[i] -= instance.res_h[i, j]
                break

    for j in range(n):
        if j in assignment:
            continue
        candidates = [i for i in range(m) if feasible(i, j)]
        if not candidates:
            continue
        i_best = min(candidates, key=lambda i: instance.cost[i, j])
        assignment[j] = i_best
        remaining_km[i_best] -= instance.res_km[i_best, j]
        remaining_h[i_best] -= instance.res_h[i_best, j]

    objective = sum(instance.cost[i, j] for j, i in assignment.items())
    return assignment, objective


def regret2_repair_2d(instance: RealGAPInstance, x: np.ndarray):
    """2D-capacity-aware analogue of gap_pd.regret2_repair."""
    m, n = instance.n_agents, instance.n_tasks
    remaining_km = instance.km_cap.copy()
    remaining_h = instance.h_cap.copy()
    assignment: dict[int, int] = {}

    def feasible(i, j):
        return (
            instance.compatible[i, j]
            and instance.res_km[i, j] <= remaining_km[i] + 1e-9
            and instance.res_h[i, j] <= remaining_h[i] + 1e-9
        )

    for j in range(n):
        agents_selecting = np.where(x[:, j])[0]
        if len(agents_selecting) == 0:
            continue
        for i in sorted(agents_selecting, key=lambda i: instance.cost[i, j]):
            if feasible(i, j):
                assignment[j] = i
                remaining_km[i] -= instance.res_km[i, j]
                remaining_h[i] -= instance.res_h[i, j]
                break

    pending = [j for j in range(n) if j not in assignment]
    while pending:
        best_regret, best_j, best_i = -np.inf, None, None
        for j in pending:
            candidates = [(instance.cost[i, j], i) for i in range(m) if feasible(i, j)]
            if not candidates:
                continue
            candidates.sort()
            best_cost, best_agent = candidates[0]
            second_cost = candidates[1][0] if len(candidates) > 1 else best_cost
            regret = second_cost - best_cost
            if regret > best_regret:
                best_regret, best_j, best_i = regret, j, best_agent
        if best_j is None:
            break
        assignment[best_j] = best_i
        remaining_km[best_i] -= instance.res_km[best_i, best_j]
        remaining_h[best_i] -= instance.res_h[best_i, best_j]
        pending.remove(best_j)

    objective = sum(instance.cost[i, j] for j, i in assignment.items())
    return assignment, objective


# --------------------------------------------------------------------------- #
# NAR-style sample builder (input + trace + label), mirroring
# gap_dataset.build_gap_sample, for real flowopt sub-instances (used both
# for the single showcase instance and for building a small real training
# set by varying which agents are available).
# --------------------------------------------------------------------------- #

def build_real_gap_sample(
    dataset: RoutingDataset,
    graph,
    cache: dict,
    states: list[core.AgentState],
    tasks: list[Task],
    max_pd_iters: int = 60,
) -> dict:
    instance = build_real_gap_instance(dataset, graph, cache, states, tasks)
    trace, pd_assign, pd_obj = solve_real_gap_lagrangian_pd(instance, max_iters=max_pd_iters)
    r_assign, r_obj = regret2_repair_2d(instance, trace[-1].x)
    if r_obj <= pd_obj and len(r_assign) >= len(pd_assign):
        label_assignment, label_obj = r_assign, r_obj
    else:
        label_assignment, label_obj = pd_assign, pd_obj

    y = np.zeros((instance.n_agents, instance.n_tasks), dtype=bool)
    for j, i in label_assignment.items():
        y[i, j] = True

    trace_arrays = {
        "mu": np.stack([s.mu for s in trace]),
        "count": np.stack([s.count for s in trace]),
        "remaining_km": np.stack([s.remaining_km for s in trace]),
        "remaining_h": np.stack([s.remaining_h for s in trace]),
    }

    return {
        "n_agents": instance.n_agents,
        "n_tasks": instance.n_tasks,
        "agent_ids": instance.agent_ids,
        "task_ids": instance.task_ids,
        "cost": instance.cost,
        "res_km": instance.res_km,
        "res_h": instance.res_h,
        "km_cap": instance.km_cap,
        "h_cap": instance.h_cap,
        "compatible": instance.compatible,
        "trace": trace_arrays,
        "num_steps": len(trace),
        "y_assignment": y,
        "y_objective": float(label_obj),
        "pd_objective": pd_obj,
    }
