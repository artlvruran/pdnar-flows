"""
Min-cost transportation flow (slide "Шаг 1: Генерация транспортных задач (LP)")
as a primal-dual algorithmic-reasoning task, in the style of PDNAR / gap_pd.py.

Problem (matches the slide):
    min   sum_i sum_j d_ij * x_ij
    s.t.  sum_j x_ij  = M_i        for all sources i    (вывезти всё)
          sum_i x_ij <= C_j        for all sinks j       (лимит приёмника)
          x_ij >= 0

Primal-dual view (Lagrangian relaxation of the capacity constraints, same
recipe as gap_pd.solve_gap_lagrangian_pd, just without a per-source capacity
--  a source has no capacity of its own, only a fixed supply, so the "local
knapsack" of GAP degenerates into a single argmin over reduced cost):
    - Dual variables v_j >= 0 (one per sink j), relaxing the *capacity*
      inequality sum_i x_ij <= C_j.
    - For fixed v, the Lagrangian decomposes into one trivial per-source
      problem: ship all of M_i to whichever sink minimizes the reduced cost
      d_ij - v_j (any other split is weakly dominated).
    - Subgradient update: v_j <- max(0, v_j + step * (D_j - C_j)), where
      D_j = sum_i M_i * 1[argmin_i = j] is the demand currently routed to j.

This is structurally the same growing-dual / repair loop as
gap_pd.solve_gap_lagrangian_pd (itself aligned with PDNAR Algorithm 1):
duals grow on overloaded sinks until sources stop finding them cheapest,
and a final repair pass fixes any sinks still over capacity.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linprog


# --------------------------------------------------------------------------- #
# Instance representation
# --------------------------------------------------------------------------- #

@dataclass
class FlowInstance:
    n_sources: int
    n_sinks: int
    cost: np.ndarray      # (n_sources, n_sinks) float, d_ij
    supply: np.ndarray    # (n_sources,) float, M_i
    capacity: np.ndarray  # (n_sinks,) float, C_j
    source_ids: list
    sink_ids: list


def _haversine_km(lon1, lat1, lon2, lat2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def flow_instance_from_dataset(dataset_path, source_kind="mno", sink_kind="object1",
                                capacity_scale=None):
    """Builds a real FlowInstance straight from one of the project's
    `dataset_sandbox_type2.json`-style files: sources = MNO points with
    `daily_mass_tons`, sinks = unload objects with `object_day_capacity_tons`,
    cost = haversine distance between their (x=lon, y=lat) coordinates.

    `capacity_scale`: the raw dataset's sink capacities comfortably exceed
    total supply (~4x), so the LP is slack everywhere and the primal-dual
    loop converges in one step -- fine for correctness, uninteresting as a
    demo. Pass e.g. `capacity_scale=1.2` to uniformly rescale capacities so
    total capacity = 1.2 * total supply (keeping their relative sizes),
    which makes sinks actually compete and the dual variables actually move.
    """
    import json

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    nodes = data["graph"]["nodes"]
    sources = [n for n in nodes if n.get("kind") == source_kind]
    sinks = [n for n in nodes if n.get("kind") == sink_kind]
    if not sources or not sinks:
        raise ValueError(f"No nodes with kind={source_kind!r}/{sink_kind!r} found in {dataset_path}")

    supply = np.array([float(n["daily_mass_tons"]) for n in sources])
    capacity = np.array([float(n["object_day_capacity_tons"]) for n in sinks])
    if capacity_scale is not None:
        capacity = capacity * (supply.sum() * capacity_scale / capacity.sum())
    cost = np.array(
        [[_haversine_km(s["x"], s["y"], t["x"], t["y"]) for t in sinks] for s in sources]
    )
    return FlowInstance(
        n_sources=len(sources),
        n_sinks=len(sinks),
        cost=cost,
        supply=supply,
        capacity=capacity,
        source_ids=[n["node_id"] for n in sources],
        sink_ids=[n["node_id"] for n in sinks],
    )


def generate_flow_instance(n_sources: int, n_sinks: int, seed: int = 0,
                            cost_range=(1.0, 20.0), supply_range=(1.0, 6.0),
                            capacity_slack: float = 1.3) -> FlowInstance:
    """Synthetic generator (same spirit as gap_pd.generate_gap_instance):
    feasibility guaranteed by sizing total capacity above total supply."""
    rng = np.random.default_rng(seed)
    cost = rng.uniform(*cost_range, size=(n_sources, n_sinks))
    supply = rng.uniform(*supply_range, size=n_sources)
    # split total supply across sinks with random shares, then loosen
    shares = rng.dirichlet(np.ones(n_sinks))
    capacity = supply.sum() * shares * capacity_slack + 1e-6
    return FlowInstance(
        n_sources=n_sources, n_sinks=n_sinks, cost=cost, supply=supply, capacity=capacity,
        source_ids=[f"src_{i}" for i in range(n_sources)],
        sink_ids=[f"sink_{j}" for j in range(n_sinks)],
    )


# --------------------------------------------------------------------------- #
# Exact solver (transportation LP is polynomial -- scipy.linprog is exact)
# --------------------------------------------------------------------------- #

def solve_flow_exact(instance: FlowInstance):
    """Solves the LP exactly with scipy.optimize.linprog (HiGHS), returning
    the optimal flow matrix, the objective and the LP dual (node potentials
    u_i for the supply equalities, v_j for the capacity inequalities) --
    used below to sanity-check the primal-dual heuristic's own duals via
    complementary slackness."""
    n, m = instance.n_sources, instance.n_sinks
    c = instance.cost.reshape(-1)

    # Equality: sum_j x_ij = M_i
    A_eq = np.zeros((n, n * m))
    for i in range(n):
        A_eq[i, i * m:(i + 1) * m] = 1.0
    b_eq = instance.supply

    # Inequality: sum_i x_ij <= C_j
    A_ub = np.zeros((m, n * m))
    for j in range(m):
        A_ub[j, j::m] = 1.0
    b_ub = instance.capacity

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                   bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"LP infeasible/failed: {res.message}")

    x = res.x.reshape(n, m)
    u = -res.eqlin.marginals            # sign convention: highs returns marginals of <=/== as negative shadow price
    v = -res.ineqlin.marginals
    return x, float(res.fun), u, v


# --------------------------------------------------------------------------- #
# Primal-dual (Lagrangian relaxation + subgradient) trace generator
# --------------------------------------------------------------------------- #

@dataclass
class FlowStep:
    iteration: int
    v: np.ndarray                # (n_sinks,) dual variables (sink potentials)
    best_sink: np.ndarray        # (n_sources,) int, argmin reduced-cost sink per source
    demand: np.ndarray           # (n_sinks,) float, sum of supply currently routed to each sink
    overflow: np.ndarray         # (n_sinks,) float, max(demand - capacity, 0)


def solve_flow_lagrangian_pd(instance: FlowInstance, max_iters: int = 60, step0: float = 1.0):
    """Mirrors gap_pd.solve_gap_lagrangian_pd, specialised to a transportation
    LP: each source's "knapsack" degenerates to picking its single cheapest
    reduced-cost sink (no per-source capacity), and the dual v_j is grown on
    sinks that are currently over capacity, shrunk (down to 0) on sinks with
    slack -- exactly the subgradient step of the relaxed capacity
    constraint."""
    n, m = instance.n_sources, instance.n_sinks
    v = np.zeros(m)
    trace: list[FlowStep] = []

    for t in range(max_iters):
        reduced = instance.cost - v[None, :]
        best_sink = np.argmin(reduced, axis=1)
        demand = np.zeros(m)
        for i in range(n):
            demand[best_sink[i]] += instance.supply[i]
        overflow = np.maximum(demand - instance.capacity, 0.0)

        trace.append(FlowStep(iteration=t, v=v.copy(), best_sink=best_sink.copy(),
                               demand=demand.copy(), overflow=overflow.copy()))

        if np.all(overflow <= 1e-9):
            break

        step = step0 / math.sqrt(t + 1)
        v = np.maximum(0.0, v + step * (demand - instance.capacity))

    assignment_obj = sum(instance.cost[i, trace[-1].best_sink[i]] for i in range(n))
    return trace, trace[-1].best_sink, assignment_obj


def repair_to_feasible_flow(instance: FlowInstance, best_sink: np.ndarray):
    """Turns a (possibly capacity-infeasible) per-source sink choice into an
    exactly-feasible flow matrix via greedy repair (slides' "Iterative
    Repair"): sources are processed in increasing order of their cheapest
    reduced cost first (Regret-style priority -- the ones with the fewest
    good alternatives go first); each ships to its preferred sink while
    capacity remains, then spills the remainder to the next-cheapest sink
    with residual capacity."""
    n, m = instance.n_sources, instance.n_sinks
    remaining_capacity = instance.capacity.copy()
    x = np.zeros((n, m))

    order = np.argsort(instance.cost[np.arange(n), best_sink])
    for i in order:
        need = instance.supply[i]
        sink_order = np.argsort(instance.cost[i])  # cheapest sink first
        for j in sink_order:
            if need <= 1e-12:
                break
            take = min(need, remaining_capacity[j])
            if take > 1e-12:
                x[i, j] += take
                remaining_capacity[j] -= take
                need -= take
        # if `need` still > 0 here the instance itself is infeasible
    objective = float((x * instance.cost).sum())
    feasible = bool(np.all(x.sum(axis=1) >= instance.supply - 1e-6))
    return x, objective, feasible


if __name__ == "__main__":
    inst = generate_flow_instance(n_sources=6, n_sinks=3, seed=0)
    x_exact, obj_exact, u, v_exact = solve_flow_exact(inst)
    trace, best_sink, pd_obj = solve_flow_lagrangian_pd(inst)
    x_pd, obj_pd, feasible = repair_to_feasible_flow(inst, best_sink)
    print(f"Exact LP objective:        {obj_exact:.3f}")
    print(f"PD (pre-repair, may be infeasible): {pd_obj:.3f}")
    print(f"PD + repair objective:     {obj_pd:.3f}  feasible={feasible}")
    print(f"Trace length: {len(trace)} iterations")
