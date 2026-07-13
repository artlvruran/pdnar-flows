"""
PDNAR bipartite primal-dual graph + GNN skeleton for the transportation-flow
LP, mirroring src/model/gap_bipartite.py. Requires torch + torch_geometric
(see environment.yml); gracefully degrades (raises on first real use, not on
import) if they are missing, exactly like gap_bipartite.py.

------------------------------------------------------------------------
Design: mapping the flow LP onto PDNAR's element/set bipartite formalism
------------------------------------------------------------------------
  * DUAL nodes   = sinks j.   Carries v_j (dual of the relaxed capacity
                               constraint) and demand_j (how much supply is
                               currently routed to it) -- analogous to y_T
                               in the covering tasks / mu_j in GAP.
  * PRIMAL nodes = sources i. Carries supply M_i -- analogous to an
                               element's weight w_e in the covering tasks.
  * EDGES (i, j) = candidate shipments (transportation LP is a complete
    bipartite graph unless the caller prunes it). Edge features: cost d_ij,
    current reduced cost d_ij - v_j. The edge-level hidden state is what the
    decoder reads out to predict the (continuous, non-negative) flow x_ij --
    unlike GAP's boolean x_ij, here the decoder emits a *fraction* of each
    source's supply per edge (softmax over a source's outgoing edges), since
    a transportation LP's decision is "how to split M_i", not "which edge to
    pick".
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch_geometric.data import HeteroData
    from torch_geometric.nn import MessagePassing
    from torch_geometric.utils import softmax as pyg_softmax
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False
    torch = None
    nn = object  # type: ignore
    HeteroData = object  # type: ignore
    MessagePassing = object  # type: ignore


def _require_torch():
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "torch / torch_geometric are required for src.model.flow_bipartite "
            "but are not installed in this environment. Install them in the "
            "real pdnar conda env (see environment.yml) before using this "
            "module for training/inference."
        )


# --------------------------------------------------------------------------- #
# Graph construction: flow sample (numpy, from flow_dataset.py) -> HeteroData
# --------------------------------------------------------------------------- #

def flow_sample_to_hetero_data(sample: dict, step: int = 0):
    """Convert one sample from `build_flow_sample` into a PyG `HeteroData`
    bipartite graph. `step` selects which point of the trace to read v_j /
    demand_j from for the *input* dual-node features (0 = v initialized to
    zero, i.e. what the model sees before producing anything -- the
    "cold start" inference setting; -1 = converged classical-algorithm
    state, useful for hint-supervision experiments)."""
    _require_torch()

    n_sources, n_sinks = sample["n_sources"], sample["n_sinks"]
    trace = sample["trace"]
    v = trace["v"][step]
    demand = trace["demand"][step] if step is not None else np.zeros(n_sinks)

    data = HeteroData()
    data["source"].x = torch.tensor(sample["supply"].reshape(-1, 1), dtype=torch.float32)
    data["sink"].x = torch.tensor(
        np.stack([sample["capacity"], v, demand], axis=1), dtype=torch.float32
    )

    n, m = n_sources, n_sinks
    ii, jj = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    reduced_cost = sample["cost"][ii, jj] - v[jj]
    edge_attr = np.stack([sample["cost"][ii, jj], reduced_cost], axis=1)

    data["source", "ship", "sink"].edge_index = torch.tensor(np.stack([ii, jj]), dtype=torch.long)
    data["source", "ship", "sink"].edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
    data["sink", "rev_ship", "source"].edge_index = torch.tensor(np.stack([jj, ii]), dtype=torch.long)
    data["sink", "rev_ship", "source"].edge_attr = data["source", "ship", "sink"].edge_attr

    # Target: fraction of source i's supply sent to sink j under the exact
    # LP optimum (a valid probability distribution per source since
    # sum_j y_flow[i, j] == supply[i]).
    y_flow = sample["y_flow"]
    frac = np.divide(y_flow[ii, jj], sample["supply"][ii], out=np.zeros(len(ii)), where=sample["supply"][ii] > 0)
    data["source", "ship", "sink"].y_frac = torch.tensor(frac, dtype=torch.float32)
    return data


# --------------------------------------------------------------------------- #
# Encoder / Processor / Decoder, matching gap_bipartite.py's terminology
# --------------------------------------------------------------------------- #

if _TORCH_AVAILABLE:

    class FlowEncoder(nn.Module):
        def __init__(self, hidden_dim: int = 128):
            super().__init__()
            self.source_lin = nn.Linear(1, hidden_dim)
            self.sink_lin = nn.Linear(3, hidden_dim)
            self.edge_lin = nn.Linear(2, hidden_dim)

        def forward(self, data):
            h_source = self.source_lin(data["source"].x)
            h_sink = self.sink_lin(data["sink"].x)
            h_edge = self.edge_lin(data["source", "ship", "sink"].edge_attr)
            return h_source, h_sink, h_edge

    class _BipartiteConv(MessagePassing):
        def __init__(self, hidden_dim: int):
            super().__init__(aggr="add")
            self.msg_mlp = nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
            )
            self.upd_mlp = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
            )

        def forward(self, h_src, h_dst, edge_index, h_edge):
            out = self.propagate(edge_index, x=(h_src, h_dst), edge_attr=h_edge)
            return self.upd_mlp(torch.cat([h_dst, out], dim=-1))

        def message(self, x_j, x_i, edge_attr):
            return self.msg_mlp(torch.cat([x_j, x_i, edge_attr], dim=-1))

    class FlowProcessor(nn.Module):
        """One round = one iteration of `solve_flow_lagrangian_pd`: sinks
        recompute demand/duals, sources recompute their preferred sink."""

        def __init__(self, hidden_dim: int = 128):
            super().__init__()
            self.sink_to_source = _BipartiteConv(hidden_dim)
            self.source_to_sink = _BipartiteConv(hidden_dim)
            self.edge_update = nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)
            )

        def forward(self, h_source, h_sink, h_edge, edge_index):
            src_idx, sink_idx = edge_index
            h_source = self.sink_to_source(h_sink, h_source, torch.stack([sink_idx, src_idx]), h_edge)
            h_sink = self.source_to_sink(h_source, h_sink, torch.stack([src_idx, sink_idx]), h_edge)
            h_edge = self.edge_update(torch.cat([h_source[src_idx], h_sink[sink_idx], h_edge], dim=-1))
            return h_source, h_sink, h_edge

    class FlowDecoder(nn.Module):
        """Reads out (a) predicted sink potential v_j, and (b) a per-edge
        logit that is softmax-normalised *per source* (via `index`=source
        id) to produce a valid split of each source's supply -- the flow
        analogue of GAP's per-edge x_ij probability."""

        def __init__(self, hidden_dim: int = 128):
            super().__init__()
            self.v_head = nn.Linear(hidden_dim, 1)
            self.edge_head = nn.Linear(hidden_dim, 1)

        def forward(self, h_sink, h_edge, src_idx):
            v_pred = self.v_head(h_sink).squeeze(-1)
            logits = self.edge_head(h_edge).squeeze(-1)
            frac_pred = pyg_softmax(logits, src_idx)  # sums to 1 within each source's edges
            return v_pred, frac_pred

    class FlowPDNARModel(nn.Module):
        def __init__(self, hidden_dim: int = 128, n_steps: int = 10):
            super().__init__()
            self.encoder = FlowEncoder(hidden_dim)
            self.processor = FlowProcessor(hidden_dim)
            self.decoder = FlowDecoder(hidden_dim)
            self.n_steps = n_steps

        def forward(self, data):
            h_source, h_sink, h_edge = self.encoder(data)
            edge_index = data["source", "ship", "sink"].edge_index
            src_idx = edge_index[0]
            v_trace, frac_trace = [], []
            for _ in range(self.n_steps):
                h_source, h_sink, h_edge = self.processor(h_source, h_sink, h_edge, edge_index)
                v_pred, frac_pred = self.decoder(h_sink, h_edge, src_idx)
                v_trace.append(v_pred)
                frac_trace.append(frac_pred)
            return {
                "v_trace": torch.stack(v_trace),
                "frac_trace": torch.stack(frac_trace),
                "frac_final": frac_trace[-1],
            }

else:  # pragma: no cover
    FlowEncoder = FlowProcessor = FlowDecoder = FlowPDNARModel = None  # type: ignore


if __name__ == "__main__":
    if not _TORCH_AVAILABLE:
        print("torch/torch_geometric not installed here -- reference implementation only.")
    else:  # pragma: no cover
        import sys
        sys.path.insert(0, ".")
        from src.dataset.flow_dataset import build_flow_sample

        sample = build_flow_sample(n_sources=6, n_sinks=3, seed=0)
        data = flow_sample_to_hetero_data(sample, step=0)
        model = FlowPDNARModel(hidden_dim=32, n_steps=5)
        out = model(data)
        print({k: v.shape for k, v in out.items()})
