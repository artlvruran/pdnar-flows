"""
2D-resource variant of gap_bipartite.py's Encoder/Processor/Decoder, for
real flowopt GAP instances (RealGAPInstance / RealGAPStep from
gap_pd_flowopt_bridge.py) where each agent carries TWO capacities
(daily km, shift hours) instead of gap_pd's single scalar capacity.

Only the Encoder changes (agent/edge feature width); GAPProcessor and
GAPDecoder from gap_bipartite.py are reused unchanged -- the bipartite
message-passing core doesn't care about the raw feature width, only the
shared hidden_dim after encoding.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch_geometric.data import HeteroData
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False
    torch = None
    nn = object  # type: ignore
    HeteroData = object  # type: ignore

from src.model.gap_bipartite import _require_torch

if _TORCH_AVAILABLE:
    from src.model.gap_bipartite import GAPProcessor, GAPDecoder


def real_gap_sample_to_hetero_data(sample: dict, step: int = 0):
    """Convert one real-flowopt GAP sample (see build_real_gap_sample in
    the demo notebook) into a PyG HeteroData bipartite graph, mirroring
    gap_bipartite.gap_sample_to_hetero_data but with 2D agent capacity.
    `step` indexes into `sample["trace"]` (0 = initial state, -1 = last)."""
    _require_torch()

    n_agents, n_tasks = sample["n_agents"], sample["n_tasks"]
    compat = sample["compatible"]
    ii, jj = np.nonzero(compat)

    trace = sample["trace"]
    mu = trace["mu"][step]
    remaining_km = trace["remaining_km"][step]
    remaining_h = trace["remaining_h"][step]
    count = trace["count"][step]

    data = HeteroData()
    data["agent"].x = torch.tensor(
        np.stack([sample["km_cap"], sample["h_cap"], remaining_km, remaining_h], axis=1),
        dtype=torch.float32,
    )
    data["task"].x = torch.tensor(np.stack([mu, count], axis=1), dtype=torch.float32)

    reduced_cost = sample["cost"][ii, jj] - mu[jj]
    edge_attr = np.stack(
        [sample["cost"][ii, jj], sample["res_km"][ii, jj], sample["res_h"][ii, jj], reduced_cost],
        axis=1,
    )
    data["agent", "candidate", "task"].edge_index = torch.tensor(np.stack([ii, jj]), dtype=torch.long)
    data["agent", "candidate", "task"].edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
    data["task", "rev_candidate", "agent"].edge_index = torch.tensor(np.stack([jj, ii]), dtype=torch.long)
    data["task", "rev_candidate", "agent"].edge_attr = data["agent", "candidate", "task"].edge_attr

    data["agent", "candidate", "task"].y_final = torch.tensor(
        sample["y_assignment"][ii, jj], dtype=torch.float32
    )
    return data


if _TORCH_AVAILABLE:

    class GAPEncoder2D(nn.Module):
        def __init__(self, hidden_dim: int = 64):
            super().__init__()
            self.agent_lin = nn.Linear(4, hidden_dim)
            self.task_lin = nn.Linear(2, hidden_dim)
            self.edge_lin = nn.Linear(4, hidden_dim)

        def forward(self, data):
            h_agent = self.agent_lin(data["agent"].x)
            h_task = self.task_lin(data["task"].x)
            h_edge = self.edge_lin(data["agent", "candidate", "task"].edge_attr)
            return h_agent, h_task, h_edge

    class GAPPDNARModel2D(nn.Module):
        """Same Encoder->Processor->Decoder skeleton as GAPPDNARModel, with
        a 2D-resource-aware encoder for real flowopt agents."""

        def __init__(self, hidden_dim: int = 64, n_steps: int = 8):
            super().__init__()
            self.encoder = GAPEncoder2D(hidden_dim)
            self.processor = GAPProcessor(hidden_dim)
            self.decoder = GAPDecoder(hidden_dim)
            self.n_steps = n_steps

        def forward(self, data):
            h_agent, h_task, h_edge = self.encoder(data)
            edge_index = data["agent", "candidate", "task"].edge_index
            mu_trace, x_trace = [], []
            for _ in range(self.n_steps):
                h_agent, h_task, h_edge = self.processor(h_agent, h_task, h_edge, edge_index)
                mu_pred, x_logits = self.decoder(h_task, h_edge)
                mu_trace.append(mu_pred)
                x_trace.append(x_logits)
            return {
                "mu_trace": torch.stack(mu_trace),
                "x_logit_trace": torch.stack(x_trace),
                "x_logits_final": x_trace[-1],
            }

else:  # pragma: no cover
    GAPEncoder2D = GAPPDNARModel2D = None  # type: ignore
