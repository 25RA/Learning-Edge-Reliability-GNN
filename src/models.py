"""GNN models: GCN, GAT, and EdgeReliabilityGNN with comparable capacity."""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, MessagePassing


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class GCN(nn.Module):
    """Standard two-layer Graph Convolutional Network (Kipf & Welling, 2017)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels, add_self_loops=True, normalize=True)
        self.conv2 = GCNConv(hidden_channels, out_channels, add_self_loops=True, normalize=True)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GAT(nn.Module):
    """Standard two-layer Graph Attention Network (Velickovic et al., 2018)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        heads: int = 4,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        assert hidden_channels % heads == 0, "hidden_channels must be divisible by heads."
        head_dim = hidden_channels // heads
        self.conv1 = GATConv(
            in_channels,
            head_dim,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.conv2 = GATConv(
            hidden_channels,
            out_channels,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class EdgeReliabilityLayer(MessagePassing):
    """Message-passing layer that learns edge reliability scores r_ij in (0, 1).

    For each directed edge (j -> i):
        r_ij = sigmoid(MLP([u_i, u_j, |u_i - u_j|]))
    Aggregates neighbor messages with degree-normalized weights:
        m_i = sum_{j in N(i)} (r_ij / (sum_{k in N(i)} r_ik + eps)) * u_j
    Combines with a separate self-feature transformation and residual connection:
        h_i' = W_self(h_i) + m_i + h_i
    """

    def __init__(
        self,
        hidden_channels: int,
        edge_mlp_hidden: int = 32,
        dropout: float = 0.5,
        fixed_ones: bool = False,
    ) -> None:
        super().__init__(aggr="add")
        self.fixed_ones = fixed_ones
        self.lin_neigh = nn.Linear(hidden_channels, hidden_channels)
        self.lin_self = nn.Linear(hidden_channels, hidden_channels)
        if not fixed_ones:
            self.edge_mlp = nn.Sequential(
                nn.Linear(3 * hidden_channels, edge_mlp_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(edge_mlp_hidden, 1),
            )
        else:
            self.edge_mlp = None
        self.last_edge_weights: Optional[torch.Tensor] = None
        self.last_edge_logits: Optional[torch.Tensor] = None

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        u = self.lin_neigh(h)
        src, dst = edge_index[0], edge_index[1]

        if self.fixed_ones:
            r_ij = torch.ones(edge_index.size(1), device=h.device, dtype=h.dtype)
            self.last_edge_logits = None
        else:
            edge_feat = torch.cat([u[dst], u[src], torch.abs(u[dst] - u[src])], dim=-1)
            raw_logits = self.edge_mlp(edge_feat).squeeze(-1)
            self.last_edge_logits = raw_logits
            r_ij = torch.sigmoid(raw_logits)

        # Store detached reliability scores for post-hoc evaluation only
        self.last_edge_weights = r_ij.detach()

        # Degree-normalized weighted aggregation
        deg = torch.zeros(h.size(0), device=h.device, dtype=r_ij.dtype)
        deg.index_add_(0, dst, r_ij)
        norm_r = r_ij / (deg[dst] + 1e-8)

        m = self.propagate(edge_index, x=u, norm=norm_r)
        return self.lin_self(h) + m + h

    def message(self, x_j: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
        return norm.unsqueeze(-1) * x_j


class EdgeReliabilityGNN(nn.Module):
    """Two-layer edge-adaptive GNN with input projection, reliability layers, and linear head."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        edge_mlp_hidden: int = 32,
        dropout: float = 0.5,
        fixed_ones: bool = False,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.lin_in = nn.Linear(in_channels, hidden_channels)
        self.conv1 = EdgeReliabilityLayer(
            hidden_channels, edge_mlp_hidden, dropout=dropout, fixed_ones=fixed_ones
        )
        self.conv2 = EdgeReliabilityLayer(
            hidden_channels, edge_mlp_hidden, dropout=dropout, fixed_ones=fixed_ones
        )
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin_in(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv1(h, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, edge_index))
        return self.classifier(h)

    def get_last_edge_weights(self) -> List[torch.Tensor]:
        """Return detached per-layer edge reliability scores from the latest forward pass."""
        weights = []
        for layer in (self.conv1, self.conv2):
            if layer.last_edge_weights is not None:
                weights.append(layer.last_edge_weights)
        return weights

    def compute_balanced_decoy_loss(self, is_decoy_mask: torch.Tensor) -> torch.Tensor:
        """Compute balanced binary cross-entropy loss: observed=1, decoy=0."""
        obs_mask = ~is_decoy_mask
        layer_losses = []
        for layer in (self.conv1, self.conv2):
            logits = layer.last_edge_logits
            if logits is None:
                continue
            obs_logits = logits[obs_mask]
            decoy_logits = logits[is_decoy_mask]
            obs_loss = F.binary_cross_entropy_with_logits(
                obs_logits, torch.ones_like(obs_logits)
            )
            decoy_loss = F.binary_cross_entropy_with_logits(
                decoy_logits, torch.zeros_like(decoy_logits)
            )
            layer_losses.append(0.5 * (obs_loss + decoy_loss))
        return torch.stack(layer_losses).mean()


class FeatureMLP(nn.Module):
    """Node-feature-only MLP baseline (ignores graph structure)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.lin2(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h)


def build_model(
    model_name: str,
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    dropout: float,
    gat_heads: int = 4,
    edge_mlp_hidden: int = 32,
) -> nn.Module:
    """Factory function for all baseline, ablation, and edge-reliability models."""
    key = model_name.lower()
    if key == "gcn":
        return GCN(in_channels, hidden_channels, out_channels, dropout=dropout)
    if key == "gat":
        return GAT(in_channels, hidden_channels, out_channels, heads=gat_heads, dropout=dropout)
    if key in ("featuremlp", "mlp", "feature_mlp"):
        return FeatureMLP(in_channels, hidden_channels, out_channels, dropout=dropout)
    if key in ("fixedweightedgegnn", "fixed_weight_edge_gnn", "fixed_ones"):
        return EdgeReliabilityGNN(
            in_channels,
            hidden_channels,
            out_channels,
            edge_mlp_hidden=edge_mlp_hidden,
            dropout=dropout,
            fixed_ones=True,
        )
    if key in (
        "edge_reliability",
        "edgereliabilitygnn",
        "er-gnn",
        "decoyedgereliabilitygnn",
        "decoy_edge_reliability",
    ):
        return EdgeReliabilityGNN(
            in_channels,
            hidden_channels,
            out_channels,
            edge_mlp_hidden=edge_mlp_hidden,
            dropout=dropout,
            fixed_ones=False,
        )
    raise ValueError(f"Unknown model_name: {model_name}")
