"""Dataset loading, split verification, homophily calculation, and edge noise injection."""

from typing import Dict, Optional, Set, Tuple
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid, WebKB
from torch_geometric.utils import (
    coalesce,
    contains_self_loops,
    is_undirected,
    remove_self_loops,
    to_undirected,
)


def load_and_verify_dataset(name: str, root: str = "data") -> Tuple[Data, Dict]:
    """Load Cora or Texas, canonicalize to a clean undirected simple graph, and verify splits.

    Canonicalization removes self-loops, converts to undirected, and coalesces duplicates.
    Returns (data, summary_dict).
    """
    key = name.lower()
    if key == "cora":
        dataset = Planetoid(root=f"{root}/Planetoid", name="Cora")
    elif key == "texas":
        dataset = WebKB(root=f"{root}/WebKB", name="Texas")
    else:
        raise ValueError(f"Unsupported dataset: {name}. Choose 'Cora' or 'Texas'.")

    data = dataset[0].clone()
    raw_edges = data.edge_index.size(1)

    # Canonicalize: remove self-loops, make undirected, deduplicate
    edge_index, _ = remove_self_loops(data.edge_index)
    edge_index = to_undirected(edge_index, num_nodes=data.num_nodes)
    edge_index = coalesce(edge_index, num_nodes=data.num_nodes)
    data.edge_index = edge_index

    # Integrity checks
    assert not contains_self_loops(data.edge_index), "Self-loops remain after cleaning."
    assert is_undirected(data.edge_index, num_nodes=data.num_nodes), "Graph is not undirected."
    assert data.edge_index.size(1) == coalesce(data.edge_index, num_nodes=data.num_nodes).size(1)

    # Verify split masks are disjoint
    num_splits = 1 if data.train_mask.dim() == 1 else data.train_mask.size(1)
    split_sizes = []
    for s in range(num_splits):
        tr, va, te = get_split_masks(data, s)
        assert not (tr & va).any(), f"Split {s}: train and val overlap."
        assert not (tr & te).any(), f"Split {s}: train and test overlap."
        assert not (va & te).any(), f"Split {s}: val and test overlap."
        split_sizes.append((int(tr.sum()), int(va.sum()), int(te.sum())))

    homophily = compute_edge_homophily(data.edge_index, data.y)

    summary = {
        "name": name,
        "num_nodes": int(data.num_nodes),
        "num_features": int(data.num_features),
        "num_classes": int(dataset.num_classes),
        "raw_directed_edges": int(raw_edges),
        "clean_directed_edges": int(data.edge_index.size(1)),
        "clean_undirected_edges": int(data.edge_index.size(1) // 2),
        "edge_homophily": float(homophily),
        "num_splits": int(num_splits),
        "split_sizes_sample": split_sizes[0],
    }
    return data, summary


def get_split_masks(data: Data, split_idx: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return boolean (train_mask, val_mask, test_mask) for the given split index."""
    if data.train_mask.dim() == 1:
        return data.train_mask, data.val_mask, data.test_mask
    return (
        data.train_mask[:, split_idx],
        data.val_mask[:, split_idx],
        data.test_mask[:, split_idx],
    )


def compute_edge_homophily(edge_index: torch.Tensor, y: torch.Tensor) -> float:
    """Compute fraction of edges connecting same-class nodes."""
    src, dst = edge_index[0], edge_index[1]
    return float((y[src] == y[dst]).float().mean().item())


def inject_random_edges(
    clean_edge_index: torch.Tensor,
    num_nodes: int,
    noise_ratio: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Inject random undirected edges without self-loops or duplicates.

    noise_ratio p adds round(p * |E_orig_undir|) new undirected edges,
    represented symmetrically as both (u, v) and (v, u).

    Returns:
        noisy_edge_index: [2, E_total] tensor (never exposes origin labels to models)
        is_original_mask: [E_total] boolean tensor for evaluation bookkeeping only
        stats: dictionary of exact edge counts
    """
    assert noise_ratio >= 0.0, "noise_ratio must be non-negative."
    orig_dir_count = clean_edge_index.size(1)
    assert orig_dir_count % 2 == 0, "Expected undirected canonical edge_index."
    orig_undir_count = orig_dir_count // 2

    if noise_ratio == 0.0:
        is_original_mask = torch.ones(orig_dir_count, dtype=torch.bool)
        stats = {
            "noise_ratio": 0.0,
            "orig_undir": orig_undir_count,
            "inj_undir": 0,
            "total_undir": orig_undir_count,
            "actual_ratio": 0.0,
        }
        return clean_edge_index.clone(), is_original_mask, stats

    # Build set of existing canonical undirected pairs (u < v)
    src = clean_edge_index[0].cpu().numpy()
    dst = clean_edge_index[1].cpu().numpy()
    existing_pairs = set()
    for u, v in zip(src, dst):
        if u < v:
            existing_pairs.add((int(u), int(v)))

    num_to_inject = int(round(noise_ratio * orig_undir_count))
    max_possible = (num_nodes * (num_nodes - 1)) // 2 - len(existing_pairs)
    if num_to_inject > max_possible:
        raise ValueError(f"Cannot inject {num_to_inject} edges; only {max_possible} available.")

    rng = np.random.default_rng(seed)
    injected_pairs = []
    injected_set = set()
    while len(injected_pairs) < num_to_inject:
        # Batch sample candidate pairs for speed
        needed = num_to_inject - len(injected_pairs)
        batch_size = max(needed * 2, 256)
        u_cand = rng.integers(0, num_nodes, size=batch_size)
        v_cand = rng.integers(0, num_nodes, size=batch_size)
        for u, v in zip(u_cand, v_cand):
            u, v = int(u), int(v)
            if u == v:
                continue
            pair = (u, v) if u < v else (v, u)
            if pair not in existing_pairs and pair not in injected_set:
                injected_set.add(pair)
                injected_pairs.append(pair)
                if len(injected_pairs) == num_to_inject:
                    break

    inj_u = [p[0] for p in injected_pairs] + [p[1] for p in injected_pairs]
    inj_v = [p[1] for p in injected_pairs] + [p[0] for p in injected_pairs]
    inj_edge_index = torch.tensor([inj_u, inj_v], dtype=torch.long)

    noisy_edge_index = torch.cat([clean_edge_index.cpu(), inj_edge_index], dim=1)
    is_original_mask = torch.cat(
        [
            torch.ones(orig_dir_count, dtype=torch.bool),
            torch.zeros(inj_edge_index.size(1), dtype=torch.bool),
        ]
    )

    # Verify no self-loops and no duplicates
    assert not contains_self_loops(noisy_edge_index), "Injected graph contains self-loops."
    assert noisy_edge_index.size(1) == coalesce(noisy_edge_index, num_nodes=num_nodes).size(1), (
        "Injected graph contains duplicate edges."
    )

    stats = {
        "noise_ratio": float(noise_ratio),
        "orig_undir": orig_undir_count,
        "inj_undir": num_to_inject,
        "total_undir": orig_undir_count + num_to_inject,
        "actual_ratio": float(num_to_inject / orig_undir_count),
    }
    return noisy_edge_index, is_original_mask, stats


def build_undirected_edge_set(edge_index: torch.Tensor) -> Set[Tuple[int, int]]:
    """Return canonical set of undirected pairs (u < v) from an edge_index."""
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    pairs: Set[Tuple[int, int]] = set()
    for u, v in zip(src, dst):
        u_i, v_i = int(u), int(v)
        if u_i < v_i:
            pairs.add((u_i, v_i))
        elif v_i < u_i:
            pairs.add((v_i, u_i))
    return pairs


def sample_decoy_edges(
    obs_edge_index: torch.Tensor,
    num_nodes: int,
    decoy_ratio: float = 0.20,
    rng: Optional[np.random.Generator] = None,
    existing_pairs: Optional[Set[Tuple[int, int]]] = None,
) -> torch.Tensor:
    """Sample temporary undirected decoy edges not present in the observed graph."""
    if existing_pairs is None:
        existing_pairs = build_undirected_edge_set(obs_edge_index)
    if rng is None:
        rng = np.random.default_rng()

    obs_undir = obs_edge_index.size(1) // 2
    num_decoys = int(round(decoy_ratio * obs_undir))
    max_possible = (num_nodes * (num_nodes - 1)) // 2 - len(existing_pairs)
    num_decoys = min(num_decoys, max_possible)
    if num_decoys <= 0:
        return torch.empty((2, 0), dtype=torch.long)

    decoy_pairs = []
    decoy_set: Set[Tuple[int, int]] = set()
    while len(decoy_pairs) < num_decoys:
        needed = num_decoys - len(decoy_pairs)
        batch_size = max(needed * 2, 128)
        u_cand = rng.integers(0, num_nodes, size=batch_size)
        v_cand = rng.integers(0, num_nodes, size=batch_size)
        for u, v in zip(u_cand, v_cand):
            u_i, v_i = int(u), int(v)
            if u_i == v_i:
                continue
            pair = (u_i, v_i) if u_i < v_i else (v_i, u_i)
            if pair not in existing_pairs and pair not in decoy_set:
                decoy_set.add(pair)
                decoy_pairs.append(pair)
                if len(decoy_pairs) == num_decoys:
                    break

    dec_u = [p[0] for p in decoy_pairs] + [p[1] for p in decoy_pairs]
    dec_v = [p[1] for p in decoy_pairs] + [p[0] for p in decoy_pairs]
    return torch.tensor([dec_u, dec_v], dtype=torch.long)


def compute_cosine_edge_scores(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Compute feature cosine similarity cos(x_u, x_v) for every directed edge."""
    x_norm = torch.nn.functional.normalize(x, p=2, dim=-1)
    src, dst = edge_index[0], edge_index[1]
    return (x_norm[src] * x_norm[dst]).sum(dim=-1)


def compute_edge_auc(
    is_original_mask: torch.Tensor, scores: torch.Tensor
) -> Optional[float]:
    """Compute ROC-AUC for distinguishing original (1) from injected (0) edges."""
    y_true = is_original_mask.cpu().numpy().astype(int)
    if y_true.min() == y_true.max():
        return None
    y_score = scores.detach().cpu().numpy()
    return float(roc_auc_score(y_true, y_score))
