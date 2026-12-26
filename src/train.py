"""Training, validation-only hyperparameter tuning, early stopping, and evaluation."""

import copy
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from .config import ExperimentConfig, set_seed
from .data import (
    build_undirected_edge_set,
    compute_cosine_edge_scores,
    compute_edge_auc,
    get_split_masks,
    sample_decoy_edges,
)
from .models import build_model, count_parameters


def train_and_evaluate_single(
    model_name: str,
    data: Data,
    edge_index: torch.Tensor,
    split_idx: int,
    seed: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    cfg: ExperimentConfig,
    device: torch.device,
    is_original_mask: Optional[torch.Tensor] = None,
    decoy_lambda: Optional[float] = None,
) -> Dict:
    """Train one model on a single (split, seed) and return test accuracy and edge diagnostics."""
    set_seed(seed)
    x = data.x.to(device)
    y = data.y.to(device)
    ei = edge_index.to(device)

    use_decoys = model_name.lower() in ("decoyedgereliabilitygnn", "decoy_edge_reliability")
    if use_decoys:
        assert decoy_lambda is not None, "decoy_lambda must be provided for DecoyEdgeReliabilityGNN."
        obs_pairs = build_undirected_edge_set(edge_index)
        decoy_rng = np.random.default_rng(seed + 50000)
        num_obs_dir = ei.size(1)

    train_mask, val_mask, test_mask = get_split_masks(data, split_idx)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    test_mask = test_mask.to(device)

    num_classes = int(y.max().item()) + 1
    model = build_model(
        model_name=model_name,
        in_channels=data.num_features,
        hidden_channels=cfg.hidden_dim,
        out_channels=num_classes,
        dropout=dropout,
        gat_heads=cfg.gat_heads,
        edge_mlp_hidden=cfg.edge_mlp_hidden,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(cfg.max_epochs):
        model.train()
        optimizer.zero_grad()
        if use_decoys:
            decoy_ei = sample_decoy_edges(
                edge_index,
                data.num_nodes,
                decoy_ratio=cfg.decoy_ratio,
                rng=decoy_rng,
                existing_pairs=obs_pairs,
            ).to(device)
            train_ei = torch.cat([ei, decoy_ei], dim=1)
            is_decoy_mask = torch.cat(
                [
                    torch.zeros(num_obs_dir, dtype=torch.bool, device=device),
                    torch.ones(decoy_ei.size(1), dtype=torch.bool, device=device),
                ]
            )
            out = model(x, train_ei)
            ce_loss = F.cross_entropy(out[train_mask], y[train_mask])
            edge_loss = model.compute_balanced_decoy_loss(is_decoy_mask)
            loss = ce_loss + decoy_lambda * edge_loss
        else:
            out = model(x, ei)
            loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x, ei)
            val_loss = float(F.cross_entropy(logits[val_mask], y[val_mask]).item())
            val_pred = logits[val_mask].argmax(dim=-1)
            val_acc = float((val_pred == y[val_mask]).float().mean().item())

        improved = (val_acc > best_val_acc) or (
            val_acc == best_val_acc and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits = model(x, ei)
        test_pred = logits[test_mask].argmax(dim=-1)
        test_acc = float((test_pred == y[test_mask]).float().mean().item())

        edge_stats = {}
        if is_original_mask is not None and (~is_original_mask).any():
            cos_scores = compute_cosine_edge_scores(x, ei)
            edge_stats["cosine_edge_auc"] = compute_edge_auc(is_original_mask, cos_scores)
        else:
            edge_stats["cosine_edge_auc"] = None

        if (
            hasattr(model, "get_last_edge_weights")
            and is_original_mask is not None
            and not getattr(model.conv1, "fixed_ones", False)
        ):
            weights_list = model.get_last_edge_weights()
            if weights_list:
                # Average across layers and also record layer-wise stats
                mask_dev = is_original_mask.to(device)
                avg_weights = torch.stack(weights_list, dim=0).mean(dim=0)
                orig_w = avg_weights[mask_dev]
                edge_stats["mean_r_orig"] = float(orig_w.mean().item())
                edge_stats["std_r_orig"] = float(orig_w.std(unbiased=False).item())
                if (~mask_dev).any():
                    inj_w = avg_weights[~mask_dev]
                    edge_stats["mean_r_inj"] = float(inj_w.mean().item())
                    edge_stats["std_r_inj"] = float(inj_w.std(unbiased=False).item())
                    edge_stats["r_diff"] = edge_stats["mean_r_orig"] - edge_stats["mean_r_inj"]
                    edge_stats["edge_auc"] = compute_edge_auc(is_original_mask, avg_weights)
                else:
                    edge_stats["mean_r_inj"] = None
                    edge_stats["std_r_inj"] = None
                    edge_stats["r_diff"] = None
                    edge_stats["edge_auc"] = None

                for idx, w in enumerate(weights_list, start=1):
                    edge_stats[f"l{idx}_mean_r_orig"] = float(w[mask_dev].mean().item())
                    if (~mask_dev).any():
                        edge_stats[f"l{idx}_mean_r_inj"] = float(w[~mask_dev].mean().item())

    return {
        "val_acc": best_val_acc,
        "test_acc": test_acc,
        "params": count_parameters(model),
        "train_time_sec": train_time,
        **edge_stats,
    }


def tune_hyperparameters_clean(
    model_name: str,
    data: Data,
    clean_edge_index: torch.Tensor,
    split_seed_pairs: List[Tuple[int, int]],
    cfg: ExperimentConfig,
    device: torch.device,
) -> Tuple[Dict, float]:
    """Tune (lr, weight_decay, dropout[, decoy_lambda]) using clean-graph validation accuracy only."""
    best_hp = None
    best_mean_val = -1.0
    use_decoys = model_name.lower() in ("decoyedgereliabilitygnn", "decoy_edge_reliability")
    lambda_candidates = cfg.lambda_grid if use_decoys else [None]

    for lr in cfg.lr_grid:
        for wd in cfg.wd_grid:
            for dropout in cfg.dropout_grid:
                for lam in lambda_candidates:
                    val_accs = []
                    for split_idx, seed in split_seed_pairs:
                        res = train_and_evaluate_single(
                            model_name=model_name,
                            data=data,
                            edge_index=clean_edge_index,
                            split_idx=split_idx,
                            seed=seed,
                            lr=lr,
                            weight_decay=wd,
                            dropout=dropout,
                            cfg=cfg,
                            device=device,
                            decoy_lambda=lam,
                        )
                        val_accs.append(res["val_acc"])
                    mean_val = float(np.mean(val_accs))
                    if mean_val > best_mean_val:
                        best_mean_val = mean_val
                        best_hp = {"lr": lr, "weight_decay": wd, "dropout": dropout}
                        if lam is not None:
                            best_hp["decoy_lambda"] = lam

    return best_hp, best_mean_val
