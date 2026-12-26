"""Reproducible experiment configuration and seed utilities."""

from dataclasses import dataclass, field
import random
from typing import List, Tuple
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class ExperimentConfig:
    """Configuration for clean and noisy graph node classification experiments."""

    data_root: str = "data"
    results_dir: str = "results"
    followup_results_dir: str = "results_v2"
    hidden_dim: int = 64
    gat_heads: int = 4
    edge_mlp_hidden: int = 32
    max_epochs: int = 300
    patience: int = 50
    cora_seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    texas_splits: List[int] = field(default_factory=lambda: list(range(10)))
    noise_levels: List[float] = field(default_factory=lambda: [0.0, 0.20, 0.40])
    # Hyperparameter grid tuned strictly on clean validation accuracy
    lr_grid: List[float] = field(default_factory=lambda: [0.01, 0.005])
    wd_grid: List[float] = field(default_factory=lambda: [5e-4, 5e-3])
    dropout_grid: List[float] = field(default_factory=lambda: [0.5, 0.6])
    lambda_grid: List[float] = field(default_factory=lambda: [0.1, 0.5, 1.0])
    decoy_ratio: float = 0.20
    noise_base_seed: int = 10000
