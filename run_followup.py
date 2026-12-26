"""Follow-up experiment runner: DecoyEdgeReliabilityGNN, FeatureMLP, FixedWeightEdgeGNN, and Edge AUC.

Saves all outputs to results_v2/ without modifying results/.
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
import torch

from src.analysis import aggregate_results, plot_accuracy_vs_noise, plot_edge_auc_comparison
from src.config import ExperimentConfig
from src.data import inject_random_edges, load_and_verify_dataset
from src.train import train_and_evaluate_single, tune_hyperparameters_clean

FOLLOWUP_MODELS = [
    "GCN",
    "GAT",
    "FeatureMLP",
    "FixedWeightEdgeGNN",
    "EdgeReliabilityGNN",
    "DecoyEdgeReliabilityGNN",
]


def run_smoke_test(cfg: ExperimentConfig, device: torch.device) -> None:
    """Verify all 6 models, decoy training, and edge AUC on a 1-run smoke test."""
    print("=== Running Follow-up Smoke Test ===")
    for ds_name in ["Cora", "Texas"]:
        data, summary = load_and_verify_dataset(ds_name, root=cfg.data_root)
        noisy_ei, is_orig, _ = inject_random_edges(
            data.edge_index, data.num_nodes, noise_ratio=0.20, seed=cfg.noise_base_seed
        )
        for m in FOLLOWUP_MODELS:
            lam = 0.5 if m == "DecoyEdgeReliabilityGNN" else None
            res = train_and_evaluate_single(
                model_name=m,
                data=data,
                edge_index=noisy_ei,
                split_idx=0,
                seed=0,
                lr=0.01,
                weight_decay=5e-4,
                dropout=0.5,
                cfg=cfg,
                device=device,
                is_original_mask=is_orig,
                decoy_lambda=lam,
            )
            extra = ""
            if res.get("edge_auc") is not None:
                extra = (
                    f", r_orig={res['mean_r_orig']:.4f}, r_inj={res['mean_r_inj']:.4f}, "
                    f"edge_auc={res['edge_auc']:.4f}, cos_auc={res['cosine_edge_auc']:.4f}"
                )
            elif res.get("cosine_edge_auc") is not None:
                extra = f", cos_auc={res['cosine_edge_auc']:.4f}"
            print(
                f"  [{ds_name} | {m}] params={res['params']:,}, "
                f"val={res['val_acc']*100:.2f}%, test={res['test_acc']*100:.2f}%, "
                f"time={res['train_time_sec']:.2f}s{extra}"
            )
    print("=== Follow-up Smoke Test Passed ===")


def tune_decoy_lambda(
    data,
    clean_edge_index: torch.Tensor,
    split_seed_pairs,
    base_hp: dict,
    cfg: ExperimentConfig,
    device: torch.device,
) -> tuple:
    """Choose lambda from cfg.lambda_grid on clean validation accuracy only."""
    best_lam = None
    best_val = -1.0
    for lam in cfg.lambda_grid:
        vals = []
        for split_idx, seed in split_seed_pairs:
            res = train_and_evaluate_single(
                model_name="DecoyEdgeReliabilityGNN",
                data=data,
                edge_index=clean_edge_index,
                split_idx=split_idx,
                seed=seed,
                lr=base_hp["lr"],
                weight_decay=base_hp["weight_decay"],
                dropout=base_hp["dropout"],
                cfg=cfg,
                device=device,
                decoy_lambda=lam,
            )
            vals.append(res["val_acc"])
        mean_val = float(np.mean(vals))
        if mean_val > best_val:
            best_val = mean_val
            best_lam = lam
    return best_lam, best_val


def run_full_followup(cfg: ExperimentConfig, device: torch.device) -> None:
    """Run full follow-up experiments and save to results_v2/."""
    out_dir = cfg.followup_results_dir
    os.makedirs(out_dir, exist_ok=True)
    all_runs = []
    tuned_hps = {}

    datasets_spec = [
        ("Cora", [(0, seed) for seed in cfg.cora_seeds]),
        ("Texas", [(split_idx, split_idx) for split_idx in cfg.texas_splits]),
    ]

    for ds_name, split_seed_pairs in datasets_spec:
        data, summary = load_and_verify_dataset(ds_name, root=cfg.data_root)
        print(f"\n=== {ds_name} | homophily={summary['edge_homophily']:.4f} ===")
        tuned_hps[ds_name] = {}

        # Tune base models with identical 8-config budget on clean validation
        for m in ["GCN", "GAT", "FeatureMLP", "FixedWeightEdgeGNN", "EdgeReliabilityGNN"]:
            best_hp, best_val = tune_hyperparameters_clean(
                model_name=m,
                data=data,
                clean_edge_index=data.edge_index,
                split_seed_pairs=split_seed_pairs,
                cfg=cfg,
                device=device,
            )
            tuned_hps[ds_name][m] = {"best_hp": best_hp, "clean_val_acc": best_val}
            print(f"  Tuned {m}: {best_hp} (clean val_acc={best_val*100:.2f}%)")

        # For DecoyEdgeReliabilityGNN, reuse EdgeReliabilityGNN base HP and select lambda on validation
        er_hp = dict(tuned_hps[ds_name]["EdgeReliabilityGNN"]["best_hp"])
        best_lam, dec_val = tune_decoy_lambda(
            data, data.edge_index, split_seed_pairs, er_hp, cfg, device
        )
        er_hp["decoy_lambda"] = best_lam
        tuned_hps[ds_name]["DecoyEdgeReliabilityGNN"] = {
            "best_hp": er_hp,
            "clean_val_acc": dec_val,
        }
        print(f"  Tuned DecoyEdgeReliabilityGNN: {er_hp} (clean val_acc={dec_val*100:.2f}%)")

        # Evaluate all 6 models on identical 0%, 20%, 40% noisy graphs
        for noise_ratio in cfg.noise_levels:
            noise_pct = int(round(noise_ratio * 100))
            for run_idx, (split_idx, seed) in enumerate(split_seed_pairs):
                noise_seed = cfg.noise_base_seed + noise_pct * 100 + run_idx
                noisy_ei, is_orig, _ = inject_random_edges(
                    data.edge_index, data.num_nodes, noise_ratio=noise_ratio, seed=noise_seed
                )
                for m in FOLLOWUP_MODELS:
                    hp = tuned_hps[ds_name][m]["best_hp"]
                    res = train_and_evaluate_single(
                        model_name=m,
                        data=data,
                        edge_index=noisy_ei,
                        split_idx=split_idx,
                        seed=seed,
                        lr=hp["lr"],
                        weight_decay=hp["weight_decay"],
                        dropout=hp["dropout"],
                        cfg=cfg,
                        device=device,
                        is_original_mask=is_orig,
                        decoy_lambda=hp.get("decoy_lambda"),
                    )
                    all_runs.append(
                        {
                            "dataset": ds_name,
                            "model": m,
                            "noise_pct": noise_pct,
                            "split_idx": split_idx,
                            "seed": seed,
                            **res,
                        }
                    )

    raw_df = pd.DataFrame(all_runs)
    summary_df = aggregate_results(raw_df)

    raw_df.to_csv(os.path.join(out_dir, "raw_runs_v2.csv"), index=False)
    summary_df.to_csv(os.path.join(out_dir, "summary_table_v2.csv"), index=False)
    with open(os.path.join(out_dir, "tuned_hyperparameters_v2.json"), "w") as f:
        json.dump(tuned_hps, f, indent=2)

    plot_accuracy_vs_noise(
        summary_df,
        os.path.join(out_dir, "accuracy_vs_noise_v2.png"),
        models=FOLLOWUP_MODELS,
    )
    plot_edge_auc_comparison(
        raw_df,
        os.path.join(out_dir, "edge_auc_comparison.png"),
    )

    print("\n=== Follow-up Summary Table ===")
    print(summary_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    cfg = ExperimentConfig()

    if args.mode == "smoke":
        run_smoke_test(cfg, device)
    else:
        run_full_followup(cfg, device)


if __name__ == "__main__":
    main()
