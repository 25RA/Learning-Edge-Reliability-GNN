"""Result aggregation, summary tables, and visualization plots."""

import os
from typing import List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def aggregate_results(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-run results into mean/std summary per (dataset, model, noise_pct)."""
    rows = []
    for (dataset, model, noise_pct), grp in raw_df.groupby(
        ["dataset", "model", "noise_pct"], sort=False
    ):
        row = {
            "dataset": dataset,
            "model": model,
            "noise_pct": int(noise_pct),
            "n_runs": len(grp),
            "test_acc_mean": float(grp["test_acc"].mean() * 100.0),
            "test_acc_std": float(grp["test_acc"].std(ddof=1) * 100.0) if len(grp) > 1 else 0.0,
            "val_acc_mean": float(grp["val_acc"].mean() * 100.0),
            "params": int(grp["params"].iloc[0]),
            "train_time_mean_s": float(grp["train_time_sec"].mean()),
        }
        if "mean_r_orig" in grp.columns and grp["mean_r_orig"].notna().any():
            row["mean_r_orig"] = float(grp["mean_r_orig"].mean())
        else:
            row["mean_r_orig"] = np.nan

        if "mean_r_inj" in grp.columns and grp["mean_r_inj"].notna().any():
            row["mean_r_inj"] = float(grp["mean_r_inj"].mean())
            row["r_diff"] = float(grp["r_diff"].mean())
        else:
            row["mean_r_inj"] = np.nan
            row["r_diff"] = np.nan

        if "edge_auc" in grp.columns and grp["edge_auc"].notna().any():
            row["edge_auc_mean"] = float(grp["edge_auc"].mean())
            row["edge_auc_std"] = float(grp["edge_auc"].std(ddof=1)) if len(grp) > 1 else 0.0
        else:
            row["edge_auc_mean"] = np.nan
            row["edge_auc_std"] = np.nan

        if "cosine_edge_auc" in grp.columns and grp["cosine_edge_auc"].notna().any():
            row["cosine_edge_auc_mean"] = float(grp["cosine_edge_auc"].mean())
        else:
            row["cosine_edge_auc_mean"] = np.nan

        rows.append(row)

    summary_df = pd.DataFrame(rows)

    # Compute accuracy degradation relative to 0% noise baseline for each (dataset, model)
    clean_map = (
        summary_df[summary_df["noise_pct"] == 0]
        .set_index(["dataset", "model"])["test_acc_mean"]
        .to_dict()
    )
    summary_df["acc_drop_pp"] = summary_df.apply(
        lambda r: clean_map.get((r["dataset"], r["model"]), np.nan) - r["test_acc_mean"],
        axis=1,
    )
    return summary_df


def plot_accuracy_vs_noise(
    summary_df: pd.DataFrame, out_path: str, models: List[str] = None
) -> None:
    """Plot test accuracy (mean +/- std) vs edge noise level for Cora and Texas."""
    datasets = list(summary_df["dataset"].unique())
    if models is None:
        models = ["GCN", "GAT", "EdgeReliabilityGNN"]
    colors = {
        "GCN": "#1f77b4",
        "GAT": "#ff7f0e",
        "FeatureMLP": "#7f7f7f",
        "FixedWeightEdgeGNN": "#9467bd",
        "EdgeReliabilityGNN": "#2ca02c",
        "DecoyEdgeReliabilityGNN": "#d62728",
    }
    markers = {
        "GCN": "o",
        "GAT": "s",
        "FeatureMLP": "x",
        "FixedWeightEdgeGNN": "D",
        "EdgeReliabilityGNN": "^",
        "DecoyEdgeReliabilityGNN": "*",
    }

    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        sub_ds = summary_df[summary_df["dataset"] == ds]
        for m in models:
            sub = sub_ds[sub_ds["model"] == m].sort_values("noise_pct")
            if sub.empty:
                continue
            ax.errorbar(
                sub["noise_pct"],
                sub["test_acc_mean"],
                yerr=sub["test_acc_std"],
                label=m,
                color=colors.get(m),
                marker=markers.get(m),
                linewidth=2,
                capsize=4,
            )
        ax.set_title(f"{ds}: Test Accuracy vs. Edge Noise", fontsize=12, fontweight="bold")
        ax.set_xlabel("Injected Random Edges (%)", fontsize=10)
        ax.set_ylabel("Test Accuracy (%)", fontsize=10)
        ax.set_xticks(sorted(sub_ds["noise_pct"].unique()))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_edge_auc_comparison(raw_df: pd.DataFrame, out_path: str) -> None:
    """Plot ROC-AUC for distinguishing original vs injected edges."""
    sub = raw_df[raw_df["noise_pct"] > 0].copy()
    if sub.empty:
        return

    datasets = list(sub["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        ds_sub = sub[sub["dataset"] == ds]
        noise_levels = sorted(ds_sub["noise_pct"].unique())
        x = np.arange(len(noise_levels))
        width = 0.25

        er_sub = ds_sub[ds_sub["model"] == "EdgeReliabilityGNN"]
        dec_sub = ds_sub[ds_sub["model"] == "DecoyEdgeReliabilityGNN"]
        cos_sub = ds_sub[ds_sub["model"] == "GCN"]  # same graph per run

        er_means = [er_sub[er_sub["noise_pct"] == n]["edge_auc"].mean() for n in noise_levels]
        er_stds = [er_sub[er_sub["noise_pct"] == n]["edge_auc"].std(ddof=1) for n in noise_levels]
        dec_means = [dec_sub[dec_sub["noise_pct"] == n]["edge_auc"].mean() for n in noise_levels]
        dec_stds = [dec_sub[dec_sub["noise_pct"] == n]["edge_auc"].std(ddof=1) for n in noise_levels]
        cos_means = [cos_sub[cos_sub["noise_pct"] == n]["cosine_edge_auc"].mean() for n in noise_levels]
        cos_stds = [cos_sub[cos_sub["noise_pct"] == n]["cosine_edge_auc"].std(ddof=1) for n in noise_levels]

        ax.bar(x - width, er_means, width, yerr=er_stds, capsize=4, label="EdgeReliabilityGNN", color="#2ca02c", alpha=0.85)
        ax.bar(x, dec_means, width, yerr=dec_stds, capsize=4, label="DecoyEdgeReliabilityGNN", color="#d62728", alpha=0.85)
        ax.bar(x + width, cos_means, width, yerr=cos_stds, capsize=4, label="Cosine Feature Sim.", color="#1f77b4", alpha=0.85)

        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.6, label="Random (0.5)")
        ax.set_title(f"{ds}: Original vs. Injected Edge AUC", fontsize=12, fontweight="bold")
        ax.set_xlabel("Injected Random Edges (%)", fontsize=10)
        ax.set_ylabel("ROC-AUC", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n}%" for n in noise_levels])
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=True, fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_edge_weights(raw_df: pd.DataFrame, out_path: str) -> None:
    """Plot learned edge reliability weights for original vs injected edges."""
    sub = raw_df[
        (raw_df["model"] == "EdgeReliabilityGNN") & (raw_df["noise_pct"] > 0)
    ].copy()
    if sub.empty:
        return

    datasets = list(sub["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        ds_sub = sub[sub["dataset"] == ds]
        noise_levels = sorted(ds_sub["noise_pct"].unique())
        x = np.arange(len(noise_levels))
        width = 0.34

        orig_means = [ds_sub[ds_sub["noise_pct"] == n]["mean_r_orig"].mean() for n in noise_levels]
        orig_stds = [ds_sub[ds_sub["noise_pct"] == n]["mean_r_orig"].std(ddof=1) for n in noise_levels]
        inj_means = [ds_sub[ds_sub["noise_pct"] == n]["mean_r_inj"].mean() for n in noise_levels]
        inj_stds = [ds_sub[ds_sub["noise_pct"] == n]["mean_r_inj"].std(ddof=1) for n in noise_levels]

        ax.bar(
            x - width / 2,
            orig_means,
            width,
            yerr=orig_stds,
            capsize=4,
            label="Original Edges",
            color="#2ca02c",
            alpha=0.85,
        )
        ax.bar(
            x + width / 2,
            inj_means,
            width,
            yerr=inj_stds,
            capsize=4,
            label="Injected Edges",
            color="#d62728",
            alpha=0.85,
        )
        ax.set_title(f"{ds}: Learned Edge Reliability $r_{{ij}}$", fontsize=12, fontweight="bold")
        ax.set_xlabel("Injected Random Edges (%)", fontsize=10)
        ax.set_ylabel("Mean Learned Weight $r_{ij}$", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n}%" for n in noise_levels])
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_edge_auc_comparison(raw_df: pd.DataFrame, out_path: str) -> None:
    """Plot ROC-AUC for distinguishing original vs injected edges."""
    sub = raw_df[raw_df["noise_pct"] > 0].copy()
    if sub.empty:
        return

    datasets = list(sub["dataset"].unique())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        ds_sub = sub[sub["dataset"] == ds]
        noise_levels = sorted(ds_sub["noise_pct"].unique())
        x = np.arange(len(noise_levels))
        width = 0.25

        er_sub = ds_sub[ds_sub["model"] == "EdgeReliabilityGNN"]
        dec_sub = ds_sub[ds_sub["model"] == "DecoyEdgeReliabilityGNN"]
        cos_sub = ds_sub[ds_sub["model"] == "GCN"]  # same graph per run

        er_means = [er_sub[er_sub["noise_pct"] == n]["edge_auc"].mean() for n in noise_levels]
        er_stds = [er_sub[er_sub["noise_pct"] == n]["edge_auc"].std(ddof=1) for n in noise_levels]
        dec_means = [dec_sub[dec_sub["noise_pct"] == n]["edge_auc"].mean() for n in noise_levels]
        dec_stds = [dec_sub[dec_sub["noise_pct"] == n]["edge_auc"].std(ddof=1) for n in noise_levels]
        cos_means = [cos_sub[cos_sub["noise_pct"] == n]["cosine_edge_auc"].mean() for n in noise_levels]
        cos_stds = [cos_sub[cos_sub["noise_pct"] == n]["cosine_edge_auc"].std(ddof=1) for n in noise_levels]

        ax.bar(x - width, er_means, width, yerr=er_stds, capsize=4, label="EdgeReliabilityGNN", color="#2ca02c", alpha=0.85)
        ax.bar(x, dec_means, width, yerr=dec_stds, capsize=4, label="DecoyEdgeReliabilityGNN", color="#d62728", alpha=0.85)
        ax.bar(x + width, cos_means, width, yerr=cos_stds, capsize=4, label="Cosine Feature Sim.", color="#1f77b4", alpha=0.85)

        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.6, label="Random (0.5)")
        ax.set_title(f"{ds}: Original vs. Injected Edge AUC", fontsize=12, fontweight="bold")
        ax.set_xlabel("Injected Random Edges (%)", fontsize=10)
        ax.set_ylabel("ROC-AUC", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n}%" for n in noise_levels])
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=True, fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
