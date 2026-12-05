"""
Publication-ready visualization suite (results/figures/):
  1. Per-dataset faithfulness comparison (Deletion & Insertion AUC across regimes)
  2. Cliff's delta effect-size heatmaps
  3. Predictive performance (PR-AUC) vs. Faithfulness (Deletion AUC) trade-off scatter
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def generate_all_figures(df: pd.DataFrame, pairwise_df: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    # 1. Deletion AUC (mean) across regimes per model & dataset
    if "del_auc_mean" in df.columns and not df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=df, x="regime", y="del_auc_mean", hue="model", ax=ax)
        ax.set_title("Deletion AUC (Mean Baseline) Across Imbalance Regimes (Lower = More Faithful)")
        ax.set_xlabel("Imbalance Regime")
        ax.set_ylabel("Deletion AUC (Mean)")
        fig.tight_layout()
        fig.savefig(figures_dir / "deletion_auc_by_regime.png", dpi=300)
        plt.close(fig)

    # 2. Insertion AUC (mean) across regimes per model & dataset
    if "ins_auc_mean" in df.columns and not df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=df, x="regime", y="ins_auc_mean", hue="model", ax=ax)
        ax.set_title("Insertion AUC (Mean Baseline) Across Imbalance Regimes (Higher = More Faithful)")
        ax.set_xlabel("Imbalance Regime")
        ax.set_ylabel("Insertion AUC (Mean)")
        fig.tight_layout()
        fig.savefig(figures_dir / "insertion_auc_by_regime.png", dpi=300)
        plt.close(fig)

    # 3. PR-AUC vs Deletion AUC trade-off scatter
    if "pr_auc" in df.columns and "del_auc_mean" in df.columns and not df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=df, x="pr_auc", y="del_auc_mean", hue="regime", style="model", s=60, alpha=0.8, ax=ax)
        ax.set_title("Predictive Performance (PR-AUC) vs. Explanation Faithfulness (Deletion AUC)")
        ax.set_xlabel("PR-AUC (Higher = Better)")
        ax.set_ylabel("Deletion AUC Mean (Lower = More Faithful)")
        fig.tight_layout()
        fig.savefig(figures_dir / "prauc_vs_deletion_tradeoff.png", dpi=300)
        plt.close(fig)

    # 4. Cliff's delta heatmap
    if pairwise_df is not None and not pairwise_df.empty:
        pw = pairwise_df.copy()
        pw["pair"] = pw["regime_a"] + " vs " + pw["regime_b"]
        pw["model_exp"] = pw["model"] + " / " + pw["explainer"]
        piv = pw.pivot_table(index="model_exp", columns="pair", values="cliffs_delta", aggfunc="mean")
        if not piv.empty:
            fig, ax = plt.subplots(figsize=(10, max(3.5, 0.7 * len(piv))))
            sns.heatmap(piv, annot=True, fmt=".2f", cmap="coolwarm", center=0.0, vmin=-1.0, vmax=1.0, ax=ax)
            ax.set_title("Cliff's Delta Effect Sizes (Pairwise Imbalance Regimes)")
            fig.tight_layout()
            fig.savefig(figures_dir / "cliffs_delta_heatmap.png", dpi=300)
            plt.close(fig)
