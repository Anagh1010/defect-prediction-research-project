"""
Publication-ready visualization suite (results/*/figures/):
  1. Dual-baseline normalized faithfulness gap (Empirical vs. Mean baseline, outliers hidden for readability)
  2. Baseline valid-fraction collapse bar chart (proves >94% SMOTE mean-baseline collapse on GBDTs)
  3. Calibration/scale confound diagnostic (Mean Minority Probability vs. Raw Deletion AUC)
  4. Normalized Deletion & Insertion AUC across regimes (Empirical baseline)
  5. Predictive performance (PR-AUC) vs. Normalized Faithfulness Gap trade-off
  6. Paired rank-biserial effect-size heatmap
"""
from pathlib import Path
from typing import Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def generate_all_figures(
    df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    figures_dir: Path,
    valid_frac_df: Optional[pd.DataFrame] = None,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    real_df = df[df["explainer"] != "random"] if "explainer" in df.columns else df
    rand_df = df[df["explainer"] == "random"] if "explainer" in df.columns else pd.DataFrame()

    # 1. Dual-baseline Normalized Faithfulness Gap (Empirical vs. Mean side by side, clean y-scale)
    if {"norm_gap_empirical", "norm_gap_mean"}.issubset(real_df.columns) and not real_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
        for ax, col, title in [
            (axes[0], "norm_gap_empirical", "Empirical Background Baseline (Primary)"),
            (axes[1], "norm_gap_mean", "Mean Feature Baseline (Note: 94-98% NaN on SMOTE GBDTs)"),
        ]:
            sns.boxplot(data=real_df, x="regime", y=col, hue="model", showfliers=False, ax=ax)
            if not rand_df.empty and col in rand_df.columns and rand_df[col].notna().any():
                ax.axhline(rand_df[col].median(), color="black", linestyle="--", linewidth=1.2, label="random median")
            ax.set_title(title)
            ax.set_xlabel("Imbalance Regime")
            ax.set_ylabel("Normalized Faithfulness Gap (Higher = Better)")
        fig.suptitle("Scale-Normalized Faithfulness Gap Across Regimes (Outliers Hidden for Scale)")
        fig.tight_layout()
        fig.savefig(figures_dir / "norm_faithfulness_gap_dual_baseline.png", dpi=300)
        plt.close(fig)

    # 2. Baseline Valid-Fraction Collapse Bar Chart (Empirical vs. Mean baseline)
    if valid_frac_df is not None and not valid_frac_df.empty:
        vf_melt = valid_frac_df.melt(
            id_vars=["model", "regime"],
            value_vars=["empirical_valid_frac", "mean_valid_frac"],
            var_name="baseline",
            value_name="valid_fraction",
        )
        vf_melt["baseline"] = vf_melt["baseline"].map({
            "empirical_valid_frac": "Empirical Baseline (Real Train Rows)",
            "mean_valid_frac": "Mean Feature Baseline",
        })
        g = sns.catplot(
            data=vf_melt,
            x="regime",
            y="valid_fraction",
            hue="baseline",
            col="model",
            kind="bar",
            height=4.0,
            aspect=1.05,
        )
        g.set(ylim=(0.0, 1.05))
        g.set_axis_labels("Imbalance Regime", "Valid Fraction (f(x) - f(base) >= 0.02)")
        g.figure.suptitle("Mean-Baseline Collapse Under SMOTE vs. Empirical Background Baseline", y=1.03)
        g.savefig(figures_dir / "baseline_valid_fraction_collapse.png", dpi=300, bbox_inches="tight")
        plt.close(g.figure)

    # 3. Calibration Confound Diagnostic: Mean Predicted Minority Probability vs. Raw Deletion AUC
    if {"mean_minority_prob", "del_auc_mean"}.issubset(real_df.columns) and not real_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        sns.boxplot(data=real_df, x="regime", y="mean_minority_prob", hue="model", showfliers=False, ax=axes[0])
        axes[0].set_title("Mean Predicted Minority Probability f(x)")
        axes[0].set_xlabel("Imbalance Regime")
        axes[0].set_ylabel("Mean P(buggy | real minority)")

        sns.boxplot(data=real_df, x="regime", y="del_auc_mean", hue="model", showfliers=False, ax=axes[1])
        axes[1].set_title("Raw Deletion AUC (Mean Baseline — Confounded by Scale)")
        axes[1].set_xlabel("Imbalance Regime")
        axes[1].set_ylabel("Raw Deletion AUC (Mean)")
        fig.tight_layout()
        fig.savefig(figures_dir / "probability_shift_vs_raw_deletion.png", dpi=300)
        plt.close(fig)

    # 4. Normalized Deletion AUC (empirical; falls back to raw if legacy CSV)
    del_col = "norm_del_auc_empirical" if "norm_del_auc_empirical" in real_df.columns else "del_auc_mean"
    if del_col in real_df.columns and not real_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=real_df, x="regime", y=del_col, hue="model", showfliers=False, ax=ax)
        label = "Normalized Deletion AUC (Empirical)" if del_col.startswith("norm_") else "Raw Deletion AUC (Mean)"
        ax.set_title(f"{label} Across Imbalance Regimes (Lower = More Faithful)")
        ax.set_xlabel("Imbalance Regime")
        ax.set_ylabel(label)
        fig.tight_layout()
        fig.savefig(figures_dir / "deletion_auc_by_regime.png", dpi=300)
        plt.close(fig)

    # 5. Normalized Insertion AUC (empirical; falls back to raw if legacy CSV)
    ins_col = "norm_ins_auc_empirical" if "norm_ins_auc_empirical" in real_df.columns else "ins_auc_mean"
    if ins_col in real_df.columns and not real_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=real_df, x="regime", y=ins_col, hue="model", showfliers=False, ax=ax)
        label = "Normalized Insertion AUC (Empirical)" if ins_col.startswith("norm_") else "Raw Insertion AUC (Mean)"
        ax.set_title(f"{label} Across Imbalance Regimes (Higher = More Faithful)")
        ax.set_xlabel("Imbalance Regime")
        ax.set_ylabel(label)
        fig.tight_layout()
        fig.savefig(figures_dir / "insertion_auc_by_regime.png", dpi=300)
        plt.close(fig)

    # 6. PR-AUC vs Normalized Faithfulness Gap trade-off scatter (clipped to [-0.5, 4.0] for clarity)
    gap_col = "norm_gap_empirical_clipped" if "norm_gap_empirical_clipped" in real_df.columns else (
        "norm_gap_empirical" if "norm_gap_empirical" in real_df.columns else "del_auc_mean"
    )
    if "pr_auc" in real_df.columns and gap_col in real_df.columns and not real_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=real_df, x="pr_auc", y=gap_col, hue="regime", style="model", s=50, alpha=0.65, ax=ax)
        ax.set_title("Predictive Performance (PR-AUC) vs. Explanation Faithfulness")
        ax.set_xlabel("PR-AUC (Higher = Better)")
        ax.set_ylabel(
            "Clipped Normalized Faithfulness Gap — Empirical (Higher = Better)"
            if "clipped" in gap_col
            else ("Normalized Faithfulness Gap — Empirical (Higher = Better)" if gap_col == "norm_gap_empirical" else "Deletion AUC Mean")
        )
        fig.tight_layout()
        fig.savefig(figures_dir / "prauc_vs_faithfulness_tradeoff.png", dpi=300)
        plt.close(fig)

    # 7. Paired Rank-Biserial (or Cliff's delta fallback) effect-size heatmap per tested metric
    if pairwise_df is not None and not pairwise_df.empty:
        eff_col = "rank_biserial" if "rank_biserial" in pairwise_df.columns else "cliffs_delta"
        eff_title = "Paired Rank-Biserial Correlation" if eff_col == "rank_biserial" else "Cliff's Delta"
        metrics_in_pw = pairwise_df["metric"].unique().tolist() if "metric" in pairwise_df.columns else ["metric"]
        for m in metrics_in_pw:
            pw = pairwise_df[pairwise_df["metric"] == m].copy() if "metric" in pairwise_df.columns else pairwise_df.copy()
            pw["pair"] = pw["regime_a"] + " vs " + pw["regime_b"]
            tier_tag = (" [" + pw["explainer_tier"].str[0].str.upper() + "]") if "explainer_tier" in pw.columns else ""
            pw["model_exp"] = pw["model"] + " / " + pw["explainer"] + tier_tag
            piv = pw.pivot_table(index="model_exp", columns="pair", values=eff_col, aggfunc="mean")
            if not piv.empty:
                fig, ax = plt.subplots(figsize=(10, max(3.5, 0.7 * len(piv))))
                sns.heatmap(piv, annot=True, fmt=".2f", cmap="coolwarm", center=0.0, vmin=-1.0, vmax=1.0, ax=ax)
                ax.set_title(f"{eff_title} — {m} (Pairwise Imbalance Regimes; [P]=Primary, [S]=Sensitivity)")
                fig.tight_layout()
                fname = f"effect_size_heatmap_{m}.png" if len(metrics_in_pw) > 1 else "paired_effect_size_heatmap.png"
                fig.savefig(figures_dir / fname, dpi=300)
                plt.close(fig)
