"""
Aggregate audit CSV files and run:
  - Per-dataset summary tables (mean +/- SD across all predictive & faithfulness metrics)
  - Per-model project/release-blocked Friedman + Holm-Wilcoxon + paired rank-biserial & Cliff's delta
    on BOTH empirical and mean baselines side by side (pooled AND per-dataset)
  - Paired Explainer vs. Random Control validation
  - Publication-ready CSV, LaTeX tables & figures
"""
import argparse
from pathlib import Path
import pandas as pd

from src.stats_analysis import (
    run_blocked_stats_per_model,
    compare_explainers_vs_random,
    per_dataset_summary,
    export_latex_tables,
)
from src.plotting import generate_all_figures


def main():
    parser = argparse.ArgumentParser(description="Run statistical validation on audit results.")
    parser.add_argument("--results-dir", type=str, default="results/final")
    parser.add_argument("--input-glob", type=str, default="audit_*.csv")
    parser.add_argument(
        "--metric",
        type=str,
        default=None,
        help="Optional single metric override. If omitted, reports BOTH norm_gap_empirical and norm_gap_mean side by side.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="Explicit list of metrics to test (overrides --metric).",
    )
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    csvs = sorted(res_dir.glob(args.input_glob))
    if not csvs:
        raise FileNotFoundError(f"No {args.input_glob} files found in {res_dir}")

    df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)

    # Determine metrics to test (default: BOTH normalized empirical & mean baselines side by side)
    if args.metrics:
        test_metrics = args.metrics
    elif args.metric:
        test_metrics = [args.metric]
    elif "norm_gap_empirical" in df.columns and "norm_gap_mean" in df.columns:
        test_metrics = ["norm_gap_empirical", "norm_gap_mean"]
    else:
        test_metrics = ["faithfulness_gap_empirical", "faithfulness_gap_mean"]

    metric_cols = [
        "train_pos_rate", "test_pos_rate", "mean_minority_prob",
        "baseline_prob_mean", "baseline_prob_empirical",
        "mcc", "mcc_tuned", "pr_auc", "roc_auc", "f1", "f1_tuned",
        "del_auc_mean", "ins_auc_mean", "faithfulness_gap_mean",
        "norm_del_auc_mean", "norm_ins_auc_mean", "norm_gap_mean",
        "del_auc_empirical", "ins_auc_empirical", "faithfulness_gap_empirical",
        "norm_del_auc_empirical", "norm_ins_auc_empirical", "norm_gap_empirical",
        "stability_rho", "sanity_rand_rho", "cross_explainer_rho",
    ]
    summary = per_dataset_summary(df, metric_cols)
    print("\n=== Per-Dataset Summary (Mean +/- SD) ===")
    preview_cols = [c for c in ["dataset", "model", "explainer", "regime", "pr_auc_mean", "mean_minority_prob_mean", "norm_gap_empirical_mean", "norm_gap_mean_mean"] if c in summary.columns]
    print(summary[preview_cols or summary.columns[:10]].head(24).to_string(index=False))

    # 1. Explainer vs. Random Control check
    vs_random = compare_explainers_vs_random(df)
    if not vs_random.empty:
        print("\n=== Explainer vs. Random Attribution Control (Paired Wilcoxon) ===")
        print(vs_random[vs_random["metric"] == test_metrics[0]].to_string(index=False))

    # 2. Pooled & Per-Dataset Blocked Friedman + Holm-Wilcoxon + Paired Rank-Biserial
    real_exp_df = df[df["explainer"] != "random"]
    pooled_frames = []
    by_dataset_frames = []

    for metric in test_metrics:
        print(f"\n=== Pooled Per-Model Blocked Friedman Tests ({metric}) ===")
        for (model_name, exp_name), _ in real_exp_df.groupby(["model", "explainer"]):
            res = run_blocked_stats_per_model(
                real_exp_df, metric_col=metric, model_name=model_name, explainer_name=exp_name, dataset_label="all"
            )
            if "error" in res:
                print(f"[{model_name} | {exp_name}] {res['error']}")
            else:
                print(
                    f"[{model_name} | {exp_name}] Blocks N={res['n_blocks']} | "
                    f"Friedman chi2={res['friedman_stat']:.4f}, p={res['friedman_p']:.4e}"
                )
                cols_show = ["regime_a", "regime_b", "mean_a", "mean_b", "p_holm", "rank_biserial", "rb_magnitude", "cliffs_delta"]
                print(res["pairwise"][cols_show].to_string(index=False))
                pooled_frames.append(res["pairwise"])

        for ds_name, ds_df in real_exp_df.groupby("dataset"):
            for (model_name, exp_name), _ in ds_df.groupby(["model", "explainer"]):
                res = run_blocked_stats_per_model(
                    ds_df, metric_col=metric, model_name=model_name, explainer_name=exp_name, dataset_label=str(ds_name)
                )
                if "error" not in res:
                    by_dataset_frames.append(res["pairwise"])

    pairwise_all = pd.concat(pooled_frames, ignore_index=True) if pooled_frames else pd.DataFrame()
    pairwise_by_ds = pd.concat(by_dataset_frames, ignore_index=True) if by_dataset_frames else pd.DataFrame()

    export_latex_tables(
        summary,
        pairwise_all,
        res_dir / "tables",
        by_dataset_pairwise_df=pairwise_by_ds,
        vs_random_df=vs_random,
    )
    generate_all_figures(df, pairwise_all, res_dir / "figures")
    print(f"\nExported tables to {res_dir / 'tables'} and figures to {res_dir / 'figures'}.")


if __name__ == "__main__":
    main()
