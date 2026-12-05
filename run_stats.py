"""
Aggregate audit CSV files and run:
  - Per-dataset summary tables (median, IQR, mean, SD across all predictive & faithfulness metrics)
  - Baseline valid-fraction table (empirical vs. mean baseline collapse diagnostic)
  - Paired Explainer vs. Random Control validation
  - Primary metric (norm_gap_empirical) per-model blocked Friedman + Holm-Wilcoxon + matched-pairs
    rank-biserial + 95% bootstrap CIs on paired median differences (pooled, per-dataset, AND
    collapsed to strictly independent projects: 8 ApacheJIT + 9 JIRA = 17 projects)
  - 40-block sensitivity check excluding any block with train_pos_rate > 0.50 (e.g., hbase)
  - Publication-ready CSV, LaTeX tables & figures
"""
import argparse
from pathlib import Path
import pandas as pd

from src.stats_analysis import (
    PRIMARY_EXPLAINERS,
    run_blocked_stats_per_model,
    compute_baseline_valid_fractions,
    run_project_level_stats,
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
        help="Optional single metric override. Defaults to primary metric: norm_gap_empirical.",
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

    # Add clipped [-1, 2] sensitivity column alongside unbounded norm_gap_empirical
    if "norm_gap_empirical" in df.columns:
        df["norm_gap_empirical_clipped"] = df["norm_gap_empirical"].clip(-1.0, 2.0)

    # Sole declared primary faithfulness metric: norm_gap_empirical
    # (norm_gap_mean is intentionally NOT subjected to Friedman/Wilcoxon because 94-98% of
    # SMOTE GBDT rows are NaN due to mean-baseline collapse; its valid fraction is reported below.)
    if args.metrics:
        test_metrics = args.metrics
    elif args.metric:
        test_metrics = [args.metric]
    elif "norm_gap_empirical" in df.columns:
        test_metrics = ["norm_gap_empirical"]
    else:
        test_metrics = ["faithfulness_gap_empirical"]

    metric_cols = [
        "train_pos_rate", "test_pos_rate", "mean_minority_prob",
        "baseline_prob_mean", "baseline_prob_empirical",
        "mcc", "mcc_tuned", "pr_auc", "roc_auc", "f1", "f1_tuned",
        "del_auc_mean", "ins_auc_mean", "faithfulness_gap_mean",
        "norm_del_auc_mean", "norm_ins_auc_mean", "norm_gap_mean",
        "del_auc_empirical", "ins_auc_empirical", "faithfulness_gap_empirical",
        "norm_del_auc_empirical", "norm_ins_auc_empirical", "norm_gap_empirical",
        "norm_gap_empirical_clipped",
        "stability_rho", "sanity_rand_rho", "cross_explainer_rho",
    ]
    summary = per_dataset_summary(df, metric_cols)

    # 1. Baseline valid-fraction diagnostic (Empirical vs. Mean baseline collapse)
    valid_frac_df = compute_baseline_valid_fractions(df)
    if not valid_frac_df.empty:
        print("\n=== Baseline Valid-Fraction Diagnostic (f(x) - f(baseline) >= 0.02) ===")
        print(valid_frac_df.round(3).to_string(index=False))

    # 2. Explainer vs. Random Control check
    vs_random = compare_explainers_vs_random(df)
    if not vs_random.empty:
        print(f"\n=== Explainer vs. Random Attribution Control ({test_metrics[0]}) ===")
        sub_vr = vs_random[vs_random["metric"] == test_metrics[0]]
        print(sub_vr[["model", "explainer", "explainer_tier", "regime", "n_blocks", "median_explainer", "median_random", "median_gain_over_random", "rank_biserial", "p_wilcoxon", "beats_random_0_05"]].round(4).to_string(index=False))

    # 3. Pooled & Per-Dataset Blocked Friedman + Holm-Wilcoxon + Medians/CIs + Paired Rank-Biserial
    real_exp_df = df[df["explainer"] != "random"]
    pooled_frames = []
    by_dataset_frames = []
    project_frames = []

    for metric in test_metrics:
        print(f"\n=== Primary Blocked Friedman Tests ({metric} | Holm family = 6 pairwise regimes per (model, explainer)) ===")
        for (model_name, exp_name), _ in real_exp_df.groupby(["model", "explainer"]):
            res = run_blocked_stats_per_model(
                real_exp_df, metric_col=metric, model_name=model_name, explainer_name=exp_name, dataset_label="all"
            )
            if "error" in res:
                print(f"[{model_name} | {exp_name}] {res['error']}")
            else:
                tier = "PRIMARY" if exp_name in PRIMARY_EXPLAINERS else "SENSITIVITY"
                print(
                    f"[{tier} | {model_name} | {exp_name}] Blocks N={res['n_blocks']} | "
                    f"Friedman chi2={res['friedman_stat']:.4f}, p={res['friedman_p']:.4e}"
                )
                cols_show = [
                    "regime_a", "regime_b", "median_a", "median_b",
                    "median_diff", "ci95_low_diff", "ci95_high_diff",
                    "p_holm", "rank_biserial", "rb_magnitude", "significant_0_05",
                ]
                print(res["pairwise"][cols_show].round(4).to_string(index=False))
                pooled_frames.append(res["pairwise"])

        for ds_name, ds_df in real_exp_df.groupby("dataset"):
            for (model_name, exp_name), _ in ds_df.groupby(["model", "explainer"]):
                res = run_blocked_stats_per_model(
                    ds_df, metric_col=metric, model_name=model_name, explainer_name=exp_name, dataset_label=str(ds_name)
                )
                if "error" not in res:
                    by_dataset_frames.append(res["pairwise"])

        # 4. Strictly independent project-level sensitivity analysis (ApacheJIT + JIRA collapsed by project)
        proj_df = run_project_level_stats(df, metric_col=metric)
        if not proj_df.empty:
            project_frames.append(proj_df)
            print(f"\n=== Project-Level Independent Sensitivity Check ({metric} | Primary Explainers) ===")
            p_sub = proj_df[proj_df["explainer_tier"] == "primary"]
            cols_p = ["model", "explainer", "n_blocks", "regime_a", "regime_b", "median_a", "median_b", "p_holm", "rank_biserial", "significant_0_05"]
            print(p_sub[cols_p].round(4).to_string(index=False))

    # 5. Strict <= 50% train_pos_rate sensitivity check (verifies excluding hbase=0.5058 changes nothing)
    if "train_pos_rate" in real_exp_df.columns and (real_exp_df["train_pos_rate"] > 0.50).any():
        strict_df = real_exp_df[real_exp_df["train_pos_rate"] <= 0.50]
        dropped_blocks = sorted(real_exp_df.loc[real_exp_df["train_pos_rate"] > 0.50, "block_id"].unique().tolist())
        m0 = test_metrics[0]
        diffs = 0
        for (model_name, exp_name), _ in strict_df.groupby(["model", "explainer"]):
            if exp_name not in PRIMARY_EXPLAINERS:
                continue
            r_all = run_blocked_stats_per_model(real_exp_df, m0, model_name, exp_name)
            r_str = run_blocked_stats_per_model(strict_df, m0, model_name, exp_name)
            if "error" not in r_all and "error" not in r_str:
                s1 = r_all["pairwise"].set_index(["regime_a", "regime_b"])["significant_0_05"]
                s2 = r_str["pairwise"].set_index(["regime_a", "regime_b"])["significant_0_05"]
                diffs += int((s1 != s2).sum())
        print(
            f"\n=== Strict <=50% train_pos_rate Check (excluding {dropped_blocks}) ===\n"
            f"Primary-explainer significance flips on {m0}: {diffs}"
        )

    pairwise_all = pd.concat(pooled_frames, ignore_index=True) if pooled_frames else pd.DataFrame()
    pairwise_by_ds = pd.concat(by_dataset_frames, ignore_index=True) if by_dataset_frames else pd.DataFrame()
    project_all = pd.concat(project_frames, ignore_index=True) if project_frames else pd.DataFrame()

    export_latex_tables(
        summary,
        pairwise_all,
        res_dir / "tables",
        by_dataset_pairwise_df=pairwise_by_ds,
        vs_random_df=vs_random,
        valid_frac_df=valid_frac_df,
        project_level_df=project_all,
    )
    generate_all_figures(df, pairwise_all, res_dir / "figures", valid_frac_df=valid_frac_df)
    print(f"\nExported tables to {res_dir / 'tables'} and figures to {res_dir / 'figures'}.")


if __name__ == "__main__":
    main()
