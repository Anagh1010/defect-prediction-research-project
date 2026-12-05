"""
Aggregate audit CSV files and run per-dataset tables + per-model project/release-blocked
Friedman, Holm-Wilcoxon, and Cliff's delta statistical tests + publication figures.
"""
import argparse
from pathlib import Path
import pandas as pd

from src.stats_analysis import (
    run_blocked_stats_per_model,
    per_dataset_summary,
    export_latex_tables,
)
from src.plotting import generate_all_figures


def main():
    parser = argparse.ArgumentParser(description="Run statistical validation on audit results.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--input-glob", type=str, default="audit_*.csv")
    parser.add_argument("--metric", type=str, default="del_auc_mean")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    csvs = sorted(res_dir.glob(args.input_glob))
    if not csvs:
        raise FileNotFoundError(f"No {args.input_glob} files found in {res_dir}")

    df = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
    metric_cols = [
        "mcc", "pr_auc", "roc_auc", "f1",
        "del_auc_mean", "ins_auc_mean", "faithfulness_gap_mean",
        "del_auc_empirical", "ins_auc_empirical", "faithfulness_gap_empirical",
        "stability_rho", "sanity_rand_rho", "cross_explainer_rho",
    ]
    summary = per_dataset_summary(df, metric_cols)
    print("\n=== Per-Dataset Summary (Mean +/- SD) ===")
    print(summary.head(20).to_string(index=False))

    pairwise_frames = []
    print(f"\n=== Per-Model Project/Release-Blocked Friedman Tests ({args.metric}) ===")
    for (model_name, exp_name), _ in df.groupby(["model", "explainer"]):
        res = run_blocked_stats_per_model(df, metric_col=args.metric, model_name=model_name, explainer_name=exp_name)
        if "error" in res:
            print(f"[{model_name} | {exp_name}] {res['error']}")
        else:
            print(
                f"[{model_name} | {exp_name}] Blocks N={res['n_blocks']} | "
                f"Friedman chi2={res['friedman_stat']:.4f}, p={res['friedman_p']:.4e}"
            )
            print(res["pairwise"].to_string(index=False))
            pairwise_frames.append(res["pairwise"])

    pairwise_all = pd.concat(pairwise_frames, ignore_index=True) if pairwise_frames else pd.DataFrame()
    export_latex_tables(summary, pairwise_all, res_dir / "tables")
    generate_all_figures(df, pairwise_all, res_dir / "figures")
    print(f"\nExported tables to {res_dir / 'tables'} and figures to {res_dir / 'figures'}.")


if __name__ == "__main__":
    main()
