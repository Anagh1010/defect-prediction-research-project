"""
Statistical Validation Suite:
  - Per-dataset summary tables (mean +/- SD)
  - Project/release-blocked Friedman test fitted STRICTLY PER (model, explainer)
  - Holm-Bonferroni corrected Wilcoxon signed-rank post-hoc tests
  - Cliff's delta non-parametric effect sizes
  - Publication-ready CSV & LaTeX table export
"""
from itertools import combinations
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta effect size in [-1, 1]."""
    x = np.asarray(x)
    y = np.asarray(y)
    diffs = np.sign(x[:, None] - y[None, :])
    return float(np.mean(diffs))


def interpret_cliffs_delta(d: float) -> str:
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def run_blocked_stats_per_model(
    df: pd.DataFrame,
    metric_col: str,
    model_name: str,
    explainer_name: str,
    group_col: str = "regime",
    block_col: str = "block_id",
) -> Dict:
    """
    Fit Friedman omnibus test strictly per (model, explainer) across independent project/release blocks,
    followed by Holm-Bonferroni corrected Wilcoxon signed-rank post-hoc tests and Cliff's delta.
    """
    sub = df[(df["model"] == model_name) & (df["explainer"] == explainer_name)]
    if sub.empty or metric_col not in sub.columns:
        return {"error": f"No rows for model={model_name}, explainer={explainer_name}, metric={metric_col}"}

    pivot = sub.groupby([block_col, group_col])[metric_col].mean().unstack().dropna()
    regimes = list(pivot.columns)
    if len(regimes) < 3 or len(pivot) < 3:
        return {
            "error": f"Need >=3 regimes and >=3 complete blocks for ({model_name}, {explainer_name}); got {len(regimes)}x{len(pivot)}."
        }

    stat, p_val = friedmanchisquare(*[pivot[r].to_numpy() for r in regimes])

    pairs = []
    raw_p = []
    for r1, r2 in combinations(regimes, 2):
        a, b = pivot[r1].to_numpy(), pivot[r2].to_numpy()
        diff = a - b
        if np.all(diff == 0):
            p_w = 1.0
        else:
            _, p_w = wilcoxon(a, b, zero_method="wilcox")
        d = cliffs_delta(a, b)
        pairs.append({
            "model": model_name,
            "explainer": explainer_name,
            "metric": metric_col,
            "regime_a": r1,
            "regime_b": r2,
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "p_raw": float(p_w),
            "cliffs_delta": d,
            "magnitude": interpret_cliffs_delta(d),
        })
        raw_p.append(float(p_w))

    # Holm-Bonferroni correction
    m = len(raw_p)
    order = np.argsort(raw_p)
    adj_p = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, raw_p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj_p[idx] = running_max
    for idx, row in enumerate(pairs):
        row["p_holm"] = float(adj_p[idx])
        row["significant_0_05"] = bool(adj_p[idx] < 0.05)

    return {
        "model": model_name,
        "explainer": explainer_name,
        "metric": metric_col,
        "n_blocks": int(len(pivot)),
        "friedman_stat": float(stat),
        "friedman_p": float(p_val),
        "pairwise": pd.DataFrame(pairs),
    }


def per_dataset_summary(df: pd.DataFrame, metric_cols: List[str]) -> pd.DataFrame:
    cols = [c for c in metric_cols if c in df.columns]
    grouped = df.groupby(["dataset", "model", "explainer", "regime"])[cols].agg(["mean", "std"]).reset_index()
    grouped.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in grouped.columns.to_flat_index()
    ]
    return grouped


def export_latex_tables(
    summary_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    tables_dir: Path,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(tables_dir / "per_dataset_summary.csv", index=False)
    with open(tables_dir / "per_dataset_summary.tex", "w", encoding="utf-8") as f:
        f.write(summary_df.to_latex(index=False, float_format="%.4f"))

    if not pairwise_df.empty:
        pairwise_df.to_csv(tables_dir / "blocked_pairwise_stats.csv", index=False)
        with open(tables_dir / "blocked_pairwise_stats.tex", "w", encoding="utf-8") as f:
            f.write(pairwise_df.to_latex(index=False, float_format="%.4f"))
