"""
Statistical Validation Suite:
  - Per-dataset summary tables (mean +/- SD)
  - Project/release-blocked Friedman test fitted STRICTLY PER (model, explainer) — both pooled
    and per-dataset (since JIRA release pairs overlap sequentially across adjacent releases)
  - Holm-Bonferroni corrected Wilcoxon signed-rank post-hoc tests
  - Matched-pairs rank-biserial correlation (appropriate for paired/blocked designs) + Cliff's delta
  - Random-attribution control comparison (does each explainer beat random?)
  - Publication-ready CSV & LaTeX table export
"""
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Unpaired Cliff's delta effect size in [-1, 1] (kept for reference)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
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


def matched_rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """
    Matched-pairs rank-biserial correlation r_rb in [-1, 1] for paired Wilcoxon tests:
      r_rb = (W+ - W-) / (W+ + W-)
    where W+ / W- are the sums of ranks of positive / negative non-zero paired differences (x - y).
    Unlike unpaired Cliff's delta, between-block variance does not dilute within-block effects.
    """
    diff = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    nz = diff[diff != 0.0]
    if len(nz) == 0:
        return 0.0
    ranks = rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total > 0 else 0.0


def interpret_rank_biserial(r: float) -> str:
    ar = abs(r)
    if ar < 0.10:
        return "negligible"
    if ar < 0.30:
        return "small"
    if ar < 0.50:
        return "medium"
    return "large"


def run_blocked_stats_per_model(
    df: pd.DataFrame,
    metric_col: str,
    model_name: str,
    explainer_name: str,
    group_col: str = "regime",
    block_col: str = "block_id",
    dataset_label: str = "all",
) -> Dict:
    """
    Fit Friedman omnibus test strictly per (model, explainer) across blocks,
    followed by Holm-Bonferroni corrected Wilcoxon signed-rank post-hoc tests,
    matched-pairs rank-biserial correlation, and Cliff's delta.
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
        rb = matched_rank_biserial(a, b)
        cd = cliffs_delta(a, b)
        pairs.append({
            "scope": dataset_label,
            "model": model_name,
            "explainer": explainer_name,
            "metric": metric_col,
            "n_blocks": int(len(pivot)),
            "regime_a": r1,
            "regime_b": r2,
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "median_diff": float(np.median(diff)),
            "p_raw": float(p_w),
            "rank_biserial": rb,
            "rb_magnitude": interpret_rank_biserial(rb),
            "cliffs_delta": cd,
            "magnitude": interpret_cliffs_delta(cd),
        })
        raw_p.append(float(p_w))

    # Holm-Bonferroni correction across the pairwise contrasts within (scope, model, explainer, metric)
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
        "scope": dataset_label,
        "model": model_name,
        "explainer": explainer_name,
        "metric": metric_col,
        "n_blocks": int(len(pivot)),
        "friedman_stat": float(stat),
        "friedman_p": float(p_val),
        "pairwise": pd.DataFrame(pairs),
    }


def compare_explainers_vs_random(
    df: pd.DataFrame,
    metrics: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Paired Wilcoxon check of every real explainer against the `random` attribution control
    within each (model, regime, explainer). Verifies whether explanations beat a random ranking.
    """
    if "random" not in df["explainer"].unique():
        return pd.DataFrame()
    metrics = metrics or ["norm_gap_empirical", "norm_gap_mean", "faithfulness_gap_empirical"]
    metrics = [m for m in metrics if m in df.columns]

    key_cols = ["dataset", "block_id", "model", "regime"]
    rand_df = (
        df[df["explainer"] == "random"]
        .groupby(key_cols)[metrics]
        .mean()
        .reset_index()
    )
    rows = []
    for (model_name, exp_name, regime), grp in df[df["explainer"] != "random"].groupby(["model", "explainer", "regime"]):
        exp_blk = grp.groupby(key_cols)[metrics].mean().reset_index()
        merged = exp_blk.merge(rand_df, on=key_cols, suffixes=("_exp", "_rand"))
        for m in metrics:
            sub = merged[[f"{m}_exp", f"{m}_rand"]].dropna()
            if len(sub) < 3:
                continue
            a = sub[f"{m}_exp"].to_numpy()
            b = sub[f"{m}_rand"].to_numpy()
            diff = a - b
            p_w = 1.0 if np.all(diff == 0) else float(wilcoxon(a, b, zero_method="wilcox")[1])
            rb = matched_rank_biserial(a, b)
            rows.append({
                "model": model_name,
                "explainer": exp_name,
                "regime": regime,
                "metric": m,
                "n_blocks": int(len(sub)),
                "mean_explainer": float(np.mean(a)),
                "mean_random": float(np.mean(b)),
                "mean_gain_over_random": float(np.mean(diff)),
                "rank_biserial": rb,
                "p_wilcoxon": p_w,
                "beats_random_0_05": bool(p_w < 0.05 and np.mean(diff) > 0),
            })
    return pd.DataFrame(rows)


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
    by_dataset_pairwise_df: Optional[pd.DataFrame] = None,
    vs_random_df: Optional[pd.DataFrame] = None,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(tables_dir / "per_dataset_summary.csv", index=False)
    with open(tables_dir / "per_dataset_summary.tex", "w", encoding="utf-8") as f:
        f.write(summary_df.to_latex(index=False, float_format="%.4f"))

    if not pairwise_df.empty:
        pairwise_df.to_csv(tables_dir / "blocked_pairwise_stats.csv", index=False)
        with open(tables_dir / "blocked_pairwise_stats.tex", "w", encoding="utf-8") as f:
            f.write(pairwise_df.to_latex(index=False, float_format="%.4f"))

    if by_dataset_pairwise_df is not None and not by_dataset_pairwise_df.empty:
        by_dataset_pairwise_df.to_csv(tables_dir / "blocked_pairwise_by_dataset.csv", index=False)
        with open(tables_dir / "blocked_pairwise_by_dataset.tex", "w", encoding="utf-8") as f:
            f.write(by_dataset_pairwise_df.to_latex(index=False, float_format="%.4f"))

    if vs_random_df is not None and not vs_random_df.empty:
        vs_random_df.to_csv(tables_dir / "explainers_vs_random.csv", index=False)
        with open(tables_dir / "explainers_vs_random.tex", "w", encoding="utf-8") as f:
            f.write(vs_random_df.to_latex(index=False, float_format="%.4f"))
