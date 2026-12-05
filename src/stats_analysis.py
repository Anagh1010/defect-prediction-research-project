"""
Statistical Validation Suite:
  - Per-dataset summary tables (mean, std, median, IQR)
  - Project/release-blocked Friedman test fitted STRICTLY PER (model, explainer) — both pooled,
    per-dataset, and collapsed to strictly independent projects (8 ApacheJIT + 9 JIRA = 17 projects)
  - Holm-Bonferroni corrected Wilcoxon signed-rank post-hoc tests (explicit family: 6 pairwise
    regime contrasts per (scope, model, explainer, metric))
  - Matched-pairs rank-biserial correlation + Cliff's delta + 95% bootstrap CI on paired median diff
  - Baseline valid-fraction table (exposes the 94-98% mean-baseline collapse under SMOTE GBDTs)
  - Random-attribution control comparison (does each explainer beat random?)
  - Publication-ready CSV & LaTeX table export
"""
from itertools import combinations
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata

# Primary (non-redundant) explainers vs. sensitivity/secondary explainers.
# Note: on FT-Transformer, GradientSHAP and ig_bg have r = 0.998; keeping ig_bg as a sensitivity
# check avoids inflating the primary hypothesis-testing family.
PRIMARY_EXPLAINERS = {"treeshap", "gradientshap", "lime"}


def explainer_tier(explainer_name: str) -> str:
    return "primary" if explainer_name in PRIMARY_EXPLAINERS else "sensitivity"


def extract_project_id(block_id: str) -> str:
    """
    Map a block_id to its underlying software project for strictly independent project-level tests:
      - apachejit_apache/camel -> apachejit:apache/camel
      - jira_activemq-5.0.0_to_activemq-5.1.0 -> jira:activemq
      - mlcq_data_class_fold0 -> mlcq:data_class
    """
    s = str(block_id)
    if s.startswith("apachejit_"):
        return "apachejit:" + s[len("apachejit_") :]
    if s.startswith("jira_"):
        rest = s[len("jira_") :]
        m = re.match(r"^([a-zA-Z]+)-", rest)
        return "jira:" + (m.group(1).lower() if m else rest.split("_to_")[0])
    if s.startswith("mlcq_"):
        rest = s[len("mlcq_") :]
        return "mlcq:" + re.sub(r"_fold\d+$", "", rest)
    return s


def bootstrap_median_ci(
    values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42
) -> Tuple[float, float, float]:
    """Return (median, ci_low, ci_high) via percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    med = float(np.median(arr))
    if len(arr) < 2:
        return med, med, med
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_meds = np.median(arr[idx], axis=1)
    lo = float(np.quantile(boot_meds, alpha / 2.0))
    hi = float(np.quantile(boot_meds, 1.0 - alpha / 2.0))
    return med, lo, hi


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
    agg_func: str = "median",
) -> Dict:
    """
    Fit Friedman omnibus test strictly per (model, explainer) across blocks,
    followed by Holm-Bonferroni corrected Wilcoxon signed-rank post-hoc tests (family = 6
    pairwise regime contrasts within each (scope, model, explainer, metric)),
    matched-pairs rank-biserial correlation, 95% bootstrap CI on paired median difference,
    and Cliff's delta.
    """
    sub = df[(df["model"] == model_name) & (df["explainer"] == explainer_name)]
    if sub.empty or metric_col not in sub.columns:
        return {"error": f"No rows for model={model_name}, explainer={explainer_name}, metric={metric_col}"}

    pivot = sub.groupby([block_col, group_col])[metric_col].agg(agg_func).unstack().dropna()
    regimes = list(pivot.columns)
    if len(regimes) < 3 or len(pivot) < 3:
        return {
            "error": f"Need >=3 regimes and >=3 complete blocks for ({model_name}, {explainer_name}); got {len(regimes)}x{len(pivot)}."
        }

    stat, p_val = friedmanchisquare(*[pivot[r].to_numpy() for r in regimes])

    pairs = []
    raw_p = []
    n_pairs = len(regimes) * (len(regimes) - 1) // 2
    holm_family = f"{n_pairs}_pairwise_regimes_per_({dataset_label},{model_name},{explainer_name})"

    for r1, r2 in combinations(regimes, 2):
        a, b = pivot[r1].to_numpy(), pivot[r2].to_numpy()
        diff = a - b
        if np.all(diff == 0):
            p_w = 1.0
        else:
            _, p_w = wilcoxon(a, b, zero_method="wilcox")
        rb = matched_rank_biserial(a, b)
        cd = cliffs_delta(a, b)
        med_diff, ci_lo, ci_hi = bootstrap_median_ci(diff, n_boot=2000, seed=42)
        iqr_a = float(np.quantile(a, 0.75) - np.quantile(a, 0.25))
        iqr_b = float(np.quantile(b, 0.75) - np.quantile(b, 0.25))
        pairs.append({
            "scope": dataset_label,
            "model": model_name,
            "explainer": explainer_name,
            "explainer_tier": explainer_tier(explainer_name),
            "metric": metric_col,
            "n_blocks": int(len(pivot)),
            "regime_a": r1,
            "regime_b": r2,
            "median_a": float(np.median(a)),
            "iqr_a": iqr_a,
            "median_b": float(np.median(b)),
            "iqr_b": iqr_b,
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "median_diff": med_diff,
            "ci95_low_diff": ci_lo,
            "ci95_high_diff": ci_hi,
            "p_raw": float(p_w),
            "rank_biserial": rb,
            "rb_magnitude": interpret_rank_biserial(rb),
            "cliffs_delta": cd,
            "magnitude": interpret_cliffs_delta(cd),
            "holm_family": holm_family,
        })
        raw_p.append(float(p_w))

    # Holm-Bonferroni correction across the pairwise contrasts within this family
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


def compute_baseline_valid_fractions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Report the fraction of (block x seed) runs where the scale-normalized faithfulness denominator
    f(x) - f(baseline) >= 0.02 is valid (non-NaN), comparing Empirical vs. Mean baselines.
    Deduplicated across explainers since f(x) and f(baseline) depend only on (block, model, regime, seed).
    """
    needed = {"dataset", "block_id", "model", "regime", "seed", "norm_gap_empirical", "norm_gap_mean"}
    if not needed.issubset(df.columns):
        return pd.DataFrame()
    dedup = df.drop_duplicates(["dataset", "block_id", "model", "regime", "seed"]).copy()
    rows = []
    for (model_name, regime), grp in dedup.groupby(["model", "regime"]):
        n_total = len(grp)
        n_emp = int(grp["norm_gap_empirical"].notna().sum())
        n_mean = int(grp["norm_gap_mean"].notna().sum())
        rows.append({
            "model": model_name,
            "regime": regime,
            "n_runs": n_total,
            "empirical_valid_n": n_emp,
            "empirical_valid_frac": n_emp / n_total if n_total else np.nan,
            "mean_valid_n": n_mean,
            "mean_valid_frac": n_mean / n_total if n_total else np.nan,
            "mean_minority_prob": float(grp["mean_minority_prob"].mean()) if "mean_minority_prob" in grp.columns else np.nan,
            "baseline_prob_empirical": float(grp["baseline_prob_empirical"].mean()) if "baseline_prob_empirical" in grp.columns else np.nan,
            "baseline_prob_mean": float(grp["baseline_prob_mean"].mean()) if "baseline_prob_mean" in grp.columns else np.nan,
        })
    return pd.DataFrame(rows)


def run_project_level_stats(df: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    """
    Strictly independent project-level sensitivity analysis:
      - Collapses JIRA's 23 sequential release pairs to its 9 independent Java projects.
      - Combines with ApacheJIT's independent projects (8 projects -> 17 independent projects total).
      - Excludes MLCQ folds (which share repositories across CV folds) from the independent-project pool.
    """
    ind_df = df[df["dataset"].isin(["apachejit", "jira"]) & (df["explainer"] != "random")].copy()
    if ind_df.empty or metric_col not in ind_df.columns:
        return pd.DataFrame()
    ind_df["project_id"] = ind_df["block_id"].map(extract_project_id)

    frames = []
    for (model_name, exp_name), _ in ind_df.groupby(["model", "explainer"]):
        res = run_blocked_stats_per_model(
            ind_df,
            metric_col=metric_col,
            model_name=model_name,
            explainer_name=exp_name,
            block_col="project_id",
            dataset_label="independent_projects_apachejit_jira",
            agg_func="median",
        )
        if "error" not in res:
            frames.append(res["pairwise"])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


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
    metrics = metrics or ["norm_gap_empirical", "faithfulness_gap_empirical"]
    metrics = [m for m in metrics if m in df.columns]

    key_cols = ["dataset", "block_id", "model", "regime"]
    rand_df = (
        df[df["explainer"] == "random"]
        .groupby(key_cols)[metrics]
        .median()
        .reset_index()
    )
    rows = []
    for (model_name, exp_name, regime), grp in df[df["explainer"] != "random"].groupby(["model", "explainer", "regime"]):
        exp_blk = grp.groupby(key_cols)[metrics].median().reset_index()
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
                "explainer_tier": explainer_tier(exp_name),
                "regime": regime,
                "metric": m,
                "n_blocks": int(len(sub)),
                "median_explainer": float(np.median(a)),
                "median_random": float(np.median(b)),
                "median_gain_over_random": float(np.median(diff)),
                "mean_gain_over_random": float(np.mean(diff)),
                "rank_biserial": rb,
                "p_wilcoxon": p_w,
                "beats_random_0_05": bool(p_w < 0.05 and np.median(diff) > 0),
            })
    return pd.DataFrame(rows)


def per_dataset_summary(df: pd.DataFrame, metric_cols: List[str]) -> pd.DataFrame:
    cols = [c for c in metric_cols if c in df.columns]

    def _iqr(s: pd.Series) -> float:
        clean = s.dropna()
        return float(clean.quantile(0.75) - clean.quantile(0.25)) if len(clean) else np.nan

    grouped = df.groupby(["dataset", "model", "explainer", "regime"])[cols].agg(["median", _iqr, "mean", "std"]).reset_index()
    grouped.columns = [
        f"{c[0]}_{'iqr' if c[1] == '_iqr' else c[1]}" if c[1] else c[0]
        for c in grouped.columns.to_flat_index()
    ]
    return grouped


def export_latex_tables(
    summary_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    tables_dir: Path,
    by_dataset_pairwise_df: Optional[pd.DataFrame] = None,
    vs_random_df: Optional[pd.DataFrame] = None,
    valid_frac_df: Optional[pd.DataFrame] = None,
    project_level_df: Optional[pd.DataFrame] = None,
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(tables_dir / "per_dataset_summary.csv", index=False)
    with open(tables_dir / "per_dataset_summary.tex", "w", encoding="utf-8") as f:
        f.write(summary_df.to_latex(index=False, float_format="%.4f"))

    for name, frame in [
        ("blocked_pairwise_stats", pairwise_df),
        ("blocked_pairwise_by_dataset", by_dataset_pairwise_df),
        ("explainers_vs_random", vs_random_df),
        ("baseline_valid_fraction", valid_frac_df),
        ("project_level_blocked_stats", project_level_df),
    ]:
        if frame is not None and not frame.empty:
            frame.to_csv(tables_dir / f"{name}.csv", index=False)
            with open(tables_dir / f"{name}.tex", "w", encoding="utf-8") as f:
                f.write(frame.to_latex(index=False, float_format="%.4f"))
