"""
RQ2 (Headline) & RQ3 (Supporting) XAI Audit Metrics:
  - Vectorized Dual-Baseline Deletion AUC & Insertion AUC (mean AND empirical background draws)
  - Probability-scale-normalized curves (norm_*): each mean curve is rescaled between f(baseline)
    and f(x), so regimes that merely shift predicted probabilities up/down (class weighting, SMOTE)
    are not mistaken for more/less faithful explanations.
  - Model & Label Randomization Sanity Checks (Adebayo-style)
  - Input-Perturbation Stability (Spearman's rho)
  - Cross-Explainer Rank Agreement (Spearman's rho)
"""
from typing import Any, Callable, Dict
import numpy as np
from scipy.stats import spearmanr

# If mean f(x) - mean f(baseline) is smaller than this, the normalized curve is undefined (NaN):
# masking features does not move the model at all, so there is nothing to attribute.
MIN_NORM_DENOM = 0.02


def _trapezoid_auc(curve: np.ndarray) -> float:
    x = np.linspace(0.0, 1.0, len(curve))
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz_fn(curve, x))


def feature_order(attributions: np.ndarray, rank_by: str = "signed") -> np.ndarray:
    """
    Per-instance feature order, most important first.
      - 'signed' (default): largest POSITIVE (pro-minority-class) evidence first. Deleting the top
        features then removes evidence FOR the bug/smell, which is what deletion/insertion test.
      - 'abs': largest |attribution| first (old behaviour; mixes pro- and contra-evidence).
    """
    if rank_by == "signed":
        return np.argsort(-attributions, axis=1, kind="stable")
    if rank_by == "abs":
        return np.argsort(-np.abs(attributions), axis=1, kind="stable")
    raise ValueError(f"Unknown rank_by: {rank_by}")


def deletion_insertion_curves(
    predict_pos_proba: Callable[[np.ndarray], np.ndarray],
    X_eval: np.ndarray,
    attributions: np.ndarray,
    X_background: np.ndarray,
    baseline_mode: str = "mean",
    steps: int = 10,
    seed: int = 42,
    rank_by: str = "signed",
) -> Dict[str, Any]:
    """
    Vectorized deletion & insertion curves (mean over instances) under either:
      - 'mean': replace masked features with real training feature mean
      - 'empirical': replace masked features with one random real training row per instance
    Stacks all (n_steps * n_samples) deletion and insertion probes into one batch call.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = X_eval.shape
    step_counts = np.unique(np.linspace(0, n_features, steps + 1, dtype=int))
    n_steps = len(step_counts)

    if baseline_mode == "mean":
        base_matrix = np.tile(np.mean(X_background, axis=0), (n_samples, 1))
    elif baseline_mode == "empirical":
        bg_idx = rng.integers(0, len(X_background), size=n_samples)
        base_matrix = X_background[bg_idx].copy()
    else:
        raise ValueError(f"Unknown baseline_mode: {baseline_mode}")

    order = feature_order(attributions, rank_by=rank_by)
    rows = np.arange(n_samples)[:, None]

    del_batches = []
    ins_batches = []
    for k in step_counts:
        X_del = X_eval.copy()
        X_ins = base_matrix.copy()
        if k > 0:
            top_k = order[:, :k]
            X_del[rows, top_k] = base_matrix[rows, top_k]
            X_ins[rows, top_k] = X_eval[rows, top_k]
        del_batches.append(X_del)
        ins_batches.append(X_ins)

    all_probs = np.asarray(predict_pos_proba(np.vstack(del_batches + ins_batches)), dtype=float)
    half = n_steps * n_samples
    del_probs = all_probs[:half].reshape(n_steps, n_samples)
    ins_probs = all_probs[half:].reshape(n_steps, n_samples)
    return {
        "del_curve": del_probs.mean(axis=1),
        "ins_curve": ins_probs.mean(axis=1),
        "p_x": float(del_probs[0].mean()),       # f(x): nothing deleted
        "p_base": float(ins_probs[0].mean()),    # f(baseline): nothing inserted
    }


def _curve_metrics(curves: Dict[str, Any]) -> Dict[str, float]:
    del_auc = _trapezoid_auc(curves["del_curve"])
    ins_auc = _trapezoid_auc(curves["ins_curve"])
    p_x, p_b = curves["p_x"], curves["p_base"]
    denom = p_x - p_b
    if denom >= MIN_NORM_DENOM:
        # Both curves are linear in probability, so normalization is an affine rescale:
        #   norm_curve = (curve - f(baseline)) / (f(x) - f(baseline))
        n_del = (del_auc - p_b) / denom
        n_ins = (ins_auc - p_b) / denom
    else:
        n_del = n_ins = np.nan
    return {
        "del_auc": del_auc,
        "ins_auc": ins_auc,
        "gap": ins_auc - del_auc,
        "norm_del_auc": n_del,
        "norm_ins_auc": n_ins,
        "norm_gap": n_ins - n_del,
        "p_x": p_x,
        "p_base": p_b,
    }


def deletion_insertion_auc(
    predict_pos_proba: Callable[[np.ndarray], np.ndarray],
    X_eval: np.ndarray,
    attributions: np.ndarray,
    X_background: np.ndarray,
    baseline_mode: str = "mean",
    steps: int = 10,
    seed: int = 42,
    rank_by: str = "signed",
):
    """Raw (Deletion AUC, Insertion AUC). Kept for backwards compatibility with tests/notebooks."""
    m = _curve_metrics(
        deletion_insertion_curves(
            predict_pos_proba, X_eval, attributions, X_background, baseline_mode, steps, seed, rank_by
        )
    )
    return m["del_auc"], m["ins_auc"]


def dual_baseline_faithfulness(
    predict_pos_proba: Callable[[np.ndarray], np.ndarray],
    X_eval: np.ndarray,
    attributions: np.ndarray,
    X_background: np.ndarray,
    steps: int = 10,
    empirical_draws: int = 3,
    seed: int = 42,
    rank_by: str = "signed",
) -> Dict[str, float]:
    """
    Evaluate faithfulness strictly against real training background X_background
    (never resampled synthetic rows) using both mean and averaged empirical draws.
    Reports raw AND probability-scale-normalized metrics for BOTH baselines, plus the mean
    predicted minority probability f(x) and baseline probability f(b) so scale shifts are visible.
    """
    mean_m = _curve_metrics(
        deletion_insertion_curves(
            predict_pos_proba, X_eval, attributions, X_background, "mean", steps, seed, rank_by
        )
    )
    emp_ms = [
        _curve_metrics(
            deletion_insertion_curves(
                predict_pos_proba, X_eval, attributions, X_background, "empirical", steps,
                seed + d * 1000, rank_by,
            )
        )
        for d in range(max(1, empirical_draws))
    ]

    def _avg(key: str) -> float:
        vals = np.array([m[key] for m in emp_ms], dtype=float)
        return float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else np.nan

    return {
        "mean_minority_prob": mean_m["p_x"],
        "del_auc_mean": mean_m["del_auc"],
        "ins_auc_mean": mean_m["ins_auc"],
        "faithfulness_gap_mean": mean_m["gap"],
        "norm_del_auc_mean": mean_m["norm_del_auc"],
        "norm_ins_auc_mean": mean_m["norm_ins_auc"],
        "norm_gap_mean": mean_m["norm_gap"],
        "baseline_prob_mean": mean_m["p_base"],
        "del_auc_empirical": _avg("del_auc"),
        "ins_auc_empirical": _avg("ins_auc"),
        "faithfulness_gap_empirical": _avg("gap"),
        "norm_del_auc_empirical": _avg("norm_del_auc"),
        "norm_ins_auc_empirical": _avg("norm_ins_auc"),
        "norm_gap_empirical": _avg("norm_gap"),
        "baseline_prob_empirical": _avg("p_base"),
    }


def rank_correlation_matrix(attr_a: np.ndarray, attr_b: np.ndarray, use_abs: bool = True) -> float:
    """
    Mean per-instance Spearman rank correlation between two attribution matrices.
    Returns NaN (NOT 0.0) when no instance has a defined correlation, e.g. a degenerate constant
    explanation -- returning 0 would make a broken randomized model look like a sanity-check pass.
    """
    rhos = []
    for i in range(len(attr_a)):
        a = np.abs(attr_a[i]) if use_abs else np.asarray(attr_a[i])
        b = np.abs(attr_b[i]) if use_abs else np.asarray(attr_b[i])
        if np.all(a == a[0]) or np.all(b == b[0]):
            continue
        res = spearmanr(a, b)
        r = float(np.asarray(res[0]).item())
        if not np.isnan(r):
            rhos.append(r)
    return float(np.mean(rhos)) if rhos else np.nan


def perturbation_stability(
    explain_fn: Callable[[np.ndarray], np.ndarray],
    X_eval: np.ndarray,
    base_attr: np.ndarray,
    noise_std: float = 0.05,
    repeats: int = 3,
    seed: int = 42,
) -> float:
    """Mean Spearman rank stability under small Gaussian input perturbations."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(repeats):
        X_noisy = X_eval + rng.normal(0.0, noise_std, size=X_eval.shape)
        noisy_attr = explain_fn(X_noisy)
        scores.append(rank_correlation_matrix(base_attr, noisy_attr))
    scores = np.array(scores, dtype=float)
    return float(np.nanmean(scores)) if np.any(~np.isnan(scores)) else np.nan


def label_randomization_sanity_check(
    clf_factory: Callable[[], Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_eval: np.ndarray,
    base_attr: np.ndarray,
    explain_fn: Callable[[Any, np.ndarray], np.ndarray],
    seed: int = 42,
) -> float:
    """
    Train an identical model on shuffled training labels and compute Spearman rank correlation
    between real attributions and randomized-label attributions (lower correlation = passes sanity check).
    (The main pipeline uses UnifiedClassifier.make_sanity_model; this helper is kept for notebooks.)
    """
    rng = np.random.default_rng(seed)
    y_shuffled = rng.permutation(y_train)
    rand_clf = clf_factory()
    rand_clf.fit(X_train, y_shuffled, X_val=X_val, y_val=y_val)
    rand_attr = explain_fn(rand_clf, X_eval)
    return rank_correlation_matrix(base_attr, rand_attr)
