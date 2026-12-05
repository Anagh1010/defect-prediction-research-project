"""
RQ2 (Headline) & RQ3 (Supporting) XAI Audit Metrics:
  - Vectorized Dual-Baseline Deletion AUC & Insertion AUC (mean AND empirical background draws)
  - Model & Label Randomization Sanity Checks (Adebayo-style)
  - Input-Perturbation Stability (Spearman's rho)
  - Cross-Explainer Rank Agreement (Spearman's rho)
"""
from typing import Callable, Dict, Tuple
import numpy as np
from scipy.stats import spearmanr


def _trapezoid_auc(curve: np.ndarray) -> float:
    x = np.linspace(0.0, 1.0, len(curve))
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(curve, x))
    return float(np.trapz(curve, x))


def deletion_insertion_auc(
    predict_pos_proba: Callable[[np.ndarray], np.ndarray],
    X_eval: np.ndarray,
    attributions: np.ndarray,
    X_background: np.ndarray,
    baseline_mode: str = "mean",
    steps: int = 10,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Vectorized Deletion AUC (lower is more faithful) and Insertion AUC (higher is more faithful)
    under either:
      - 'mean': replace masked features with real training feature mean
      - 'empirical': replace masked features with random empirical background draws from X_background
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

    order = np.argsort(-np.abs(attributions), axis=1)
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

    all_probes = np.vstack(del_batches + ins_batches)
    all_probs = predict_pos_proba(all_probes)

    half = n_steps * n_samples
    del_probs = all_probs[:half].reshape(n_steps, n_samples)
    ins_probs = all_probs[half:].reshape(n_steps, n_samples)

    del_curve = np.mean(del_probs, axis=1)
    ins_curve = np.mean(ins_probs, axis=1)
    return _trapezoid_auc(del_curve), _trapezoid_auc(ins_curve)


def dual_baseline_faithfulness(
    predict_pos_proba: Callable[[np.ndarray], np.ndarray],
    X_eval: np.ndarray,
    attributions: np.ndarray,
    X_background: np.ndarray,
    steps: int = 10,
    empirical_draws: int = 3,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate faithfulness strictly against real training background X_background
    (never resampled synthetic rows) using both mean and averaged empirical draws.
    """
    del_mean, ins_mean = deletion_insertion_auc(
        predict_pos_proba, X_eval, attributions, X_background, baseline_mode="mean", steps=steps, seed=seed
    )
    del_emps = []
    ins_emps = []
    for d in range(max(1, empirical_draws)):
        de, ie = deletion_insertion_auc(
            predict_pos_proba,
            X_eval,
            attributions,
            X_background,
            baseline_mode="empirical",
            steps=steps,
            seed=seed + d * 1000,
        )
        del_emps.append(de)
        ins_emps.append(ie)

    del_emp_mean = float(np.mean(del_emps))
    ins_emp_mean = float(np.mean(ins_emps))
    return {
        "del_auc_mean": del_mean,
        "ins_auc_mean": ins_mean,
        "faithfulness_gap_mean": float(ins_mean - del_mean),
        "del_auc_empirical": del_emp_mean,
        "ins_auc_empirical": ins_emp_mean,
        "faithfulness_gap_empirical": float(ins_emp_mean - del_emp_mean),
    }


def rank_correlation_matrix(attr_a: np.ndarray, attr_b: np.ndarray) -> float:
    """Mean per-instance Spearman rank correlation between two attribution matrices."""
    rhos = []
    for i in range(len(attr_a)):
        a = np.abs(attr_a[i])
        b = np.abs(attr_b[i])
        if np.all(a == a[0]) or np.all(b == b[0]):
            continue
        r, _ = spearmanr(a, b)
        if not np.isnan(r):
            rhos.append(float(r))
    return float(np.mean(rhos)) if rhos else 0.0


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
    return float(np.mean(scores))


def label_randomization_sanity_check(
    clf_factory: Callable[[], object],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_eval: np.ndarray,
    base_attr: np.ndarray,
    explain_fn: Callable[[object, np.ndarray], np.ndarray],
    seed: int = 42,
) -> float:
    """
    Train an identical model on shuffled training labels and compute Spearman rank correlation
    between real attributions and randomized-label attributions (lower correlation = passes sanity check).
    """
    rng = np.random.default_rng(seed)
    y_shuffled = rng.permutation(y_train)
    rand_clf = clf_factory()
    rand_clf.fit(X_train, y_shuffled, X_val=X_val, y_val=y_val)
    rand_attr = explain_fn(rand_clf, X_eval)
    return rank_correlation_matrix(base_attr, rand_attr)
