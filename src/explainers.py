"""
Model-matched post-hoc explainers:
  - GBDTs (XGBoost, LightGBM): TreeSHAP + LIME + global Permutation Importance.
    Integrated Gradients is EXPLICITLY EXCLUDED for tree models (no input gradients).
  - FT-Transformer: GradientSHAP + LIME + Integrated Gradients (zero-vector standardized
    baseline cross-checked against empirical background draws).
  - ALL models: a `random` attribution control (random feature order per instance).
"""
from typing import Dict, List, Optional
import warnings
import numpy as np
import torch
from sklearn.inspection import permutation_importance

from src.faithfulness import rank_correlation_matrix


def _extract_pos_shap(vals) -> np.ndarray:
    if isinstance(vals, list):
        return np.asarray(vals[1], dtype=float)
    arr = np.asarray(vals, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def explain_treeshap(clf, X_eval: np.ndarray) -> np.ndarray:
    import shap

    if not clf.is_tree:
        raise ValueError("TreeSHAP is restricted to tree ensembles (XGBoost, LightGBM).")
    explainer = shap.TreeExplainer(clf.model)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer shap values output has changed")
        vals = explainer.shap_values(X_eval)
    return _extract_pos_shap(vals)


def explain_lime(
    clf,
    X_train_bg: np.ndarray,
    X_eval: np.ndarray,
    feature_names: List[str],
    num_samples: int = 500,
    seed: int = 42,
    n_jobs: int = 4,
    kernel_width: Optional[float] = None,
    ridge_alpha: float = 1.0,
    max_rows_per_call: int = 200_000,
    return_contributions: bool = True,
) -> np.ndarray:
    """
    Batched, instance-local LIME for continuous tabular features.

    Fits the standard LIME weighted Ridge(alpha=1) local linear surrogate around each instance
    with kernel_width = 0.75 * sqrt(d), stacking perturbations across instances into batched
    predict calls (removes per-call GPU/MPS overhead for FT-Transformer).
      - Samples AROUND THE INSTANCE (the lime library default samples around the training mean
        when discretize_continuous=False, making explanations near-global and inflating stability).
      - When `return_contributions=True` (default), converts each local slope beta_j into the
        additive feature contribution beta_j * (x_ij - mu_j) / sigma_j so LIME is on the same
        signed-contribution footing as TreeSHAP, GradientSHAP, and Integrated Gradients.
    A fixed per-instance seed (seed + i) is used across treatments so sampling noise does not
    confound treatment comparisons. `n_jobs` is kept for API compatibility and ignored.
    """
    X_eval = np.asarray(X_eval, dtype=float)
    n_eval, n_features = X_eval.shape
    if n_eval == 0:
        return np.zeros((0, n_features))
    X_bg = np.asarray(X_train_bg, dtype=float)
    mean = X_bg.mean(axis=0)
    scale = X_bg.std(axis=0)
    scale[scale == 0] = 1.0
    kw = float(kernel_width) if kernel_width else 0.75 * np.sqrt(n_features)
    eye = ridge_alpha * np.eye(n_features)

    chunk = max(1, int(max_rows_per_call) // max(1, num_samples))
    out = np.zeros((n_eval, n_features), dtype=float)
    for start in range(0, n_eval, chunk):
        idxs = range(start, min(n_eval, start + chunk))
        noises = []
        for i in idxs:
            z = np.random.default_rng(seed + i).standard_normal((num_samples, n_features))
            z[0] = 0.0  # first row is the instance itself (as in LIME)
            noises.append(z)
        probes = np.vstack([X_eval[i] + z * scale for i, z in zip(idxs, noises)])
        preds = np.asarray(clf.predict_pos_proba(probes), dtype=float)
        for j, (i, z) in enumerate(zip(idxs, noises)):
            y = preds[j * num_samples : (j + 1) * num_samples]
            d = np.sqrt(np.sum(z * z, axis=1))
            w = np.sqrt(np.exp(-(d ** 2) / kw ** 2))
            w_sum = w.sum()
            # Weighted ridge with unpenalised intercept (same as sklearn Ridge(sample_weight=w))
            z_mean = (w[:, None] * z).sum(axis=0) / w_sum
            y_mean = float((w * y).sum() / w_sum)
            zc = z - z_mean
            yc = y - y_mean
            A = (zc * w[:, None]).T @ zc + eye
            b = (zc * w[:, None]).T @ yc
            beta = np.linalg.solve(A, b)
            out[i] = beta * ((X_eval[i] - mean) / scale) if return_contributions else beta
    return out


def explain_random(X_eval: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Random-attribution CONTROL: i.i.d. Gaussian scores per instance (a random feature order).
    Any explainer must beat this on deletion/insertion; otherwise the metric is not measuring
    local faithfulness.
    """
    return np.random.default_rng(seed + 7_919).standard_normal(np.asarray(X_eval).shape)


def _run_captum_with_cpu_fallback(captum_fn, module: torch.nn.Module, device: torch.device):
    try:
        return captum_fn(module, device)
    except Exception:
        if device.type == "cpu":
            raise
        cpu_dev = torch.device("cpu")
        module.to(cpu_dev)
        try:
            return captum_fn(module, cpu_dev)
        finally:
            module.to(device)


def explain_gradient_shap(
    clf,
    X_train_bg: np.ndarray,
    X_eval: np.ndarray,
    n_samples: int = 50,
    seed: int = 42,
) -> np.ndarray:
    """GPU/MPS-accelerated GradientSHAP for FT-Transformer via Captum."""
    from captum.attr import GradientShap

    if clf.is_tree:
        raise ValueError("GradientSHAP is restricted to differentiable FT-Transformer models.")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    bg_n = min(100, len(X_train_bg))
    bg_idx = rng.choice(len(X_train_bg), size=bg_n, replace=False)
    X_bg = X_train_bg[bg_idx]

    ft_wrapper = clf.model
    module = ft_wrapper.torch_module
    module.eval()

    def _compute(mod, dev):
        gs = GradientShap(mod)
        bg_t = torch.tensor(X_bg, dtype=torch.float32, device=dev)
        chunks = []
        for start in range(0, len(X_eval), 32):
            x_t = torch.tensor(X_eval[start : start + 32], dtype=torch.float32, device=dev)
            attrs = gs.attribute(x_t, baselines=bg_t, n_samples=n_samples, stdevs=0.05)
            chunks.append(attrs.detach().cpu().numpy())
        return np.vstack(chunks)

    return _run_captum_with_cpu_fallback(_compute, module, ft_wrapper.device)


def explain_integrated_gradients(
    clf,
    X_eval: np.ndarray,
    baseline_type: str = "zero_standardized",
    X_bg: Optional[np.ndarray] = None,
    n_steps: int = 32,
    bg_draws: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """
    Integrated Gradients strictly for FT-Transformer via Captum.
    baseline_type:
      - 'zero_standardized': zero vector on z-score standardized features (= training feature mean)
      - 'empirical_background': expected IG averaged across bg_draws real rows from X_bg
    """
    from captum.attr import IntegratedGradients

    if clf.is_tree:
        raise ValueError("Integrated Gradients cannot be applied to tree models (no input gradients).")

    ft_wrapper = clf.model
    module = ft_wrapper.torch_module
    module.eval()

    if baseline_type == "zero_standardized":
        def _compute(mod, dev):
            ig = IntegratedGradients(mod)
            x_t = torch.tensor(X_eval, dtype=torch.float32, device=dev)
            base_t = torch.zeros_like(x_t)
            attrs = ig.attribute(x_t, baselines=base_t, n_steps=n_steps, internal_batch_size=256)
            return attrs.detach().cpu().numpy()

        return _run_captum_with_cpu_fallback(_compute, module, ft_wrapper.device)

    elif baseline_type == "empirical_background":
        if X_bg is None or len(X_bg) == 0:
            raise ValueError("X_bg is required for empirical_background IG baseline.")
        rng = np.random.default_rng(seed)
        draw_idx = rng.choice(len(X_bg), size=min(bg_draws, len(X_bg)), replace=False)

        def _compute(mod, dev):
            ig = IntegratedGradients(mod)
            x_t = torch.tensor(X_eval, dtype=torch.float32, device=dev)
            acc = np.zeros_like(X_eval, dtype=float)
            for idx in draw_idx:
                b_row = torch.tensor(X_bg[idx], dtype=torch.float32, device=dev).unsqueeze(0).expand_as(x_t)
                attrs = ig.attribute(x_t, baselines=b_row, n_steps=n_steps, internal_batch_size=256)
                acc += attrs.detach().cpu().numpy()
            return acc / len(draw_idx)

        return _run_captum_with_cpu_fallback(_compute, module, ft_wrapper.device)

    raise ValueError(f"Unknown IG baseline_type: {baseline_type}")


def explain_permutation_importance(clf, X_test: np.ndarray, y_test: np.ndarray, seed: int = 42) -> np.ndarray:
    """Global non-SHAP attribution vector (used to cross-check optional DIR-SMOTE without circularity)."""
    res = permutation_importance(
        clf.model if clf.is_tree else clf,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=seed,
        n_jobs=4 if clf.is_tree else 1,
    )
    return res.importances_mean


def run_model_matched_explainers(
    clf,
    X_train_real_scaled: np.ndarray,
    X_eval: np.ndarray,
    X_test_full: np.ndarray,
    y_test_full: np.ndarray,
    feature_names: List[str],
    lime_num_samples: int = 500,
    ig_n_steps: int = 32,
    ig_bg_draws: int = 10,
    gradient_shap_samples: int = 50,
    n_jobs: int = 4,
    seed: int = 42,
    include_perm_importance: bool = True,
    include_random: bool = True,
) -> Dict[str, np.ndarray]:
    """Dispatch strictly compatible explainers per model paradigm (+ random control)."""
    explanations: Dict[str, np.ndarray] = {}
    if clf.is_tree:
        explanations["treeshap"] = explain_treeshap(clf, X_eval)
        explanations["lime"] = explain_lime(
            clf,
            X_train_real_scaled,
            X_eval,
            feature_names,
            num_samples=lime_num_samples,
            seed=seed,
            n_jobs=n_jobs,
        )
        if include_perm_importance:
            perm_vec = explain_permutation_importance(clf, X_test_full, y_test_full, seed=seed)
            explanations["perm_importance"] = np.tile(perm_vec, (len(X_eval), 1))
    else:
        explanations["gradientshap"] = explain_gradient_shap(
            clf, X_train_real_scaled, X_eval, n_samples=gradient_shap_samples, seed=seed
        )
        explanations["lime"] = explain_lime(
            clf,
            X_train_real_scaled,
            X_eval,
            feature_names,
            num_samples=lime_num_samples,
            seed=seed,
            n_jobs=1,
        )
        explanations["ig_zero"] = explain_integrated_gradients(
            clf, X_eval, baseline_type="zero_standardized", n_steps=ig_n_steps, seed=seed
        )
        explanations["ig_bg"] = explain_integrated_gradients(
            clf,
            X_eval,
            baseline_type="empirical_background",
            X_bg=X_train_real_scaled,
            n_steps=ig_n_steps,
            bg_draws=ig_bg_draws,
            seed=seed,
        )
    if include_random:
        explanations["random"] = explain_random(X_eval, seed=seed)
    return explanations


def measure_lime_noise_floor(
    clf,
    X_train_real_scaled: np.ndarray,
    X_eval: np.ndarray,
    feature_names: List[str],
    num_samples: int = 500,
    repeats: int = 5,
    n_instances: int = 20,
    n_jobs: int = 4,
    base_seed: int = 1000,
) -> float:
    """Measure LIME's own run-to-run variation across repeated random seeds."""
    sub = X_eval[: min(n_instances, len(X_eval))]
    runs = [
        explain_lime(
            clf,
            X_train_real_scaled,
            sub,
            feature_names,
            num_samples=num_samples,
            seed=base_seed + r * 1000,
            n_jobs=n_jobs,
        )
        for r in range(repeats)
    ]
    rhos = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            rhos.append(rank_correlation_matrix(runs[i], runs[j]))
    return float(np.mean(rhos)) if rhos else 1.0


def lime_sensitivity_check(
    clf,
    X_train_real_scaled: np.ndarray,
    X_eval: np.ndarray,
    feature_names: List[str],
    sample_sizes: tuple = (500, 2000, 5000),
    n_instances: int = 25,
    n_jobs: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """Compare smaller LIME sample budgets against 5000-sample reference attributions."""
    sub = X_eval[: min(n_instances, len(X_eval))]
    attrs = {
        ns: explain_lime(
            clf,
            X_train_real_scaled,
            sub,
            feature_names,
            num_samples=ns,
            seed=seed,
            n_jobs=n_jobs,
        )
        for ns in sample_sizes
    }
    ref_size = max(sample_sizes)
    ref_attr = attrs[ref_size]
    return {
        f"lime_{ns}_vs_{ref_size}_rho": rank_correlation_matrix(attrs[ns], ref_attr)
        for ns in sample_sizes
        if ns != ref_size
    }
