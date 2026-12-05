"""
Leakage-free inside-fold preprocessing:
  1. Fit Z-score StandardScaler STRICTLY on X_train_raw.
  2. Transform X_train_raw, X_val_raw, and X_test_raw using train-fitted (mu, sigma).
  3. Preserve X_train_real_scaled untouched for all XAI baselines.
  4. Apply imbalance regime STRICTLY inside the scaled training fold.
"""
from dataclasses import dataclass
import warnings
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN


@dataclass
class PreparedFold:
    X_train: np.ndarray
    y_train: np.ndarray
    X_train_real_scaled: np.ndarray
    y_train_real: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler
    scale_pos_weight: float
    regime: str
    seed: int


def _dir_smote_resample(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    DIR-SMOTE-inspired density & SHAP-guided oversampling (inspired by Malhotra et al., ASE 2026).
    1. Fit a fast reference LightGBM classifier on the scaled real training fold.
    2. Compute global normalized |TreeSHAP| feature importance weights w.
    3. Estimate local k-NN density around each real minority instance; assign higher sampling
       probability to sparser/borderline minority instances (inverse local distance density).
    4. Generate synthetic minority samples via k-NN interpolation modulated by (1 - w_norm)
       so high-SHAP features stay closer to real minority manifolds.
    IMPORTANT: Audit DIR-SMOTE with non-SHAP explainers (LIME, PermImp, IG) to avoid circularity.
    """
    import shap
    from lightgbm import LGBMClassifier

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    n_to_generate = max(0, n_neg - n_pos)

    if n_to_generate == 0 or n_pos < 2:
        return X_train.copy(), y_train.copy()

    ref_clf = LGBMClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.05,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    ref_clf.fit(X_train, y_train)
    explainer = shap.TreeExplainer(ref_clf)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer shap values output has changed")
        shap_vals = explainer.shap_values(X_train[pos_idx])
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif np.asarray(shap_vals).ndim == 3:
        shap_vals = np.asarray(shap_vals)[:, :, 1]

    feat_imp = np.mean(np.abs(shap_vals), axis=0)
    max_imp = np.max(feat_imp)
    w_norm = feat_imp / max_imp if max_imp > 0 else np.zeros_like(feat_imp)
    # High-SHAP features receive smaller interpolation perturbation to preserve explanation fidelity
    alpha_scale = 1.0 - 0.5 * w_norm

    X_pos = X_train[pos_idx]
    k = max(1, min(5, n_pos - 1))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_pos)
    dists, indices = nn.kneighbors(X_pos)
    # Local density inverse: mean distance to k nearest minority neighbors
    mean_dist = np.mean(dists[:, 1:], axis=1) + 1e-8
    inv_density = 1.0 / mean_dist
    probs = inv_density / np.sum(inv_density)

    chosen_seeds = rng.choice(n_pos, size=n_to_generate, replace=True, p=probs)
    neighbor_slots = rng.integers(1, k + 1, size=n_to_generate)
    chosen_neighbors = indices[chosen_seeds, neighbor_slots]

    lam = rng.uniform(0.0, 1.0, size=(n_to_generate, 1)) * alpha_scale[None, :]
    X_syn = X_pos[chosen_seeds] + lam * (X_pos[chosen_neighbors] - X_pos[chosen_seeds])
    y_syn = np.ones(n_to_generate, dtype=y_train.dtype)

    X_res = np.vstack([X_train, X_syn])
    y_res = np.concatenate([y_train, y_syn])
    return X_res, y_res


def prepare_fold(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_val_raw: np.ndarray,
    y_val: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    regime: str,
    seed: int = 42,
) -> PreparedFold:
    """
    Enforces exact sequence: Split -> Fit Z-Score Scaler (train) -> Resample (train) -> Output.
    """
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_te_scaled = scaler.transform(X_test_raw)

    n_neg = int((y_train == 0).sum())
    n_pos = max(1, int((y_train == 1).sum()))
    natural_ratio = n_neg / n_pos

    if regime == "none":
        X_res, y_res = X_tr_scaled.copy(), y_train.copy()
        spw = 1.0
    elif regime == "class_weight":
        X_res, y_res = X_tr_scaled.copy(), y_train.copy()
        spw = float(natural_ratio)
    elif regime == "smote":
        if n_pos < 2:
            warnings.warn(f"Too few positive samples ({n_pos}) for SMOTE; falling back to unmodified train set.")
            X_res, y_res = X_tr_scaled.copy(), y_train.copy()
        else:
            k = max(1, min(5, n_pos - 1))
            X_res, y_res = SMOTE(k_neighbors=k, random_state=seed).fit_resample(X_tr_scaled, y_train)
        spw = 1.0
    elif regime == "smote_enn":
        if n_pos < 2:
            warnings.warn(f"Too few positive samples ({n_pos}) for SMOTE-ENN; falling back to unmodified train set.")
            X_res, y_res = X_tr_scaled.copy(), y_train.copy()
        else:
            k = max(1, min(5, n_pos - 1))
            sm = SMOTE(k_neighbors=k, random_state=seed)
            X_res, y_res = SMOTEENN(smote=sm, random_state=seed).fit_resample(X_tr_scaled, y_train)
            if int((y_res == 1).sum()) < 2 or int((y_res == 0).sum()) < 2:
                warnings.warn("SMOTE-ENN removed too many samples; falling back to SMOTE.")
                X_res, y_res = sm.fit_resample(X_tr_scaled, y_train)
        spw = 1.0
    elif regime == "dir_smote":
        X_res, y_res = _dir_smote_resample(X_tr_scaled, y_train, seed=seed)
        spw = 1.0
    else:
        raise ValueError(f"Unknown imbalance regime: {regime}")

    return PreparedFold(
        X_train=X_res,
        y_train=y_res,
        X_train_real_scaled=X_tr_scaled,
        y_train_real=y_train.copy(),
        X_val=X_val_scaled,
        y_val=y_val.copy(),
        X_test=X_te_scaled,
        y_test=y_test.copy(),
        scaler=scaler,
        scale_pos_weight=spw,
        regime=regime,
        seed=seed,
    )


def select_minority_sample_indices(y_test: np.ndarray, max_samples: int = 250, seed: int = 42) -> np.ndarray:
    """Select a fixed stratified sample of real minority-class test instances (or all when fewer)."""
    min_idx = np.where(y_test == 1)[0]
    if len(min_idx) <= max_samples:
        return min_idx
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(min_idx, size=max_samples, replace=False))
