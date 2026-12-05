"""
Validate the custom batched instance-local explain_lime() against the official
lime.lime_tabular.LimeTabularExplainer(discretize_continuous=False, sample_around_instance=True),
and re-measure sample-size convergence (500 / 1000 / 2000 vs 5000) and run-to-run noise floor
on a real benchmark block (apache/camel, XGBoost class_weight).

Exports results/final/tables/lime_validation.csv for the thesis appendix.
"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import yaml
from lime.lime_tabular import LimeTabularExplainer

from src.data_loader import load_apachejit_blocks
from src.preprocessing import prepare_fold, select_minority_sample_indices
from src.models import UnifiedClassifier
from src.explainers import explain_lime, measure_lime_noise_floor, lime_sensitivity_check
from src.faithfulness import rank_correlation_matrix


def run_official_lime(clf, X_bg, X_eval, feature_names, num_samples=2000, seed=42):
    out = np.zeros_like(X_eval, dtype=float)
    n_features = len(feature_names)
    for i in range(len(X_eval)):
        exp_obj = LimeTabularExplainer(
            training_data=X_bg,
            feature_names=feature_names,
            class_names=["clean", "positive"],
            mode="classification",
            discretize_continuous=False,
            sample_around_instance=True,
            random_state=seed + i,
        )
        e = exp_obj.explain_instance(
            X_eval[i],
            clf.predict_proba,
            num_features=n_features,
            num_samples=num_samples,
        )
        for idx, weight in e.local_exp.get(1, []):
            out[i, idx] = weight
    return out


def main():
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/final.yaml").read_text())
    blocks = list(load_apachejit_blocks(str(PROJECT_ROOT / cfg["datasets"]["apachejit"]["raw_file"])))
    block = next(b for b in blocks if "camel" in b.block_id)

    fold = prepare_fold(
        block.X_train.to_numpy(), block.y_train,
        block.X_val.to_numpy(), block.y_val,
        block.X_test.to_numpy(), block.y_test,
        regime="class_weight", seed=42,
    )
    clf = UnifiedClassifier(
        "xgboost", block.feature_names, fold.scale_pos_weight, seed=42, tree_params=cfg.get("tree_models")
    ).fit(fold.X_train, fold.y_train, X_val=fold.X_val, y_val=fold.y_val)

    min_idx = select_minority_sample_indices(fold.y_test, max_samples=50, seed=42)
    X_eval = fold.X_test[min_idx[:25]]

    # 1. Parity check: custom batched LIME slopes vs official lime package (both sample_around_instance=True)
    custom_slopes = explain_lime(
        clf, fold.X_train_real_scaled, X_eval, block.feature_names,
        num_samples=2000, seed=42, return_contributions=False,
    )
    official_slopes = run_official_lime(
        clf, fold.X_train_real_scaled, X_eval, block.feature_names, num_samples=2000, seed=42
    )
    parity_abs_rho = rank_correlation_matrix(custom_slopes, official_slopes, use_abs=True)
    parity_signed_rho = rank_correlation_matrix(custom_slopes, official_slopes, use_abs=False)

    # 2. Sample-size convergence (500, 1000, 2000 vs 5000 reference) for our contribution-scaled LIME
    sens = lime_sensitivity_check(
        clf, fold.X_train_real_scaled, X_eval, block.feature_names,
        sample_sizes=(500, 1000, 2000, 5000), n_instances=25, seed=42,
    )

    # 3. Noise floor at num_samples=2000 (5 repeated seeds x 20 instances)
    nf_2000 = measure_lime_noise_floor(
        clf, fold.X_train_real_scaled, X_eval, block.feature_names,
        num_samples=2000, repeats=5, n_instances=20, base_seed=1000,
    )

    rows = [
        {"check": "custom_vs_official_lime_abs_spearman", "value": parity_abs_rho, "notes": "25 instances, 2000 samples, sample_around_instance=True (raw slopes)"},
        {"check": "custom_vs_official_lime_signed_spearman", "value": parity_signed_rho, "notes": "25 instances, 2000 samples, signed slope rank correlation"},
        {"check": "lime_noise_floor_2000_samples", "value": nf_2000, "notes": "5 random seeds x 20 instances (pairwise Spearman)"},
    ]
    for k, v in sens.items():
        rows.append({"check": k, "value": v, "notes": "25 instances vs 5000-sample reference"})

    out_df = pd.DataFrame(rows)
    out_dir = PROJECT_ROOT / "results/final/tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "lime_validation.csv", index=False)
    print("\n=== Custom Instance-Local LIME Validation (apache/camel, XGBoost class_weight) ===")
    print(out_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
