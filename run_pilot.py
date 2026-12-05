"""
Timed 1-project ApacheJIT pilot across XGBoost, LightGBM, and FT-Transformer + 4 core regimes.
Logs exact per-step wall-clock times, measures LIME noise floor (20 instances x 5 repeats)
and LIME sensitivity (500 vs 2000 vs 5000), saves results/pilot_audit.csv, and prints
projected total times for dev.yaml and final.yaml.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import time
import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

from src.data_loader import load_apachejit_blocks
from src.preprocessing import prepare_fold, select_minority_sample_indices
from src.models import UnifiedClassifier, evaluate_predictions
from src.explainers import (
    run_model_matched_explainers,
    explain_treeshap,
    explain_lime,
    explain_gradient_shap,
    explain_integrated_gradients,
    measure_lime_noise_floor,
    lime_sensitivity_check,
)
from src.faithfulness import (
    dual_baseline_faithfulness,
    rank_correlation_matrix,
    perturbation_stability,
)


def main():
    parser = argparse.ArgumentParser(description="Run 1-project ApacheJIT timed pilot.")
    parser.add_argument("--config", type=str, default="configs/dev.yaml")
    parser.add_argument("--project", type=str, default="apache/camel")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    blocks = list(
        load_apachejit_blocks(
            cfg["datasets"]["apachejit"]["raw_file"],
            train_ratio=cfg["datasets"]["apachejit"]["train_ratio"],
            val_ratio=cfg["datasets"]["apachejit"]["val_ratio"],
        )
    )
    block = next((b for b in blocks if args.project in b.block_id), blocks[0])
    print(f"Pilot Block: {block.block_id} | train={len(block.X_train)}, val={len(block.X_val)}, test={len(block.X_test)}")

    xai_cfg = cfg["xai_audit"]
    min_idx = select_minority_sample_indices(block.y_test, max_samples=xai_cfg["max_minority_sample"], seed=42)
    print(f"Selected {len(min_idx)} real minority test instances.")

    timings = []
    rows = []
    seed = 42

    for model_name in cfg["models"]:
        t_model_start = time.perf_counter()
        for regime in cfg["imbalance_regimes"]:
            fold = prepare_fold(
                block.X_train.to_numpy(), block.y_train,
                block.X_val.to_numpy(), block.y_val,
                block.X_test.to_numpy(), block.y_test,
                regime=regime, seed=seed,
            )
            t0 = time.perf_counter()
            clf = UnifiedClassifier(
                model_name=model_name,
                feature_names=block.feature_names,
                scale_pos_weight=fold.scale_pos_weight,
                seed=seed,
                ft_params=cfg.get("ft_transformer", {}) if model_name == "ft_transformer" else None,
                tree_params=cfg.get("tree_models", {}) if model_name != "ft_transformer" else None,
            ).fit(fold.X_train, fold.y_train, X_val=fold.X_val, y_val=fold.y_val)
            t_fit = time.perf_counter() - t0

            y_prob = clf.predict_pos_proba(fold.X_test)
            y_val_prob = clf.predict_pos_proba(fold.X_val) if len(fold.X_val) > 0 else None
            pm = evaluate_predictions(fold.y_test, y_prob, y_val=fold.y_val, y_val_prob=y_val_prob)
            X_eval = fold.X_test[min_idx]

            t0 = time.perf_counter()
            explanations = run_model_matched_explainers(
                clf=clf,
                X_train_real_scaled=fold.X_train_real_scaled,
                X_eval=X_eval,
                X_test_full=fold.X_test,
                y_test_full=fold.y_test,
                feature_names=block.feature_names,
                lime_num_samples=xai_cfg["lime_num_samples"],
                ig_n_steps=xai_cfg["ig_n_steps"],
                ig_bg_draws=xai_cfg["ig_bg_draws"],
                gradient_shap_samples=xai_cfg["gradient_shap_samples"],
                n_jobs=xai_cfg["n_jobs"],
                seed=seed,
                include_random=True,
            )
            t_exp = time.perf_counter() - t0

            primary_key = "treeshap" if clf.is_tree else "gradientshap"
            agree_rho = rank_correlation_matrix(explanations[primary_key], explanations["lime"])

            t0 = time.perf_counter()
            rand_clf, sanity_method = (None, "")
            if xai_cfg["run_sanity_checks"]:
                rand_clf, sanity_method = clf.make_sanity_model(fold.X_train, fold.y_train, seed=seed)

            lime_stab_max = xai_cfg.get("lime_stability_max_samples", 25)
            lime_stab_repeats = xai_cfg.get("lime_stability_repeats", 2)
            rank_by = xai_cfg.get("faithfulness_rank_by", "signed")

            for exp_name, attr in explanations.items():
                faith = dual_baseline_faithfulness(
                    predict_pos_proba=clf.predict_pos_proba,
                    X_eval=X_eval,
                    attributions=attr,
                    X_background=fold.X_train_real_scaled,
                    steps=xai_cfg["deletion_steps"],
                    empirical_draws=xai_cfg["empirical_draws"],
                    seed=seed,
                    rank_by=rank_by,
                )

                stab = np.nan
                sanity_rho = np.nan
                if exp_name in ("treeshap", "gradientshap", "ig_zero", "lime"):
                    if exp_name == "treeshap":
                        exp_fn = lambda x_in: explain_treeshap(clf, x_in)
                        rand_fn = lambda m, x_in: explain_treeshap(m, x_in)
                    elif exp_name == "gradientshap":
                        exp_fn = lambda x_in: explain_gradient_shap(
                            clf, fold.X_train_real_scaled, x_in, n_samples=xai_cfg["gradient_shap_samples"], seed=seed
                        )
                        rand_fn = lambda m, x_in: explain_gradient_shap(
                            m, fold.X_train_real_scaled, x_in, n_samples=xai_cfg["gradient_shap_samples"], seed=seed
                        )
                    elif exp_name == "ig_zero":
                        exp_fn = lambda x_in: explain_integrated_gradients(
                            clf, x_in, baseline_type="zero_standardized", n_steps=xai_cfg["ig_n_steps"], seed=seed
                        )
                        rand_fn = lambda m, x_in: explain_integrated_gradients(
                            m, x_in, baseline_type="zero_standardized", n_steps=xai_cfg["ig_n_steps"], seed=seed
                        )
                    else:  # lime
                        exp_fn = lambda x_in: explain_lime(
                            clf, fold.X_train_real_scaled, x_in, block.feature_names,
                            num_samples=xai_cfg["lime_num_samples"], seed=seed,
                        )
                        rand_fn = lambda m, x_in: explain_lime(
                            m, fold.X_train_real_scaled, x_in, block.feature_names,
                            num_samples=xai_cfg["lime_num_samples"], seed=seed,
                        )

                    if exp_name == "lime":
                        sub_n = min(len(X_eval), lime_stab_max)
                        X_sub, attr_sub = X_eval[:sub_n], attr[:sub_n]
                        n_rep = lime_stab_repeats
                    else:
                        X_sub, attr_sub = X_eval, attr
                        n_rep = xai_cfg["perturbation_repeats"]

                    stab = perturbation_stability(
                        exp_fn, X_sub, attr_sub,
                        noise_std=xai_cfg["perturbation_noise_std"],
                        repeats=n_rep,
                        seed=seed,
                    )
                    if rand_clf is not None:
                        rand_attr = rand_fn(rand_clf, X_sub)
                        sanity_rho = rank_correlation_matrix(attr_sub, rand_attr)

                rows.append({
                    "dataset": block.dataset,
                    "block_id": block.block_id,
                    "model": model_name,
                    "regime": regime,
                    "seed": seed,
                    "explainer": exp_name,
                    "n_eval_minority": len(min_idx),
                    "n_trees_used": clf.n_trees_used,
                    **pm,
                    **faith,
                    "stability_rho": stab,
                    "sanity_rand_rho": sanity_rho,
                    "sanity_method": sanity_method if not np.isnan(sanity_rho) else "",
                    "cross_explainer_rho": agree_rho,
                })
            t_audit = time.perf_counter() - t0
            print(f"  [{model_name} | {regime}] fit={t_fit:.2f}s, explain={t_exp:.2f}s, audit={t_audit:.2f}s")
            timings.append({"model": model_name, "regime": regime, "fit_s": t_fit, "explain_s": t_exp, "audit_s": t_audit})

            # LIME noise floor & sensitivity check on XGBoost + class_weight
            if model_name == "xgboost" and regime == "class_weight":
                nf = measure_lime_noise_floor(
                    clf, fold.X_train_real_scaled, X_eval, block.feature_names,
                    num_samples=xai_cfg["lime_num_samples"], repeats=5, n_instances=20, n_jobs=xai_cfg["n_jobs"]
                )
                sens = lime_sensitivity_check(
                    clf, fold.X_train_real_scaled, X_eval, block.feature_names,
                    sample_sizes=(500, 2000, 5000), n_instances=25, n_jobs=xai_cfg["n_jobs"]
                )
                print(f"  [LIME Diagnostics] noise_floor_rho={nf:.4f} | sensitivity={sens}")

        print(f"Model {model_name} total block time: {time.perf_counter() - t_model_start:.2f}s")

    out_csv = out_dir / "pilot_audit.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    t_df = pd.DataFrame(timings)
    total_block_s = t_df[["fit_s", "explain_s", "audit_s"]].sum().sum()
    print(f"\nSaved pilot results to {out_csv}")
    print(f"1-block (all 3 models x 4 regimes x 1 seed) = {total_block_s:.1f}s ({total_block_s/60:.2f} min)")
    # ~55 blocks total across ApacheJIT + JIRA + MLCQ; ~2.5x seed multiplier (1 for det, 3 for stoch)
    proj_dev_min = (total_block_s * 50 * 2.0) / 60.0
    print(f"Projected dev.yaml total across ~50 blocks: ~{proj_dev_min:.1f} min ({proj_dev_min/60:.2f} hrs)")


if __name__ == "__main__":
    main()

