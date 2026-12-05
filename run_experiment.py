"""
Main CLI runner for the Leakage-Free Resampling-XAI Faithfulness Audit.
Supports per-block checkpointing & resume, dev/final YAML configs, and optional DIR-SMOTE.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

from src.data_loader import (
    load_apachejit_blocks,
    load_jira_blocks,
    load_mlcq_blocks,
    generate_synthetic_blocks,
)
from src.preprocessing import prepare_fold, select_minority_sample_indices
from src.models import UnifiedClassifier, evaluate_predictions
from src.explainers import (
    run_model_matched_explainers,
    explain_treeshap,
    explain_lime,
    explain_gradient_shap,
    explain_integrated_gradients,
)
from src.faithfulness import (
    dual_baseline_faithfulness,
    rank_correlation_matrix,
    perturbation_stability,
    label_randomization_sanity_check,
)


def main():
    parser = argparse.ArgumentParser(description="Run Resampling-XAI Faithfulness Audit.")
    parser.add_argument("--config", type=str, default="configs/dev.yaml")
    parser.add_argument("--dataset", type=str, choices=["apachejit", "jira", "mlcq", "synthetic"], default="synthetic")
    parser.add_argument("--model", type=str, choices=["xgboost", "lightgbm", "ft_transformer"], default="xgboost")
    parser.add_argument("--regimes", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--include-dir-smote", action="store_true", help="Include optional 5th DIR-SMOTE regime.")
    parser.add_argument("--max-blocks", type=int, default=None, help="Optional cap on number of blocks.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast end-to-end verification on synthetic blocks.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seeds = args.seeds if args.seeds else ([42] if args.smoke_test else cfg["seeds"])
    regimes = args.regimes if args.regimes else list(cfg["imbalance_regimes"])
    if (args.include_dir_smote or cfg.get("include_dir_smote", False)) and "dir_smote" not in regimes:
        regimes.append("dir_smote")

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"audit_{args.dataset}_{args.model}.csv"

    if args.smoke_test or args.dataset == "synthetic":
        blocks = generate_synthetic_blocks(n_blocks=3, random_state=42)
    elif args.dataset == "apachejit":
        dcfg = cfg["datasets"]["apachejit"]
        blocks = list(load_apachejit_blocks(dcfg["raw_file"], dcfg["train_ratio"], dcfg["val_ratio"]))
    elif args.dataset == "jira":
        dcfg = cfg["datasets"]["jira"]
        blocks = list(load_jira_blocks(dcfg["raw_dir"], val_ratio=dcfg["val_ratio"]))
    elif args.dataset == "mlcq":
        mcfg = cfg["datasets"]["mlcq"]
        blocks = list(
            load_mlcq_blocks(
                mcfg["samples_file"],
                mcfg["metrics_dir"],
                smells=mcfg["smells"],
                n_splits=mcfg["n_splits"],
                val_ratio=mcfg["val_ratio"],
                tie_break_rule=mcfg["tie_break_rule"],
            )
        )
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    if args.max_blocks is not None:
        blocks = blocks[: args.max_blocks]

    # Resume support from existing checkpoint CSV
    existing_df = pd.read_csv(out_csv) if out_csv.exists() and not args.smoke_test else pd.DataFrame()
    done_keys = set()
    if not existing_df.empty:
        for r in existing_df[["dataset", "block_id", "model", "regime", "seed"]].itertuples(index=False):
            done_keys.add((r.dataset, r.block_id, r.model, r.regime, int(r.seed)))

    xai_cfg = cfg["xai_audit"]
    max_min = 30 if args.smoke_test else xai_cfg["max_minority_sample"]
    lime_samples = 100 if args.smoke_test else xai_cfg["lime_num_samples"]
    t_run_start = time.perf_counter()

    for block in blocks:
        t_block = time.perf_counter()
        min_indices = select_minority_sample_indices(block.y_test, max_samples=max_min, seed=42)
        if len(min_indices) < 2:
            continue

        block_rows = []
        for regime in regimes:
            # Deterministic regimes need 1 seed for GBDTs (and FT-Transformer when deterministic_single_seed is enabled)
            det_single = cfg.get("deterministic_single_seed", False)
            if regime in ("none", "class_weight") and (args.model != "ft_transformer" or det_single):
                regime_seeds = [seeds[0]]
            else:
                regime_seeds = seeds

            for seed in regime_seeds:
                key = (block.dataset, block.block_id, args.model, regime, int(seed))
                if key in done_keys:
                    continue

                fold = prepare_fold(
                    block.X_train.to_numpy(), block.y_train,
                    block.X_val.to_numpy(), block.y_val,
                    block.X_test.to_numpy(), block.y_test,
                    regime=regime, seed=seed,
                )
                clf = UnifiedClassifier(
                    model_name=args.model,
                    feature_names=block.feature_names,
                    scale_pos_weight=fold.scale_pos_weight,
                    seed=seed,
                    ft_params=cfg.get("ft_transformer", {}) if args.model == "ft_transformer" else None,
                ).fit(fold.X_train, fold.y_train, X_val=fold.X_val, y_val=fold.y_val)

                y_prob = clf.predict_pos_proba(fold.X_test)
                pred_metrics = evaluate_predictions(fold.y_test, y_prob)

                X_eval = fold.X_test[min_indices]
                explanations = run_model_matched_explainers(
                    clf=clf,
                    X_train_real_scaled=fold.X_train_real_scaled,
                    X_eval=X_eval,
                    X_test_full=fold.X_test,
                    y_test_full=fold.y_test,
                    feature_names=block.feature_names,
                    lime_num_samples=lime_samples,
                    ig_n_steps=xai_cfg["ig_n_steps"],
                    ig_bg_draws=xai_cfg["ig_bg_draws"],
                    gradient_shap_samples=xai_cfg["gradient_shap_samples"],
                    n_jobs=xai_cfg["n_jobs"],
                    seed=seed,
                )

                primary_key = "treeshap" if clf.is_tree else "gradientshap"
                agreement_rho = rank_correlation_matrix(explanations[primary_key], explanations["lime"])

                # Fit ONE randomized-label model per (block, model, regime) on canonical seed and reuse across explainers
                rand_clf = None
                if xai_cfg["run_sanity_checks"] and seed == regime_seeds[0]:
                    rng_rand = np.random.default_rng(seed)
                    y_shuffled = rng_rand.permutation(fold.y_train)
                    rand_clf = UnifiedClassifier(
                        args.model, block.feature_names, fold.scale_pos_weight, seed,
                        ft_params=cfg.get("ft_transformer", {}) if args.model == "ft_transformer" else None,
                    ).fit(fold.X_train, y_shuffled, X_val=fold.X_val, y_val=fold.y_val)

                for exp_name, attr in explanations.items():
                    faith = dual_baseline_faithfulness(
                        predict_pos_proba=clf.predict_pos_proba,
                        X_eval=X_eval,
                        attributions=attr,
                        X_background=fold.X_train_real_scaled,
                        steps=xai_cfg["deletion_steps"],
                        empirical_draws=xai_cfg["empirical_draws"],
                        seed=seed,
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
                        else:
                            exp_fn = lambda x_in: explain_lime(
                                clf, fold.X_train_real_scaled, x_in, block.feature_names,
                                num_samples=lime_samples, seed=seed, n_jobs=xai_cfg["n_jobs"] if clf.is_tree else 1
                            )
                            rand_fn = lambda m, x_in: explain_lime(
                                m, fold.X_train_real_scaled, x_in, block.feature_names,
                                num_samples=lime_samples, seed=seed, n_jobs=xai_cfg["n_jobs"] if m.is_tree else 1
                            )

                        if exp_name != "lime" or seed == regime_seeds[0]:
                            stab = perturbation_stability(
                                exp_fn, X_eval, attr,
                                noise_std=xai_cfg["perturbation_noise_std"],
                                repeats=2 if args.smoke_test else xai_cfg["perturbation_repeats"],
                                seed=seed,
                            )
                        if rand_clf is not None and exp_name != "lime":
                            rand_attr = rand_fn(rand_clf, X_eval)
                            sanity_rho = rank_correlation_matrix(attr, rand_attr)

                    block_rows.append({
                        "dataset": block.dataset,
                        "block_id": block.block_id,
                        "model": args.model,
                        "regime": regime,
                        "seed": seed,
                        "explainer": exp_name,
                        "n_eval_minority": len(min_indices),
                        **pred_metrics,
                        **faith,
                        "stability_rho": stab,
                        "sanity_rand_rho": sanity_rho,
                        "cross_explainer_rho": agreement_rho,
                    })

        # Checkpoint after every block
        if block_rows:
            existing_df = pd.concat([existing_df, pd.DataFrame(block_rows)], ignore_index=True)
            existing_df.to_csv(out_csv, index=False)
            print(
                f"[CHECKPOINT] {block.block_id}: saved {len(existing_df)} total rows "
                f"to {out_csv} ({time.perf_counter() - t_block:.1f}s)"
            )

    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config_path": args.config,
        "dataset": args.dataset,
        "model": args.model,
        "regimes": regimes,
        "seeds": seeds,
        "n_blocks_requested": len(blocks),
        "total_rows": len(existing_df),
        "elapsed_seconds": round(time.perf_counter() - t_run_start, 2),
        "output_csv": str(out_csv),
    }
    meta_path = out_dir / f"run_metadata_{args.dataset}_{args.model}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[METADATA] Saved run metadata to {meta_path}")


if __name__ == "__main__":
    main()
