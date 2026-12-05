"""
Main CLI runner for the Leakage-Free Resampling-XAI Faithfulness Audit.
Supports per-block checkpointing & resume, dev/one_hour/final YAML configs,
majority-positive filtering, symmetric seeds, probability-scale-normalized dual-baseline
faithfulness, random attribution control, and optional DIR-SMOTE.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import subprocess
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
    filter_blocks_by_pos_rate,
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
)


def get_git_commit() -> str:
    """Return short git SHA for reproducibility, or 'unknown' if repo has no commits / no git."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        sha = res.stdout.strip()
        if res.returncode == 0 and sha:
            dirty = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
            return f"{sha}-dirty" if dirty else sha
    except Exception:
        pass
    return "unknown"


def main():
    parser = argparse.ArgumentParser(description="Run Resampling-XAI Faithfulness Audit.")
    parser.add_argument("--config", type=str, default="configs/dev.yaml")
    parser.add_argument("--dataset", type=str, choices=["apachejit", "jira", "mlcq", "synthetic"], default="synthetic")
    parser.add_argument("--model", type=str, choices=["xgboost", "lightgbm", "ft_transformer"], default="xgboost")
    parser.add_argument("--regimes", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--include-dir-smote", action="store_true", help="Include optional 5th DIR-SMOTE regime.")
    parser.add_argument("--max-blocks", type=int, default=None, help="Optional cap on number of blocks.")
    parser.add_argument(
        "--max-train-pos-rate",
        type=float,
        default=None,
        help="Exclude blocks whose training positive rate exceeds this threshold (overrides config).",
    )
    parser.add_argument(
        "--include-majority-positive",
        action="store_true",
        help="Disable max_train_pos_rate filtering and include majority-positive blocks.",
    )
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoint CSV and run from scratch.")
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

    max_pos_rate = None if args.include_majority_positive else (
        args.max_train_pos_rate if args.max_train_pos_rate is not None else cfg.get("max_train_pos_rate", None)
    )
    blocks, excluded_blocks = filter_blocks_by_pos_rate(blocks, max_pos_rate)
    if excluded_blocks:
        excl_str = ", ".join(f"{e['block_id']} ({e['train_pos_rate']:.1%})" for e in excluded_blocks)
        print(f"[FILTER] Excluded {len(excluded_blocks)} majority-positive blocks (> {max_pos_rate:.0%}): {excl_str}")

    if args.max_blocks is not None:
        blocks = blocks[: args.max_blocks]

    # Resume support from existing checkpoint CSV
    if out_csv.exists() and not args.smoke_test and not args.fresh:
        existing_df = pd.read_csv(out_csv)
    else:
        existing_df = pd.DataFrame()
    done_keys = set()
    if not existing_df.empty:
        for r in existing_df[["dataset", "block_id", "model", "regime", "seed"]].itertuples(index=False):
            done_keys.add((r.dataset, r.block_id, r.model, r.regime, int(r.seed)))

    xai_cfg = cfg["xai_audit"]
    max_min = 30 if args.smoke_test else xai_cfg["max_minority_sample"]
    lime_samples = 100 if args.smoke_test else xai_cfg["lime_num_samples"]
    lime_stab_max = 15 if args.smoke_test else xai_cfg.get("lime_stability_max_samples", 25)
    lime_stab_repeats = 2 if args.smoke_test else xai_cfg.get("lime_stability_repeats", 2)
    rank_by = xai_cfg.get("faithfulness_rank_by", "signed")
    det_single = cfg.get("deterministic_single_seed", False)
    tree_params = cfg.get("tree_models", {}) if args.model != "ft_transformer" else None
    ft_params = cfg.get("ft_transformer", {}) if args.model == "ft_transformer" else None
    t_run_start = time.perf_counter()

    for block in blocks:
        t_block = time.perf_counter()
        min_indices = select_minority_sample_indices(block.y_test, max_samples=max_min, seed=42)
        if len(min_indices) < 2:
            continue

        train_pos_rate = float(np.mean(block.y_train))
        test_pos_rate = float(np.mean(block.y_test))
        block_rows = []

        for regime in regimes:
            if det_single and regime in ("none", "class_weight"):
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
                    ft_params=ft_params,
                    tree_params=tree_params,
                ).fit(fold.X_train, fold.y_train, X_val=fold.X_val, y_val=fold.y_val)

                y_prob = clf.predict_pos_proba(fold.X_test)
                y_val_prob = clf.predict_pos_proba(fold.X_val) if len(fold.X_val) > 0 else None
                pred_metrics = evaluate_predictions(
                    fold.y_test, y_prob, y_val=fold.y_val, y_val_prob=y_val_prob
                )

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
                    include_random=True,
                )

                primary_key = "treeshap" if clf.is_tree else "gradientshap"
                agreement_rho = rank_correlation_matrix(explanations[primary_key], explanations["lime"])

                # Build ONE randomized sanity model per (block, model, regime) on canonical seed:
                #   - GBDTs: label randomization (no early stopping)
                #   - FT-Transformer: parameter randomization (untrained init, zero training overhead)
                is_canonical_seed = (seed == regime_seeds[0])
                rand_clf = None
                sanity_method = ""
                if xai_cfg["run_sanity_checks"] and is_canonical_seed:
                    rand_clf, sanity_method = clf.make_sanity_model(fold.X_train, fold.y_train, seed=seed)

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
                    if is_canonical_seed and exp_name in ("treeshap", "gradientshap", "ig_zero", "lime"):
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
                                num_samples=lime_samples, seed=seed,
                            )
                            rand_fn = lambda m, x_in: explain_lime(
                                m, fold.X_train_real_scaled, x_in, block.feature_names,
                                num_samples=lime_samples, seed=seed,
                            )

                        # Cap LIME stability & sanity check to a subset (saves ~30% of FT-Transformer wall time)
                        if exp_name == "lime":
                            sub_n = min(len(X_eval), lime_stab_max)
                            X_sub, attr_sub = X_eval[:sub_n], attr[:sub_n]
                            n_rep = lime_stab_repeats
                        else:
                            X_sub, attr_sub = X_eval, attr
                            n_rep = 2 if args.smoke_test else xai_cfg["perturbation_repeats"]

                        stab = perturbation_stability(
                            exp_fn, X_sub, attr_sub,
                            noise_std=xai_cfg["perturbation_noise_std"],
                            repeats=n_rep,
                            seed=seed,
                        )
                        if rand_clf is not None:
                            rand_attr = rand_fn(rand_clf, X_sub)
                            sanity_rho = rank_correlation_matrix(attr_sub, rand_attr)

                    block_rows.append({
                        "dataset": block.dataset,
                        "block_id": block.block_id,
                        "model": args.model,
                        "regime": regime,
                        "seed": seed,
                        "explainer": exp_name,
                        "n_eval_minority": len(min_indices),
                        "train_pos_rate": train_pos_rate,
                        "test_pos_rate": test_pos_rate,
                        "scale_pos_weight": fold.scale_pos_weight,
                        "n_trees_used": clf.n_trees_used,
                        **pred_metrics,
                        **faith,
                        "stability_rho": stab,
                        "sanity_rand_rho": sanity_rho,
                        "sanity_method": sanity_method if not np.isnan(sanity_rho) else "",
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
        "git_commit": get_git_commit(),
        "config_path": args.config,
        "dataset": args.dataset,
        "model": args.model,
        "regimes": regimes,
        "seeds": seeds,
        "max_train_pos_rate": max_pos_rate,
        "excluded_blocks": excluded_blocks,
        "faithfulness_rank_by": rank_by,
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
