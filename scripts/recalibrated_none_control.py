"""
Recalibrated-`none` control (GBDTs only; TreeSHAP explainer).

Question: is "none is more faithful than class_weight/SMOTE" a real training-distribution effect,
or only a probability-scale (sigmoid) artifact?

Method: take the SAME model trained with regime `none`, shift its log-odds by log(n_neg / n_pos)
(the prior shift that class weighting / full oversampling implies), and re-run the faithfulness
audit with the SAME TreeSHAP attributions. Attributions and ranking are identical to `none`;
only the probability scale differs.
    none vs none_recal        -> pure probability-scale effect
    none_recal vs class_weight / smote -> effect of the training distribution at a matched scale

Run:  python scripts/recalibrated_none_control.py [--config configs/final.yaml] [--models xgboost lightgbm]
Output: <output_dir>/tables/recalibrated_none_control.csv (+ per-block raw CSV)
"""
import argparse
import os
import sys
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

from src.data_loader import (
    load_apachejit_blocks, load_jira_blocks, load_mlcq_blocks, filter_blocks_by_pos_rate,
)
from src.preprocessing import prepare_fold, select_minority_sample_indices
from src.models import UnifiedClassifier
from src.explainers import explain_treeshap
from src.faithfulness import dual_baseline_faithfulness
from src.stats_analysis import matched_rank_biserial


def load_all_blocks(cfg):
    d = cfg["datasets"]
    blocks = list(load_apachejit_blocks(d["apachejit"]["raw_file"], d["apachejit"]["train_ratio"], d["apachejit"]["val_ratio"]))
    blocks += list(load_jira_blocks(d["jira"]["raw_dir"], val_ratio=d["jira"]["val_ratio"]))
    m = d["mlcq"]
    blocks += list(load_mlcq_blocks(m["samples_file"], m["metrics_dir"], smells=m["smells"], n_splits=m["n_splits"],
                                    val_ratio=m["val_ratio"], tie_break_rule=m["tie_break_rule"]))
    kept, _ = filter_blocks_by_pos_rate(blocks, cfg.get("max_train_pos_rate"))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.yaml")
    ap.add_argument("--models", nargs="+", default=["xgboost", "lightgbm"])
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    xai = cfg["xai_audit"]
    out_dir = Path(cfg["output_dir"]) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = load_all_blocks(cfg)
    print(f"Blocks: {len(blocks)} | models: {args.models} | seeds: {cfg['seeds']}")

    rows = []
    for model_name in args.models:
        for block in blocks:
            idx = select_minority_sample_indices(block.y_test, max_samples=xai["max_minority_sample"], seed=42)
            if len(idx) < 2:
                continue
            for seed in cfg["seeds"]:
                fold = prepare_fold(
                    block.X_train.to_numpy(), block.y_train, block.X_val.to_numpy(), block.y_val,
                    block.X_test.to_numpy(), block.y_test, regime="none", seed=seed,
                )
                clf = UnifiedClassifier(model_name, block.feature_names, 1.0, seed, tree_params=cfg.get("tree_models")).fit(
                    fold.X_train, fold.y_train, X_val=fold.X_val, y_val=fold.y_val
                )
                shift = float(np.log(max(1, (fold.y_train == 0).sum()) / max(1, (fold.y_train == 1).sum())))

                def recal_proba(X, _clf=clf, _s=shift):
                    p = np.clip(_clf.predict_pos_proba(X), 1e-7, 1 - 1e-7)
                    return 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) + _s)))

                X_eval = fold.X_test[idx]
                attr = explain_treeshap(clf, X_eval)  # identical attributions for both variants
                for variant, fn in [("none", clf.predict_pos_proba), ("none_recal", recal_proba)]:
                    f = dual_baseline_faithfulness(
                        fn, X_eval, attr, fold.X_train_real_scaled,
                        steps=xai["deletion_steps"], empirical_draws=xai["empirical_draws"],
                        seed=seed, rank_by=xai.get("faithfulness_rank_by", "signed"),
                    )
                    rows.append({"model": model_name, "block_id": block.block_id, "seed": seed, "variant": variant,
                                 "mean_minority_prob": f["mean_minority_prob"], "norm_gap_empirical": f["norm_gap_empirical"]})
            print(f"[{model_name}] {block.block_id} done", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "recalibrated_none_control_raw.csv", index=False)

    # Add existing class_weight / smote / smote_enn (TreeSHAP) from the main results for the same blocks
    main_df = pd.concat([pd.read_csv(p) for p in sorted(Path(cfg["output_dir"]).glob("audit_*.csv"))], ignore_index=True)
    main_df = main_df[(main_df["explainer"] == "treeshap") & main_df["model"].isin(args.models)]
    ref = main_df[main_df["regime"].isin(["class_weight", "smote", "smote_enn"])].rename(columns={"regime": "variant"})
    ref = ref[["model", "block_id", "seed", "variant", "mean_minority_prob", "norm_gap_empirical"]]
    allv = pd.concat([raw, ref], ignore_index=True)

    summary, tests = [], []
    for model_name, g in allv.groupby("model"):
        piv = g.groupby(["block_id", "variant"])["norm_gap_empirical"].median().unstack()
        for v in piv.columns:
            summary.append({"model": model_name, "variant": v, "n_blocks": int(piv[v].notna().sum()),
                            "median_norm_gap_empirical": float(piv[v].median()),
                            "mean_minority_prob": float(g[g["variant"] == v]["mean_minority_prob"].mean())})
        for a, b in combinations(["none", "none_recal", "class_weight", "smote", "smote_enn"], 2):
            if a in piv and b in piv:
                d = piv[[a, b]].dropna()
                if len(d) >= 3 and not np.all(d[a] == d[b]):
                    p = float(wilcoxon(d[a], d[b])[1])
                    tests.append({"model": model_name, "a": a, "b": b, "n_blocks": len(d),
                                  "median_a": float(d[a].median()), "median_b": float(d[b].median()),
                                  "p_raw": p, "rank_biserial": matched_rank_biserial(d[a].to_numpy(), d[b].to_numpy())})
    s_df, t_df = pd.DataFrame(summary), pd.DataFrame(tests)
    s_df.to_csv(out_dir / "recalibrated_none_control.csv", index=False)
    t_df.to_csv(out_dir / "recalibrated_none_control_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== Median norm_gap_empirical (TreeSHAP) by variant ===")
    print(s_df.round(3).to_string(index=False))
    print("\n=== Paired contrasts (raw p; exploratory, no multiplicity correction) ===")
    print(t_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
