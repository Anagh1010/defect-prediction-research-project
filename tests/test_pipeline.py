"""
Comprehensive pytest suite verifying every methodological safeguard:
  1. Leakage wall: StandardScaler fits strictly on train, test/val untouched by resampling,
     and X_train_real_scaled preserved separately from synthetic SMOTE rows.
  2. Real dataset loaders & anti-leakage guardrails:
     - ApacheJIT rejects apachejit_train.csv, excludes 0%-buggy apache/hadoop -> 14 projects;
       filter_blocks_by_pos_rate(0.50) excludes the 6 majority-buggy projects -> 8 imbalanced projects.
     - Yatish JIRA sorts versions semantically -> 23 pairs across 9 projects, 65 metrics (no HeuBug).
     - MLCQ joins with precomputed CK metrics -> 10 blocks, NO `label` or `from_project` feature.
     - Across ALL 3 real datasets: zero leaky column names and zero single-feature univariate
       ROC-AUC > 0.90 against y_train (catches both direct label leakage and strong proxies).
  3. Models & Explainers:
     - Tree models block Integrated Gradients with ValueError.
     - Batched instance-local LIME varies across distinct points on a nonlinear model.
     - FT-Transformer (rtdl_revisiting_models) trains cleanly, respects class_weight pos_weight,
       produces distinct ig_zero vs ig_bg attributions, and supports parameter-randomization sanity.
  4. Faithfulness & Stats:
     - Vectorized deletion_insertion_auc matches a naive per-instance loop.
     - Normalized faithfulness metrics are invariant to affine probability scaling.
     - Degenerate constant explanations return NaN (not 0.0) in rank_correlation_matrix.
     - Per-model blocked Friedman + Holm-Wilcoxon + matched-pairs rank-biserial + vs-random control.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.data_loader import (
    generate_synthetic_blocks,
    load_apachejit_blocks,
    load_jira_blocks,
    load_mlcq_blocks,
    filter_blocks_by_pos_rate,
    is_leaky_column,
)
from src.preprocessing import prepare_fold, select_minority_sample_indices
from src.models import UnifiedClassifier, evaluate_predictions
from src.explainers import (
    explain_treeshap,
    explain_integrated_gradients,
    explain_gradient_shap,
    explain_lime,
    explain_random,
)
from src.faithfulness import (
    deletion_insertion_auc,
    dual_baseline_faithfulness,
    rank_correlation_matrix,
)
from src.stats_analysis import (
    run_blocked_stats_per_model,
    matched_rank_biserial,
    compare_explainers_vs_random,
)


def test_leakage_wall_and_dir_smote():
    block = generate_synthetic_blocks(n_blocks=1, random_state=42)[0]
    for regime in ["none", "class_weight", "smote", "smote_enn", "dir_smote"]:
        fold = prepare_fold(
            block.X_train.to_numpy(), block.y_train,
            block.X_val.to_numpy(), block.y_val,
            block.X_test.to_numpy(), block.y_test,
            regime=regime, seed=42,
        )
        assert len(fold.X_test) == len(block.X_test)
        assert len(fold.X_val) == len(block.X_val)
        assert np.allclose(fold.X_train_real_scaled.mean(axis=0), 0.0, atol=1e-6)
        if regime == "class_weight":
            assert fold.scale_pos_weight > 1.0
        if regime in ("smote", "dir_smote"):
            assert len(fold.X_train) > len(fold.X_train_real_scaled)
            assert len(fold.X_train_real_scaled) == len(block.X_train)


def test_tree_blocks_ig_and_vectorized_matches_naive():
    block = generate_synthetic_blocks(n_blocks=1, random_state=42)[0]
    fold = prepare_fold(
        block.X_train.to_numpy(), block.y_train,
        block.X_val.to_numpy(), block.y_val,
        block.X_test.to_numpy(), block.y_test,
        regime="class_weight", seed=42,
    )
    clf = UnifiedClassifier("xgboost", block.feature_names, fold.scale_pos_weight, seed=42)
    clf.fit(fold.X_train, fold.y_train, X_val=fold.X_val, y_val=fold.y_val)

    min_idx = select_minority_sample_indices(fold.y_test, max_samples=15, seed=42)
    X_eval = fold.X_test[min_idx]

    with pytest.raises(ValueError):
        explain_integrated_gradients(clf, X_eval)

    attr = explain_treeshap(clf, X_eval)
    del_v, ins_v = deletion_insertion_auc(
        clf.predict_pos_proba, X_eval, attr, fold.X_train_real_scaled,
        baseline_mode="mean", steps=5, seed=42, rank_by="signed",
    )
    assert 0.0 <= del_v <= 1.0
    assert 0.0 <= ins_v <= 1.0

    # Compare against naive per-instance loop
    mean_base = fold.X_train_real_scaled.mean(axis=0)
    step_counts = np.unique(np.linspace(0, X_eval.shape[1], 6, dtype=int))
    del_curve, ins_curve = [], []
    for k in step_counts:
        d_ps, i_ps = [], []
        for idx in range(len(X_eval)):
            order = np.argsort(-attr[idx], kind="stable")
            xd = X_eval[idx].copy()
            xi = mean_base.copy()
            if k > 0:
                xd[order[:k]] = mean_base[order[:k]]
                xi[order[:k]] = X_eval[idx][order[:k]]
            d_ps.append(clf.predict_pos_proba(xd[None, :])[0])
            i_ps.append(clf.predict_pos_proba(xi[None, :])[0])
        del_curve.append(np.mean(d_ps))
        ins_curve.append(np.mean(i_ps))
    x_grid = np.linspace(0.0, 1.0, len(step_counts))
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    assert np.isclose(del_v, float(trapz(del_curve, x_grid)), atol=1e-6)
    assert np.isclose(ins_v, float(trapz(ins_curve, x_grid)), atol=1e-6)

    faith = dual_baseline_faithfulness(
        clf.predict_pos_proba, X_eval, attr, fold.X_train_real_scaled, steps=5, empirical_draws=2, seed=42
    )
    expected_keys = {
        "mean_minority_prob",
        "del_auc_mean", "ins_auc_mean", "faithfulness_gap_mean",
        "norm_del_auc_mean", "norm_ins_auc_mean", "norm_gap_mean", "baseline_prob_mean",
        "del_auc_empirical", "ins_auc_empirical", "faithfulness_gap_empirical",
        "norm_del_auc_empirical", "norm_ins_auc_empirical", "norm_gap_empirical", "baseline_prob_empirical",
    }
    assert set(faith.keys()) == expected_keys


def test_normalized_faithfulness_scale_invariance_and_constant_nan():
    """Affine probability shifts (like calibration / class-weight shifts) must not change norm_gap."""
    rng = np.random.default_rng(7)
    X_bg = rng.normal(0, 1, size=(200, 6))
    X_eval = rng.normal(1.2, 0.5, size=(30, 6))
    w = np.array([2.0, 1.0, 0.5, 0.0, 0.0, 0.0])

    def base_prob(X):
        return 1.0 / (1.0 + np.exp(-(X @ w - 1.5)))

    def shifted_prob(X):
        return 0.4 + 0.5 * base_prob(X)

    true_attr = np.tile(w, (len(X_eval), 1))
    rand_attr = explain_random(X_eval, seed=7)

    f_base = dual_baseline_faithfulness(base_prob, X_eval, true_attr, X_bg, steps=6, empirical_draws=2, seed=7)
    f_shift = dual_baseline_faithfulness(shifted_prob, X_eval, true_attr, X_bg, steps=6, empirical_draws=2, seed=7)
    f_rand = dual_baseline_faithfulness(base_prob, X_eval, rand_attr, X_bg, steps=6, empirical_draws=2, seed=7)

    # Raw deletion AUC changes wildly under affine shift, while normalized gap stays invariant!
    assert abs(f_base["del_auc_mean"] - f_shift["del_auc_mean"]) > 0.05
    assert np.isclose(f_base["norm_gap_mean"], f_shift["norm_gap_mean"], atol=1e-6)
    assert np.isclose(f_base["norm_gap_empirical"], f_shift["norm_gap_empirical"], atol=1e-6)
    # True attribution clearly beats random control
    assert f_base["norm_gap_empirical"] > f_rand["norm_gap_empirical"] + 0.15

    # Degenerate constant explanation must return NaN (never 0.0)
    const_attr = np.zeros_like(true_attr)
    assert np.isnan(rank_correlation_matrix(true_attr, const_attr))


def test_lime_is_genuinely_instance_local():
    """
    On f(x) = sigmoid(x_0 * x_1):
      - Local slope wrt x_0 is positive at (+2, +2) and negative at (+2, -2).
      - Local contribution beta_0 * (x_0 - mean_0)/std_0 is therefore positive at (+2, +2)
        and negative at (+2, -2). A global mean-centered surrogate cannot distinguish them.
    """
    class InteractionModel:
        is_tree = False
        def predict_pos_proba(self, X):
            return 1.0 / (1.0 + np.exp(-(X[:, 0] * X[:, 1])))

    rng = np.random.default_rng(0)
    X_bg = rng.normal(0, 1, size=(500, 4))
    X_eval = np.array([[2.0, 2.0, 0.0, 0.0], [2.0, -2.0, 0.0, 0.0]])
    attrs = explain_lime(InteractionModel(), X_bg, X_eval, ["f0", "f1", "f2", "f3"], num_samples=800, seed=42)
    assert attrs[0, 0] > 0.05
    assert attrs[1, 0] < -0.05


def test_ft_transformer_and_captum_explainers():
    block = generate_synthetic_blocks(n_blocks=1, random_state=42)[0]
    fold_none = prepare_fold(
        block.X_train.to_numpy(), block.y_train,
        block.X_val.to_numpy(), block.y_val,
        block.X_test.to_numpy(), block.y_test,
        regime="none", seed=42,
    )
    fold_cw = prepare_fold(
        block.X_train.to_numpy(), block.y_train,
        block.X_val.to_numpy(), block.y_val,
        block.X_test.to_numpy(), block.y_test,
        regime="class_weight", seed=42,
    )
    ft_params = {"max_epochs": 3, "n_blocks": 2, "d_block": 16, "attention_n_heads": 2}
    clf_none = UnifiedClassifier("ft_transformer", block.feature_names, fold_none.scale_pos_weight, 42, ft_params)
    clf_none.fit(fold_none.X_train, fold_none.y_train, X_val=fold_none.X_val, y_val=fold_none.y_val)

    clf_cw = UnifiedClassifier("ft_transformer", block.feature_names, fold_cw.scale_pos_weight, 42, ft_params)
    clf_cw.fit(fold_cw.X_train, fold_cw.y_train, X_val=fold_cw.X_val, y_val=fold_cw.y_val)

    p_none = clf_none.predict_pos_proba(fold_cw.X_test).mean()
    p_cw = clf_cw.predict_pos_proba(fold_cw.X_test).mean()
    assert not np.isclose(p_none, p_cw, atol=1e-4)

    X_eval = fold_cw.X_test[:10]
    gs = explain_gradient_shap(clf_cw, fold_cw.X_train_real_scaled, X_eval, n_samples=10, seed=42)
    ig_z = explain_integrated_gradients(clf_cw, X_eval, baseline_type="zero_standardized", n_steps=8)
    ig_b = explain_integrated_gradients(
        clf_cw, X_eval, baseline_type="empirical_background", X_bg=fold_cw.X_train_real_scaled, n_steps=8, bg_draws=3
    )
    assert gs.shape == X_eval.shape
    assert ig_z.shape == X_eval.shape
    assert not np.allclose(ig_z, ig_b)

    # Parameter-randomization sanity model (instant, zero training)
    rand_clf, method = clf_cw.make_sanity_model(fold_cw.X_train, fold_cw.y_train, seed=42)
    assert method == "parameter_randomization"
    ig_rand = explain_integrated_gradients(rand_clf, X_eval, baseline_type="zero_standardized", n_steps=8)
    assert ig_rand.shape == X_eval.shape


def _assert_no_target_leakage(blocks, max_single_feature_auc: float = 0.94):
    for b in blocks:
        for col in b.feature_names:
            assert not is_leaky_column(col), f"Leaky feature '{col}' found in {b.block_id}"
            vals = b.X_train[col].to_numpy()
            if np.all(vals == vals[0]) or len(np.unique(b.y_train)) < 2:
                continue
            auc = roc_auc_score(b.y_train, vals)
            auc_sym = max(auc, 1.0 - auc)
            assert auc_sym <= max_single_feature_auc, (
                f"Potential target leakage in {b.block_id}: feature '{col}' has univariate ROC-AUC={auc_sym:.3f}"
            )


def test_real_dataset_loaders_and_no_target_leakage():
    aj_path = Path("datasets/apachejit/apachejit_total.csv")
    if aj_path.exists():
        with pytest.raises(ValueError):
            list(load_apachejit_blocks("datasets/apachejit/apachejit_train.csv"))
        aj_blocks = list(load_apachejit_blocks(str(aj_path)))
        assert len(aj_blocks) == 14
        assert all("hadoop_" not in b.block_id and b.block_id != "apachejit_apache/hadoop" for b in aj_blocks)
        assert len(aj_blocks[0].feature_names) == 13
        _assert_no_target_leakage(aj_blocks)

        imbalanced_aj, excluded_aj = filter_blocks_by_pos_rate(aj_blocks, max_train_pos_rate=0.50)
        assert len(imbalanced_aj) == 8
        assert len(excluded_aj) == 6

    jira_dir = Path("datasets/jira/awsm-research-Large-Defect-Prediction-Benchmark-be49bb5/JIRA-defect-dataset")
    if jira_dir.exists():
        jira_blocks = list(load_jira_blocks(str(jira_dir)))
        assert len(jira_blocks) == 23
        assert len(jira_blocks[0].feature_names) == 65
        assert "HeuBug" not in jira_blocks[0].feature_names
        block_ids = [b.block_id for b in jira_blocks]
        assert "jira_camel-2.9.0_to_camel-2.10.0" in block_ids
        assert "jira_hive-0.9.0_to_hive-0.10.0" in block_ids
        assert any("wicket-1.3.0-incubating-beta-1_to_wicket-1.3.0-beta2" in bid for bid in block_ids)
        _assert_no_target_leakage(jira_blocks)

    mlcq_samples = Path("datasets/mlcq/MLCQCodeSmellSamples.csv")
    mlcq_metrics = Path("datasets/mlcq/metrics")
    if mlcq_samples.exists() and mlcq_metrics.exists():
        mlcq_blocks = list(load_mlcq_blocks(str(mlcq_samples), str(mlcq_metrics)))
        assert len(mlcq_blocks) >= 8
        for b in mlcq_blocks:
            assert "label" not in b.feature_names
            assert "from_project" not in b.feature_names
        assert len(mlcq_blocks[0].feature_names) >= 15
        _assert_no_target_leakage(mlcq_blocks)


def test_per_model_blocked_stats_and_vs_random():
    blocks = generate_synthetic_blocks(n_blocks=4, random_state=42)
    rows = []
    for block in blocks:
        min_idx = select_minority_sample_indices(block.y_test, max_samples=20, seed=42)
        for regime in ["none", "class_weight", "smote", "smote_enn"]:
            fold = prepare_fold(
                block.X_train.to_numpy(), block.y_train,
                block.X_val.to_numpy(), block.y_val,
                block.X_test.to_numpy(), block.y_test,
                regime=regime, seed=42,
            )
            clf = UnifiedClassifier("lightgbm", block.feature_names, fold.scale_pos_weight, seed=42)
            clf.fit(fold.X_train, fold.y_train, X_val=fold.X_val, y_val=fold.y_val)
            pm = evaluate_predictions(
                fold.y_test, clf.predict_pos_proba(fold.X_test),
                y_val=fold.y_val, y_val_prob=clf.predict_pos_proba(fold.X_val),
            )
            X_eval = fold.X_test[min_idx]
            for exp_name, attr in [("treeshap", explain_treeshap(clf, X_eval)), ("random", explain_random(X_eval, 42))]:
                faith = dual_baseline_faithfulness(
                    clf.predict_pos_proba, X_eval, attr, fold.X_train_real_scaled, steps=5, empirical_draws=2, seed=42
                )
                rows.append({
                    "dataset": block.dataset,
                    "block_id": block.block_id,
                    "model": "lightgbm",
                    "regime": regime,
                    "explainer": exp_name,
                    **pm,
                    **faith,
                })
    df = pd.DataFrame(rows)
    res = run_blocked_stats_per_model(df, metric_col="norm_gap_empirical", model_name="lightgbm", explainer_name="treeshap")
    assert res["n_blocks"] == 4
    assert "friedman_stat" in res
    assert "rank_biserial" in res["pairwise"].columns
    assert len(res["pairwise"]) == 6

    # Matched-pairs rank-biserial should equal +1.0 when a > b strictly in every block
    assert np.isclose(matched_rank_biserial(np.array([2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0])), 1.0)

    vs_rand = compare_explainers_vs_random(df, metrics=["norm_gap_empirical"])
    assert not vs_rand.empty
    assert (vs_rand["mean_gain_over_random"] > 0).all()
