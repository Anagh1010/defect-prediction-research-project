# Auditing Resampling-Induced Explainability Distortion in Software Quality Prediction

Leakage-controlled empirical framework evaluating whether synthetic oversampling (`SMOTE`, `SMOTE-ENN`, optional `DIR-SMOTE`) corrupts local post-hoc XAI faithfulness relative to cost-sensitive class weighting across `XGBoost`, `LightGBM`, and `FT-Transformer` (`rtdl_revisiting_models`).

## Methodological Safeguards
1. **Leakage Wall:** `StandardScaler` fits strictly on `X_train` before resampling; `X_val` and `X_test` are transformed with train-fitted $(\mu, \sigma)$ only and never resampled. All XAI baselines (`LIME`, `GradientSHAP`, `empirical IG`, `Deletion/Insertion`) draw exclusively from `X_train_real_scaled`.
2. **Dataset-Appropriate Partitioning:**
   - **ApacheJIT:** Discards pre-balanced `apachejit_train.csv`; rebuilds per-project chronological unbalanced splits from `apachejit_total.csv` (excluding 0%-buggy `apache/hadoop`, yielding 14 projects).
   - **Yatish JIRA:** Semantic-version-sorted chronological release-to-release pairs (`r -> r+1`) across 9 Java projects.
   - **MLCQ:** Majority-vote binary aggregation (`none` vs. `minor/major/critical`) joined with precomputed code metrics (`datasets/mlcq/metrics/`) and partitioned via `StratifiedGroupKFold` by repository.
3. **Model-Matched XAI:**
   - `XGBoost` & `LightGBM`: `TreeSHAP` + `LIME` + `Permutation Importance` (explicitly blocks Integrated Gradients).
   - `FT-Transformer`: `GradientSHAP` + `LIME` + `Integrated Gradients` (both `zero_standardized` and `empirical_background` baselines).
4. **Statistical Validation:** Per-dataset tables + per-model project/release-blocked Friedman test, Holm-Bonferroni corrected Wilcoxon signed-rank post-hoc tests, and Cliff's $\delta$ effect sizes.

## Quick Start

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Fetch precomputed MLCQ code metrics (one-time)
python scripts/fetch_mlcq_metrics.py

# 3. Run unit & safeguard tests
pytest -v tests/test_pipeline.py

# 4. Run 1-project timed ApacheJIT pilot (all 3 models + LIME diagnostics)
PYTORCH_ENABLE_MPS_FALLBACK=1 python run_pilot.py --config configs/dev.yaml

# 5. Run full experiments (dev.yaml for fast iteration; final.yaml for thesis numbers)
PYTORCH_ENABLE_MPS_FALLBACK=1 python run_experiment.py --config configs/dev.yaml --dataset apachejit --model xgboost

# 6. Generate per-dataset tables, LaTeX, blocked stats & figures
python run_stats.py --results-dir results/dev
# (or --results-dir results/final for the thesis run)

# 7. Launch interactive dashboard
streamlit run app/dashboard.py
```
