# Auditing Resampling-Induced Explainability Distortion in Software Quality Prediction

Leakage-controlled empirical framework evaluating whether synthetic oversampling (`SMOTE`, `SMOTE-ENN`, optional `DIR-SMOTE`) distorts local post-hoc XAI faithfulness relative to cost-sensitive class weighting across `XGBoost`, `LightGBM`, and `FT-Transformer` (`rtdl_revisiting_models`), while separating true explanation distortion from probability-scale / calibration and masking-baseline artifacts.

## Methodological Safeguards
1. **Leakage Wall & Anti-Leakage Guardrails:**
   - `StandardScaler` fits strictly on `X_train` before resampling; `X_val` and `X_test` are transformed with train-fitted $(\mu, \sigma)$ only and never resampled. All XAI baselines draw exclusively from `X_train_real_scaled`.
   - Target/proxy columns (`label`, `from_project` in MLCQ; `HeuBug`, `RealBug`, `*Bug*` in JIRA) are explicitly denylisted and verified by `tests/test_pipeline.py` (including a univariate single-feature ROC-AUC check across all real blocks).
2. **Dataset-Appropriate Partitioning (41 genuinely imbalanced blocks when `max_train_pos_rate: 0.50`):**
   - **ApacheJIT:** Discards pre-balanced `apachejit_train.csv`; rebuilds per-project chronological splits from `apachejit_total.csv` (excluding 0%-buggy `apache/hadoop`, and filtering out 6 majority-buggy projects with training positive rate > 50% so SMOTE never oversamples clean commits).
   - **Yatish JIRA:** Semantic-version-sorted chronological release-to-release pairs (`r -> r+1`) across 9 Java projects (65 code & process metrics, `HeuBug` removed).
   - **MLCQ:** Majority-vote binary aggregation (`none` vs. `minor/major/critical`) joined with precomputed code metrics (`datasets/mlcq/metrics/`) and partitioned via `StratifiedGroupKFold` by repository.
3. **Model-Matched XAI + Random Control:**
   - `XGBoost` & `LightGBM`: `TreeSHAP` + instance-local batched `LIME` + `Permutation Importance` + `random` control (explicitly blocks Integrated Gradients).
   - `FT-Transformer`: `GradientSHAP` + instance-local batched `LIME` + `Integrated Gradients` (`zero_standardized` and `empirical_background`) + `random` control.
4. **Scale-Normalized Dual-Baseline Faithfulness & Statistical Validation:**
   - Signed feature ranking (pro-minority-class evidence deleted/inserted first).
   - Reports BOTH **empirical background** (primary) and **mean feature** baselines, raw AND probability-scale-normalized curves (`norm_del_auc_*`, `norm_ins_auc_*`, `norm_gap_*`), plus `mean_minority_prob` and validation-tuned `mcc_tuned` / `f1_tuned`.
   - Symmetric seeds across all regimes, per-model blocked Friedman tests (pooled and per-dataset), Holm-Bonferroni corrected Wilcoxon signed-rank post-hoc tests, matched-pairs rank-biserial correlation, Cliff's $\delta$, and paired Explainer vs. Random control checks.

## Quick Start

Add the helper functions and aliases to `~/.zshrc`:

```bash
source "/Users/anaghbajpai/projects/btech-major-project/btp_commands.zsh"
```

Then run:

```bash
# 1. Run unit & anti-leakage safeguard tests
btp-test

# 2. Run 1-project timed ApacheJIT pilot (all 3 models + LIME diagnostics)
btp-pilot

# 3. Run full experiments (--fresh overwrites old checkpoint CSVs)
run-btp-all final xgboost --fresh
run-btp-all final lightgbm --fresh
run-btp-parallel final ft_transformer --fresh   # runs all 3 datasets in parallel

# 4. Generate per-dataset tables, LaTeX, dual-baseline blocked stats & figures
btp-stats final

# 5. Launch interactive dashboard
btp-dash
```
