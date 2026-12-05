# Auditing Resampling-Induced Explainability Distortion in Software Quality Prediction

A leakage-controlled empirical framework evaluating whether class-imbalance handling (`class_weight`, `SMOTE`, `SMOTE-ENN`, plus optional `DIR-SMOTE` and a post-hoc recalibrated-`none` control) improves predictive performance or distorts local post-hoc XAI faithfulness across **XGBoost**, **LightGBM**, and **FT-Transformer** (`rtdl_revisiting_models`).

## Key Findings (41 Imbalanced Blocks · 6,396 Audit Rows)
- **No ranking gain from rebalancing:** Plain unresampled training (`none`) with validation threshold tuning matches or outperforms `class_weight`, `SMOTE`, and `SMOTE-ENN` on PR-AUC (`0.40–0.43`) and tuned MCC (`0.33–0.35`); `SMOTE-ENN` consistently lowers PR-AUC.
- **Mean-baseline faithfulness breaks under SMOTE:** SMOTE-trained GBDTs classify the training-mean feature vector as **83–87% buggy** (higher than actual buggy files at **49–63%**), causing mean-baseline deletion/insertion to collapse (`f(x) − f(mean) < 0.02`) in **94–98%** of runs vs. **0–2%** with real empirical backgrounds.
- **Apparent faithfulness drops are largely a probability-scale artifact:** A post-hoc log-odds recalibration of the exact same `none` GBDT (`none_recal`, identical trees & TreeSHAP rankings) reproduces the drop in `norm_gap_empirical` (`p < 0.0001`, paired `r_rb ≈ 0.79`). At matched probability scale, `class_weight` and `SMOTE` do not severely degrade TreeSHAP faithfulness, while `SMOTE-ENN` remains worst.

---

## Datasets & Download Links

Raw datasets (~530 MB) are excluded from git via `.gitignore`. Download and place them under `datasets/` as shown below:

| Dataset | Task & Granularity | Source Link | Expected Local Path | Used in Final Audit |
|---|---|---|---|---|
| **ApacheJIT** | Just-in-Time commit defect prediction (13 metrics) | [Zenodo (`10.5281/zenodo.5907002`)](https://zenodo.org/record/5907002) | `datasets/apachejit/apachejit_total.csv` | **8** Java projects (chronological 70/30; 0%-buggy `hadoop` + 6 majority-buggy projects >50% excluded) |
| **Yatish JIRA** | Release-to-release file defect prediction (65 metrics) | [GitHub (`awsm-research/Large-Defect-Prediction-Benchmark`)](https://github.com/awsm-research/Large-Defect-Prediction-Benchmark) | `datasets/jira/awsm-research-Large-Defect-Prediction-Benchmark-be49bb5/JIRA-defect-dataset/*.csv` | **23** release pairs across 9 Java projects (semantic-version sorted; `HeuBug` excluded) |
| **MLCQ Samples** | Human-reviewed Java code smells (`none` vs. `minor/major/critical`) | [Zenodo (`10.5281/zenodo.3666840`)](https://doi.org/10.5281/zenodo.3666840) | `datasets/mlcq/MLCQCodeSmellSamples.csv` | **10** blocks (5-fold repository-grouped CV × 2 smells: Data Class & Feature Envy) |
| **MLCQ CK Metrics** | Precomputed OO/CK code metrics joined to MLCQ | [GitHub (`milica-skipina/ML-code-smell-detection`)](https://github.com/milica-skipina/ML-code-smell-detection) · [ImprovMLCQ](https://github.com/aisepucrio/ImprovMLCQ) | `datasets/mlcq/metrics/` *(auto-fetched via `scripts/fetch_mlcq_metrics.py`)* | Joined by `sample_id` (`label` and `from_project` explicitly excluded) |

> **Note on ApacheJIT:** Always use `apachejit_total.csv` (never the pre-balanced `apachejit_train.csv` — the loader explicitly rejects it to preserve natural class imbalance).

---

## Methodological Safeguards
1. **Leakage Wall & Anti-Leakage Guardrails:** `StandardScaler` fits strictly on `X_train` before resampling; `X_val` and `X_test` are never resampled; all XAI baselines draw strictly from real `X_train_real_scaled`. Target/proxy columns (`label`, `from_project`, `HeuBug`, `*Bug*`) are denylisted and verified by automated pytest univariate ROC-AUC checks (`≤ 0.94`).
2. **Model-Matched XAI + Random Control:**
   - **XGBoost & LightGBM:** `TreeSHAP`, batched instance-local contribution-scaled `LIME`, `Permutation Importance`, and a `random` attribution control (Integrated Gradients explicitly blocked).
   - **FT-Transformer:** `GradientSHAP`, batched instance-local `LIME`, `Integrated Gradients` (`zero_standardized` & `empirical_background`), and `random` control.
3. **Scale-Normalized Dual-Baseline Faithfulness & Controls:** Signed feature ranking (pro-minority evidence first), raw & scale-normalized metrics under both empirical and mean baselines, identical held-out minority instances across regimes, symmetric 3 seeds `[42, 101, 202]`, and a post-hoc recalibrated-`none` control.
4. **Statistical Validation:** Per-model blocked Friedman tests, Holm–Bonferroni corrected Wilcoxon signed-rank tests (family = 6 pairwise contrasts), medians/IQRs/95% bootstrap CIs, matched-pairs rank-biserial correlation, baseline valid-fraction diagnostics, and Explainer vs. Random control tables.

---

## Project Structure

```text
├── configs/                 # dev.yaml, one_hour.yaml, final.yaml
├── src/
│   ├── data_loader.py       # Leakage-checked ApacheJIT, JIRA, MLCQ loaders & filtering
│   ├── preprocessing.py     # Inside-fold scaling & resampling (none, class_weight, SMOTE, SMOTE-ENN, DIR-SMOTE)
│   ├── models.py            # XGBoost, LightGBM, FT-Transformer + val-tuned thresholds & sanity models
│   ├── explainers.py        # TreeSHAP, GradientSHAP, IG, batched instance-local LIME, random control
│   ├── faithfulness.py      # Vectorized signed dual-baseline & scale-normalized Deletion/Insertion AUC
│   ├── stats_analysis.py    # Blocked Friedman, Holm-Wilcoxon, bootstrap CIs, rank-biserial, valid-fraction
│   └── plotting.py          # Publication-ready PNG figures
├── scripts/
│   ├── fetch_mlcq_metrics.py        # Downloads precomputed MLCQ code metrics
│   ├── validate_lime.py             # Custom LIME parity vs. official lime package + convergence check
│   └── recalibrated_none_control.py # Post-hoc logit-shift control for GBDTs
├── app/dashboard.py         # Interactive Streamlit faithfulness dashboard
├── tests/test_pipeline.py   # 7 automated methodological & anti-leakage pytest guardrails
├── run_experiment.py        # Main checkpointed CLI runner
├── run_stats.py             # Generates CSV/LaTeX tables & figures
├── run_pilot.py             # Timed 1-project ApacheJIT pilot
├── btp_commands.zsh         # Convenient zsh helper functions & aliases
├── PROJECT_OVERVIEW.md      # Plain-language project summary
└── THESIS_NOTES.md          # Ready-to-use thesis sections, tables, limitations & iteration log
```

---

## Quick Start

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# One-time: fetch precomputed MLCQ code metrics (after placing MLCQCodeSmellSamples.csv)
python scripts/fetch_mlcq_metrics.py
```

### 2. Optional Shell Helpers (`~/.zshrc`)
Add this line to `~/.zshrc` and reload with `source ~/.zshrc`:
```zsh
[[ -f "/Users/anaghbajpai/projects/btech-major-project/btp_commands.zsh" ]] && source "/Users/anaghbajpai/projects/btech-major-project/btp_commands.zsh"
```

### 3. Run Tests, Experiments, Stats & Dashboard
```zsh
# Run unit & anti-leakage safeguard tests
btp-test

# Run full thesis configuration (all 3 models x 3 datasets; --fresh overwrites old CSVs)
run-btp-full final --fresh
# (Or run FT-Transformer's 3 datasets in parallel: run-btp-parallel final ft_transformer --fresh)

# Generate all CSV/LaTeX tables & figures in results/final/
btp-stats final

# Run standalone validation scripts (fast, ~1 min each)
.venv/bin/python scripts/validate_lime.py
.venv/bin/python scripts/recalibrated_none_control.py --config configs/final.yaml

# Launch interactive Streamlit dashboard
btp-dash
```
