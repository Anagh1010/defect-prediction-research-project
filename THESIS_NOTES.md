# Thesis Writing Notes & Ready-to-Paste Sections (Items 3–9)

> **Code & Results Freeze:** Commit `1064f91` (pipeline fixes `fbffbbb`, stats & LIME validation `1b378bc`, filter restoration & recalibrated-`none` control `1064f91`).  
> **All numbers below are taken directly from `results/final/tables/*.csv`.** Items marked **`[VERIFY]`** should be double-checked against primary sources / DTU guidelines before submission.

---

## 1. Revised Research Questions & Hypothesis (Item 3)

Replace the original proposal hypothesis (*"class weighting outperforms SMOTE on explanation faithfulness"*) with an honest, empirically supported framing:

* **RQ1 (Predictive Trade-off):** Under leakage-free chronological and repository-grouped evaluation, do `class_weight`, `SMOTE`, and `SMOTE-ENN` improve minority-class ranking (`PR-AUC`) or threshold-tuned `MCC` over unresampled training (`none`)?
* **RQ2 (Methodological Confounding & Faithfulness):** How do masking-baseline choice (mean vs. empirical background) and probability-scale shifts affect deletion/insertion faithfulness under class imbalance—and once controlled, does synthetic oversampling degrade local faithfulness relative to `none` and `class_weight`?
* **RQ3 (Explanation Stability & Agreement):** How do imbalance regimes affect input-perturbation stability (`Spearman's ρ`) and cross-explainer rank agreement (`SHAP` vs. `LIME`) across GBDTs and deep tabular models?

**One-sentence takeaway:**  
> Rebalancing (`class_weight`, `SMOTE`, `SMOTE-ENN`) does not improve defect or code-smell ranking performance (`PR-AUC ≈ 0.40–0.43`); under `SMOTE`, standard mean-baseline faithfulness evaluation fails in **94–98%** of GBDT runs because oversampled trees classify the training mean as more buggy than real buggy files; and once evaluated on real empirical backgrounds and controlled for probability scale via a recalibrated-`none` control, the true training-distribution effect on local faithfulness is modest and architecture-dependent, with `SMOTE-ENN` performing worst.

---

## 2. Exact Experimental Setup & Updated Counts (Item 6)

Use these exact counts everywhere in the thesis (replacing the outdated proposal counts of `47` blocks / `14` ApacheJIT projects / `4` MLCQ smells):

* **Total evaluated blocks:** **41 genuinely imbalanced blocks** (`6,396` total audit rows across 3 models × 4 core regimes × 3 symmetric seeds `[42, 101, 202]`):
  1. **ApacheJIT:** **8** Apache Java projects (`activemq`, `camel`, `cassandra`, `flink`, `groovy`, `hbase`, `ignite`, `zeppelin`), chronological 70/30 split with 15% chronological validation tail, 13 JIT commit metrics. Excluded `apache/hadoop` (0% buggy) and 6 majority-buggy projects (`train+val` positive rate > 50%: `hadoop-hdfs` 73.8%, `hive` 68.8%, `kafka` 55.9%, `hadoop-mapreduce` 55.3%, `zookeeper` 52.3%, `spark` 50.5%).
  2. **Yatish JIRA:** **23** chronological release-to-release pairs across **9** Java projects (`activemq`, `camel`, `derby`, `groovy`, `hbase`, `hive`, `jruby`, `lucene`, `wicket`), semantic-version sorted, **65** code/process metrics (`HeuBug` and bug-count columns excluded).
  3. **MLCQ Code Smells:** **10** blocks (5-fold repository-grouped `StratifiedGroupKFold` × **2** smells with precomputed CK metrics: `Data Class` and `Feature Envy`; `Blob` and `Long Method` skipped due to absent metrics CSVs; `12–57` minority instances per fold; leaked `label` and `from_project` excluded).
* **Identical explained instances across regimes:** For each block, up to `100` real minority-class test instances are sampled **once** strictly from `y_test` (`seed=42`) before the regime/seed loop—guaranteeing paired comparisons use identical instances with zero dependence on model predictions.
* **Explainers:**
  * Primary: `TreeSHAP` + contribution-scaled `LIME` (GBDTs); `GradientSHAP` + contribution-scaled `LIME` (FT-Transformer).
  * Sensitivity / controls: `Permutation Importance` (GBDTs), `IG_bg` (`r = 0.998` with `GradientSHAP`) and `IG_zero` (FT-Transformer), plus a **`random` attribution control** for all models.
  * Custom batched instance-local LIME parity vs. official `lime.LimeTabularExplainer(..., sample_around_instance=True)` on `apache/camel`: signed Spearman `ρ = 0.810` vs. LIME's own 2,000-sample self-agreement noise floor `ρ = 0.800` (`results/final/tables/lime_validation.csv`). Sample-size convergence vs. 5,000-sample reference: `500 → 0.731`, `1000 → 0.801`, `2000 → 0.868`.
* **Statistical testing:** Per-model, per-explainer blocked Friedman test followed by Holm–Bonferroni corrected Wilcoxon signed-rank tests (Holm family = 6 pairwise regime contrasts per `(scope, model, explainer)`), reporting medians, IQRs, 95% bootstrap CIs on paired median differences, and matched-pairs rank-biserial correlation `r_rb`.

---

## 3. Core Results Tables & Narrative (Item 4)

### 3.1 Predictive Performance (RQ1)
Pooled means across 41 blocks (`results/final/tables/per_dataset_summary.csv`):

| Model | `none` PR-AUC (`mcc_tuned`) | `class_weight` PR-AUC (`mcc_tuned`) | `smote` PR-AUC (`mcc_tuned`) | `smote_enn` PR-AUC (`mcc_tuned`) |
|---|---|---|---|---|
| **LightGBM** | **0.432** (**0.346**) | 0.425 (0.341) | 0.420 (0.339) | 0.401 (0.334) |
| **XGBoost** | **0.419** (0.336) | 0.412 (0.336) | 0.408 (0.329) | 0.398 (**0.338**) |
| **FT-Transformer** | **0.407** (0.335) | 0.403 (**0.337**) | 0.402 (0.326) | 0.370 (0.321) |

Default-0.5 `MCC` penalizes `none` (`0.25–0.28`) solely due to uncalibrated probability thresholds; validation threshold tuning (`mcc_tuned`) eliminates the gap completely. Every real explainer beats the `random` control across all 41 blocks (`median norm_gap_empirical ≈ −0.02` for `random` vs. `1.1–1.7` for primary explainers, `r_rb = 1.00`, `p < 10⁻¹²`; `results/final/tables/explainers_vs_random.tex`).

### 3.2 Headline Finding: Mean-Baseline Collapse Under SMOTE
Cite `results/final/tables/baseline_valid_fraction.tex` and `results/final/figures/baseline_valid_fraction_collapse.png`:

| Model | Regime | Empirical Valid Frac | Mean Valid Frac | Mean `f(x)` (Real Buggy) | Mean `f(mean_base)` |
|---|---|---:|---:|---:|---:|
| **XGBoost** | `none` | 88.6% | 74.0% | 0.316 | 0.186 |
| **XGBoost** | `class_weight` | 97.6% | 73.2% | 0.529 | 0.407 |
| **XGBoost** | **`smote`** | **100.0%** | **2.4%** | **0.486** | **0.829** |
| **XGBoost** | **`smote_enn`** | **98.4%** | **4.9%** | **0.628** | **0.868** |
| **LightGBM** | `none` | 98.4% | 77.2% | 0.346 | 0.231 |
| **LightGBM** | `class_weight` | 100.0% | 67.5% | 0.494 | 0.382 |
| **LightGBM** | **`smote`** | **99.2%** | **5.7%** | **0.519** | **0.829** |
| **LightGBM** | **`smote_enn`** | **100.0%** | **5.7%** | **0.631** | **0.867** |
| **FT-Transformer** | `none` / `class_weight` | 91.1% / 100.0% | 74.8% / 81.3% | 0.347 / 0.658 | 0.189 / 0.439 |
| **FT-Transformer** | `smote` / `smote_enn` | 99.2% / 100.0% | 47.2% / 61.0% | 0.517 / 0.608 | 0.571 / 0.524 |

**Interpretation:** Linear interpolation in SMOTE places synthetic positive points through the interior of feature space around the training mean. Consequently, SMOTE-trained GBDTs classify the training-mean vector as **83–87% buggy**—far higher than actual buggy instances (**49–63%**) — causing mean-baseline deletion/insertion to collapse (`f(x) − f(mean) < 0.02`) in **94–98%** of runs. This provides a principled justification for selecting **real empirical backgrounds (`norm_gap_empirical`)** as the primary evaluation baseline.

### 3.3 Separating Scale From Distribution: Recalibrated-`none` Control
Cite `results/final/tables/recalibrated_none_control.csv` and `recalibrated_none_control_tests.csv` (GBDT TreeSHAP, 41 blocks):

| Model | `none` median (`mean_p`) | **`none_recal`** median (`mean_p`) | `class_weight` median | `smote` median | `smote_enn` median |
|---|---|---|---|---|---|
| **LightGBM** | 1.720 (0.346) | **1.469** (0.651) | 1.605 | 1.507 | 1.336 |
| **XGBoost** | 1.543 (0.316) | **1.403** (0.626) | 1.372 | 1.544 | 1.317 |

* Shifting the **exact same `none` model's** log-odds by $\log(n_{\text{neg}}/n_{\text{pos}})$ (identical trees and attributions) significantly lowers `norm_gap_empirical` on both LightGBM (`p < 0.0001`, `r_rb = 0.791`) and XGBoost (`p < 0.0001`, `r_rb = 0.785`).
* Thus, the apparent faithfulness advantage of `none` over `class_weight`/`smote` is largely a **nonlinear sigmoid probability-scale artifact**. At matched probability scale (`none_recal`), neither `class_weight` nor `smote` degrades GBDT TreeSHAP faithfulness, whereas **`smote_enn`** remains lowest across both GBDTs (significant vs. `none_recal` on LightGBM, `p = 0.027`).
* On **FT-Transformer**, medians across regimes are close (`GradientSHAP`: `smote` 1.44, `none` 1.39, `class_weight` 1.25, `smote_enn` 1.25; full table in `blocked_pairwise_stats.tex`).
* **Stability & Agreement (RQ3 — descriptive observations):** Mean perturbation stability (`stability_rho`) and SHAP–LIME agreement (`cross_explainer_rho`) were slightly lower under `smote` across all three models (e.g., TreeSHAP stability `0.927 → 0.856` on LightGBM, `0.892 → 0.825` on XGBoost; GradientSHAP `0.868 → 0.822` on FT-Transformer; agreement `0.725 → 0.637` on FT-Transformer). Note these are descriptive pooled means rather than formally tested contrasts.

---

## 4. Related Work Outline & Positioning (Item 5)

Structure the Related Work section around three threads and explicitly position your contribution against Tantithamthavorn et al.:

1. **Class Imbalance in Software Defect & Smell Prediction:**
   * **Tantithamthavorn, Hassan, & Matsumoto (2020), IEEE TSE** — *The Impact of Class Rebalancing Techniques on the Performance and Interpretation of Defect Prediction Models* **`[VERIFY exact citation details]`**. Showed that rebalancing rarely improves AUC/ranking and alters *global* model interpretation (feature importance rankings).
   * **Yatish et al. (2019), ICSE** (JIRA defect benchmark) and **Madeyski & Lewowski (2020), MSR** (MLCQ code-smell dataset) **`[VERIFY]`**.
   * **ApacheJIT** (Keshavarz & Nagappan, 2022, MSR) **`[VERIFY]`**.
2. **Post-Hoc XAI & Faithfulness Evaluation in Software Engineering:**
   * **SHAP** (Lundberg & Lee, 2017; TreeSHAP 2020), **LIME** (Ribeiro et al., 2016), **Integrated Gradients** (Sundararajan et al., 2017), **Sanity Checks for Saliency Maps** (Adebayo et al., 2018).
   * SE-specific XAI auditing / evaluation studies: **Shin et al. (2021)**, **EvaluateXAI**, **XMENTOR**, and **Prof. Ruchika Malhotra's** work on imbalanced/explainable software quality prediction **`[VERIFY exact authors, titles, years, and venues before citing]`**.
3. **What Is New in Our Work:**
   * Prior work (Tantithamthavorn et al.) showed rebalancing shifts *global* feature rankings; **we audit *local* explanation faithfulness** (deletion/insertion curves on held-out real minority instances) across both GBDTs and a deep tabular Transformer (`FT-Transformer`).
   * We uncover two concrete **methodological pitfalls** in faithfulness auditing under class imbalance: (a) **mean-baseline collapse** (>94% invalid runs on SMOTE-trained GBDTs) and (b) **nonlinear probability-scale confounding** demonstrated directly via a post-hoc recalibrated-`none` control.

---

## 5. Limitations & Threats to Validity (Item 7)

Include these six transparent points in your Threats to Validity / Limitations section:

1. **Fixed Hyperparameters Across Regimes:** Model architectures and regularization parameters were held fixed across all regimes to isolate the effect of the imbalance treatment without confounding by model capacity. Per-regime hyperparameter tuning could shift relative performance slightly.
2. **Block Non-Independence:** JIRA's 23 release pairs originate from 9 sequential projects (adjacent releases overlap), MLCQ's 10 folds come from a single codebase pool, and 4 Apache projects (`activemq`, `camel`, `groovy`, `hbase`) appear in both ApacheJIT and JIRA (13 unique software projects across ApacheJIT + JIRA). Per-dataset tables (`blocked_pairwise_by_dataset.tex`) and project-aggregated checks (`project_level_blocked_stats.tex`) are reported alongside pooled 41-block tests, and marginal Holm-adjusted p-values (`p ≈ 0.04–0.05`, corrected within families of 6 pairwise contrasts) should be treated as exploratory.
3. **Scope of ApacheJIT & MLCQ:** Conclusions apply to genuinely imbalanced projects (`train+val` positive rate ≤ 50%; 6 majority-buggy ApacheJIT projects excluded, with 0 significance flips when also excluding borderline `hbase` at `y_train = 0.506`). MLCQ covers only 2 of its 4 smells (`Data Class` and `Feature Envy`) with `12–57` minority test instances per fold, so MLCQ findings are exploratory.
4. **Modified Contribution-Scaled LIME:** Standard continuous LIME returns local linear slopes $\beta_j$; we converted slopes into local additive contributions $\beta_j (x_{ij} - \mu_j)/\sigma_j$ so signed deletion/insertion aligns with SHAP/IG. Raw slopes were validated at parity against the official `lime` package (`ρ = 0.81` vs. `0.80` noise floor), and LIME stability/sanity used a `25 × 2` subset for runtime feasibility.
5. **Sanity Check Asymmetry & Recalibration Scope:** Sanity checks used label randomization for GBDTs (`ρ ≈ 0.26–0.39`) and parameter randomization for FT-Transformer (`ρ ≈ 0.46–0.50`) and therefore should not be compared across model families. The recalibrated-`none` control was run for XGBoost and LightGBM only (not FT-Transformer).
6. **DIR-SMOTE Excluded:** Although a prototype density/SHAP-guided `DIR-SMOTE` regime is implemented in code, it was excluded from the reported results because the exact reference implementation was unavailable; evaluating it remains future work.

---

## 6. Experimental Iteration Log (Item 8)

A brief, honest protocol-evolution log strengthens scientific credibility:

1. **v1 Pilot & Initial Full Run (`dc32815`):** Ran 47 blocks × 3 models × 4 regimes. Post-run validation uncovered four methodological bugs: (i) MLCQ leaked a `label` column (`ROC-AUC = 0.988`), (ii) JIRA retained heuristic label `HeuBug`, (iii) premature GBDT early stopping (`20` rounds on small validation sets) halted trees at 5–50 rounds, and (iv) raw mean-baseline Deletion AUC was severely confounded by regime probability shifts while continuous LIME sampled globally around the training mean.
2. **Leak-Free Protocol & Metric Overhaul (`fbffbbb`):** Added explicit anti-leakage denylists + automated univariate ROC-AUC pytest guardrails (`≤ 0.94`), filtered out 6 majority-buggy ApacheJIT projects (`41` imbalanced blocks), switched to signed ranking + scale-normalized dual-baseline faithfulness + `random` control, implemented batched instance-local contribution-scaled LIME, raised GBDT early stopping to `50` rounds, enforced symmetric 3 seeds across all regimes, and re-ran all 9 experiment combinations (`6,396` rows).
3. **Principled Baseline Selection & Robustness Pass (`1b378bc`):** Observed 94–98% mean-baseline collapse on SMOTE GBDTs vs. 98–100% validity on empirical backgrounds; consequently designated `norm_gap_empirical` as the sole primary faithfulness metric, added medians/IQRs/95% bootstrap CIs, matched-pairs rank-biserial correlation, and validated custom LIME parity (`scripts/validate_lime.py`).
4. **Final Freeze & Recalibrated-`none` Control (`1064f91`):** Restored exact `train+val` filter parity with `results/final/` and added the GBDT recalibrated-`none` control (`scripts/recalibrated_none_control.py`) to separate nonlinear probability-scale shifts from training-distribution effects.

---

## 7. Pre-Submission Verification Checklist (Item 9 — For You to Double-Check)

- [ ] Verify exact author lists, years, and venues for: Tantithamthavorn et al. (2020), Shin et al. (2021), EvaluateXAI, XMENTOR, Keshavarz & Nagappan (ApacheJIT), Yatish et al. (JIRA), Madeyski & Lewowski (MLCQ), and any 2026 papers by Prof. Ruchika Malhotra.
- [ ] Confirm DTU BTech Major Project formatting, similarity/plagiarism threshold, and rubric requirements directly against official DTU guidelines.
- [ ] Note in figure captions whenever boxplots hide outlier fliers (`showfliers=False`) and when clipped `[-1, 2]` values are shown alongside unclipped medians.
