# What This Project Is All About (In Simple Language)

## 1. The Big Idea in One Paragraph
When software engineers use AI to predict **buggy code** or **code smells** (poorly designed code), they run into a classic problem: **most code is clean, and only a small fraction (2%–45%) is buggy or smelly.** To help models notice rare bugs, practitioners often use **synthetic oversampling** (like **SMOTE** or **SMOTE-ENN**), which invents *fake* buggy examples by blending real ones together, or **Class Weighting**, which keeps only real data and penalizes missed bugs more heavily. Afterwards, they attach **Explainable AI (XAI)** tools (like **SHAP**, **LIME**, or **Integrated Gradients**) so the model can tell developers *why* a file or commit was flagged.

**Our project audits what actually happens to predictive accuracy and post-hoc explanation faithfulness under these imbalance regimes:**
> **Do synthetic oversampling and class weighting improve defect/smell prediction or corrupt local XAI faithfulness on real minority instances—and how much of the apparent "explanation distortion" is actually an evaluation artifact of masking baselines and probability scaling?**

---

## 2. The Four Ingredients of Our Experiment

### A. Three Real-World Software Benchmarks (41 Genuinely Imbalanced Blocks)
1. **ApacheJIT (8 Apache Java projects):** Just-in-Time commit defect prediction from `apachejit_total.csv` (discarding the pre-balanced training file), split strictly chronologically. Six majority-buggy projects (`train+val` positive rate > 50%) were excluded so SMOTE never oversamples clean commits.
2. **Yatish JIRA (9 Java projects, 23 release-to-release pairs):** Predicts buggy files in release $r+1$ from **65** code and process metrics in release $r$ (bug rates as low as **2.2%**; heuristic bug label `HeuBug` explicitly excluded).
3. **MLCQ Code Smells (2 smells — Data Class & Feature Envy, 5-fold repository-grouped CV = 10 blocks):** Human-reviewed Java code smells joined with precomputed CK/code metrics (target column `label` and `from_project` explicitly excluded).

### B. Four Core Imbalance Regimes (+ Recalibrated-`none` Control)
1. **None:** Train on the raw imbalanced data (evaluated with both default 0.5 and validation-tuned decision thresholds).
2. **Class Weighting:** No fake data; penalize minority-class errors by $n_{\text{neg}}/n_{\text{pos}}$.
3. **SMOTE:** Generate synthetic minority examples by interpolating between nearby real minority instances.
4. **SMOTE-ENN:** Apply SMOTE, then prune noisy boundary points with Edited Nearest Neighbors.
5. **Recalibrated-`none` Control *(GBDTs)*:** Take the exact `none`-trained model and shift its log-odds post-hoc by $\log(n_{\text{neg}}/n_{\text{pos}})$—identical decision boundary and TreeSHAP rankings, matched probability scale—to separate probability-scale effects from training-distribution effects.

*(An optional 5th `DIR-SMOTE` approximation is implemented in code via `--include-dir-smote`, but excluded from the reported thesis tables.)*

### C. Three Model Families & Model-Matched XAI Tools
* **XGBoost & LightGBM (GBDTs):** `TreeSHAP` + instance-local batched `LIME` (contribution-scaled) + `Permutation Importance` + `random` control. *(Integrated Gradients is explicitly blocked for trees.)*
* **FT-Transformer (Deep Tabular):** `GradientSHAP` + instance-local batched `LIME` + `Integrated Gradients` (`zero_standardized` and `empirical_background`) + `random` control.

### D. How We Measure Faithfulness Rigorously
* **Signed Deletion & Insertion AUC** on identical real held-out minority instances per block (same instances across all models, regimes, and seeds).
* **Dual Baselines:** Replacing masked features with both the **training feature mean** and **real empirical training rows** (never synthetic rows).
* **Scale Normalization (`norm_gap_*`):** Rescaling curves between `f(baseline)` and `f(x)` so raw probability-scale shifts are exposed, alongside a `random` attribution control that every real explainer beats (`p < 10⁻¹²`, paired rank-biserial `r_rb = 1.00`).
* **Leakage Wall:** Scaling and resampling occur strictly inside the training fold, verified by automated unit tests including single-feature ROC-AUC anti-leakage checks.

---

## 3. Headline Findings (Frozen Commit `1064f91`, 6,396 Audit Rows)

1. **Rebalancing does not improve ranking performance:** Across all 3 models, plain `none` (with validation threshold tuning) matches or beats `class_weight` and `smote` on PR-AUC (`0.40–0.43`) and tuned MCC (`0.33–0.35`), while `smote_enn` consistently lowers PR-AUC.
2. **Mean-baseline faithfulness breaks under SMOTE (Headline Methodological Finding):** SMOTE-trained XGBoost and LightGBM rate the **training-mean feature vector** at **83–87% buggy**—higher than real buggy files (**49–63%**). As a result, mean-baseline faithfulness collapses (`f(x) − f(mean) < 0.02`) in **94–98%** of SMOTE/SMOTE-ENN GBDT runs, versus **0–2%** with real empirical backgrounds.
3. **Apparent faithfulness drops are largely a probability-scale artifact:** Shifting the exact same `none` GBDT's log-odds (`none` → `none_recal`, identical trees & attributions) reproduces the drop in `norm_gap_empirical` (`LightGBM: 1.72 → 1.47`, `XGBoost: 1.54 → 1.40`, `p < 0.0001`, `r_rb = 0.79`).
4. **Once controlled for baseline and scale, neither `class_weight` nor `smote` severely corrupts GBDT faithfulness:** `class_weight` and `smote` are roughly tied with `none_recal`, while aggressive boundary editing (**`smote_enn`**) is consistently the worst performer. For practitioners using GBDTs, **unresampled training + threshold tuning (or class weighting)** avoids fake data, matches PR-AUC, and keeps explanations cleanly testable.
