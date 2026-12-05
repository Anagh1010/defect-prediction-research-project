# What This Project Is All About (In Simple Language)

## 1. The Big Idea in One Paragraph
When software engineers use AI to predict **buggy code** or **code smells** (badly designed code), they run into a classic problem: **most code is clean, and only a tiny fraction (2%–26%) is buggy or smelly.** To help AI models notice these rare bugs, researchers usually use **synthetic oversampling** (like **SMOTE**), which invents *fake* buggy examples by blending real ones together. Afterwards, they attach **Explainable AI (XAI)** tools (like **SHAP** or **LIME**) so the AI can tell developers *why* a file was flagged (e.g., *"too many lines of code changed"* or *"too many dependencies"*).

**Our project asks one sharp, practical question:**
> **Do those fake (synthetic) buggy examples secretly corrupt the AI's explanations on real buggy code—and does simply penalizing mistakes more heavily (Class Weighting) give more honest explanations without losing accuracy?**

---

## 2. A Simple Analogy
Imagine training a doctor's AI assistant to spot a rare disease where only 3% of X-rays are sick:
* **Method A (SMOTE — Synthetic Oversampling):** You create hundreds of *photoshopped/blended* fake sick X-rays so the training set is 50/50.
* **Method B (Class Weighting):** You keep **only real X-rays**, and just tell the AI: *"Missing a real sick patient costs you 30× more than a false alarm."*

Both AIs might catch the same number of sick patients. **Our project checks what happens when you ask both AIs: "Point to the exact spot on this real X-ray that made you say it's sick."** If the SMOTE-trained AI learned shortcuts from fake blended data, its explanation may point to the wrong clues—even when its accuracy looks fine!

---

## 3. Why This Matters in Software Engineering
* Developers don't just want a red warning light saying *"this commit might have a bug."* They need to know **which exact code metric** (complexity, churn, coupling, file size) triggered the warning so they can fix or review the right thing.
* If SMOTE distorts those explanations, developers waste time refactoring the wrong things.
* Academically, this directly extends **Prof. Ruchika Malhotra's 2026 DTU research** on explainable, imbalanced defect and code-smell prediction—testing a critical blind spot that prior papers assumed was safe.

---

## 4. The Four Ingredients of Our Experiment

### A. Three Real-World Software Benchmarks (47 Independent Test Blocks)
1. **ApacheJIT (14 Apache Java projects):** Predicts whether a new Git commit introduces a bug (*Just-in-Time defect prediction*), split strictly in time order (train on past commits, test on future commits).
2. **Yatish JIRA (9 Java projects, 23 release-to-release pairs):** Predicts which files in the *next* software release will be buggy based on 65 code/process metrics from the *current* release (bug rates as low as **2.17%**).
3. **MLCQ Code Smells (Data Class & Feature Envy, 5-fold grouped CV):** Human-reviewed Java code smells paired with object-oriented code metrics—testing severe class imbalance on software design quality.

### B. Five Ways to Handle Rare Bugs ("Imbalance Regimes")
1. **None:** Train on the raw imbalanced data as a baseline.
2. **Class Weighting:** No fake data; just give rare bugs a higher error penalty.
3. **SMOTE:** Generate fake buggy examples by interpolating between nearby real bugs.
4. **SMOTE-ENN:** Generate fake bugs with SMOTE, then clean up noisy boundary points.
5. **DIR-SMOTE *(optional 5th)*:** Density- and SHAP-guided oversampling (inspired by Prof. Malhotra's May 2026 paper), cross-checked strictly with non-SHAP explainers to avoid circularity.

### C. Three AI Models
* **XGBoost** & **LightGBM:** The two strongest tree-based models for tabular software metrics.
* **FT-Transformer:** A modern deep-learning Transformer architecture built specifically for tabular data.

### D. Model-Matched Explainability (XAI) Tools
* **For Tree Models (XGBoost & LightGBM):** `TreeSHAP`, `LIME`, and `Permutation Importance`. *(Gradient methods cannot run on trees and are explicitly blocked.)*
* **For Deep Learning (FT-Transformer):** `GradientSHAP`, `LIME`, and `Integrated Gradients` (tested with both a zero-vector mean baseline and real empirical background draws).

---

## 5. How We Test If an Explanation Is Actually Honest ("Faithfulness")
Instead of just staring at pretty charts, we test explanations mathematically on **real held-out buggy/smelly code**:

1. **Deletion Test (Lower is better):** Take a real buggy file and hide the features the explainer claims are *most important* one by one. If the explanation is honest, the AI's confidence that the file is buggy should **crash quickly**.
2. **Insertion Test (Higher is better):** Start from a neutral baseline and reveal the top-ranked features one by one. If the explanation is honest, the AI's confidence should **shoot up quickly**.
3. **Faithfulness Gap (`Insertion AUC - Deletion AUC`, Higher is better):** Controls for the fact that different regimes shift baseline probabilities up or down.
4. **Dual Baselines:** Every deletion/insertion test is run twice—replacing hidden features with the **average value** AND with **real random training examples**—to make sure the result isn't an artifact of artificial masking.
5. **Randomization Sanity Check:** Scramble the training labels so the AI learns pure noise. An honest explainer's rankings should break down completely compared to the real model.
6. **Stability & Agreement:** Check if tiny tweaks to the code keep explanations steady, and whether different explainers (e.g., TreeSHAP vs. LIME) agree on what matters.

---

## 6. How We Keep the Science Airtight (No Cheating)
* **The Leakage Wall:** Feature scaling (Z-score) and fake-data generation (SMOTE) happen **strictly inside the training fold**. The validation and test sets are never resampled, and all XAI baselines draw **only from real training data** (never synthetic points).
* **Real Statistical Proof:** Rather than eyeballing averages, we run **per-model blocked Friedman tests** across all 47 independent project/release blocks, followed by **Holm–Bonferroni corrected Wilcoxon signed-rank tests** and **Cliff's $\delta$ effect sizes**.

---

## 7. What "Success" Looks Like
Because this is an **empirical auditing study**, you succeed by delivering **statistically proven, actionable evidence** for software engineers:
* If **Class Weighting** matches SMOTE's predictive performance (PR-AUC / MCC) while achieving significantly better faithfulness (lower Deletion AUC / higher Faithfulness Gap) and higher stability, you have proven that **practitioners should prefer Class Weighting over SMOTE whenever explainability matters**.
* Even if the distortion only appears under severe imbalance (e.g., <10% positive rate in JIRA/MLCQ) and fades on moderately balanced projects (ApacheJIT), you uncover a **concrete imbalance threshold** telling engineers *exactly when* SMOTE becomes unsafe for explainable AI.