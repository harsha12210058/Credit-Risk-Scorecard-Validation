# Behavioral Credit Risk Scorecard & PD Model Validation

End-to-end Probability of Default (PD) modeling pipeline built on anonymised retail credit bureau data — from raw relational tables through scorecard deployment, calibration, and ongoing stability monitoring, following the model development lifecycle used by bank credit-risk and model-validation functions.

---

## 📓 Project Notebook Access
> ⚠️ **Note on Large Notebook Rendering:** If GitHub takes too long or fails to render the large notebook file (`.ipynb`) directly in your browser, use the interactive nbviewer link below:

* 🔗 **[View Interactive Notebook on nbviewer](https://nbviewer.org/github/puravi-predicts/credit-risk-scorecard-validation/blob/main/notebooks/credit_risk_scorecard_pd_model.ipynb)**
* 📁 **[View File directly on GitHub](https://github.com/puravi-predicts/credit-risk-scorecard-validation/blob/main/notebooks/credit_risk_scorecard_pd_model.ipynb)**
* 🚀 **[Run Notebook in Google Colab](https://colab.research.google.com/github/puravi-predicts/credit-risk-scorecard-validation/blob/main/notebooks/credit_risk_scorecard_pd_model.ipynb)**

---

## 1. Business Problem

A retail lender needs to proactively identify customers likely to default on credit obligations (`Bad_label = 1`) so it can act early — reducing credit limits, tightening collections, or increasing monitoring — before losses occur.

The dataset reflects a realistic bureau-style setup: **three relational tables**, heavily anonymised features, and severe class imbalance — all of which shape the modeling and validation choices below.

| Table | Rows | Columns | Content |
|---|---:|---:|---|
| `Cust_Demographics` | 23,896 | 83 | Customer-level profile + target (`Bad_label`) |
| `Cust_Account` | 186,329 | 21 | Account-level history: balances, limits, payment history strings |
| `Cust_Enquiry` | 413,188 | 6 | Credit bureau enquiry records |

After multi-table aggregation and feature engineering, the modeling dataset resolves to **23,896 customers × 124 features**.

**Target distribution:** Good (0) = 95.80% · Bad (1) = 4.20% → **imbalance ratio ≈ 22.8 : 1**

A naive "always predict Good" classifier would score 95.8% accuracy while catching zero defaults — the reason this project prioritises **Gini, KS, and PR-AUC** over accuracy throughout.

---

## 2. Tech Stack

| Layer | Tools |
|---|---|
| **Data manipulation** | Python, Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, SHAP plots |
| **Classical ML** | Scikit-learn (Logistic Regression, SVM, Decision Tree, Random Forest, AdaBoost, Gradient Boosting) |
| **Gradient boosting** | XGBoost, LightGBM, CatBoost |
| **Deep learning** | TensorFlow/Keras (MLP), PyTorch-TabNet |
| **Imbalance handling** | imbalanced-learn (SMOTE, ADASYN, Borderline-SMOTE) |
| **Hyperparameter tuning** | RandomizedSearchCV, Optuna (Bayesian optimization) |
| **Interpretability** | SHAP, LIME, Permutation Importance, Partial Dependence |
| **Model risk / governance** | Custom Gini/KS/PSI/CSI/IV modules, PDO scorecard builder |

---

## 3. Methodology

### Phase 1 — EDA & Data Quality
Missing-value profiling, target imbalance analysis, skewness diagnostics, boxplot/correlation analysis against the target, and multicollinearity screening across 79 anonymised demographic features.

### Phase 2 — Feature Engineering (leak-free)
- Parsed raw `paymenthistory1` / `paymenthistory2` DPD (days-past-due) code strings from the Account table into customer-level delinquency features — including `payment_history_avg_dpd_0_29_bucket` and `min_months_last_30_plus`, identified as the two highest-gain predictors in the bank's own benchmark model.
- Engineered credit utilisation, past-due exposure, account tenure, and enquiry-frequency features via multi-table aggregation (`groupby` + merge across Demographics ↔ Account ↔ Enquiry).
- Constant-column removal, PII/date-column drops, mode/median imputation, IQR (Tukey) outlier capping, Yeo-Johnson skewness correction, and cardinality-aware categorical encoding (OHE / label encoding).

### Phase 3 — Split, Scaling & Imbalance Correction
Stratified 80/20 train-test split, `StandardScaler`, and **SMOTE applied only on the training partition** (post-split) to prevent data leakage into the test set.

### Phase 4–5 — Model Development & Tuning
**17 models trained** across five families — linear (Logistic Regression), kernel (SVM), tree (Decision Tree, Random Forest), boosting (AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost), deep learning (Keras MLP, TabNet), and a 4-model stacking ensemble — with `RandomizedSearchCV` and `Optuna` Bayesian tuning on the top boosting candidates.

### Phase 6–7 — Evaluation
Gini coefficient (industry-standard, `2×AUC − 1`) benchmarked against the bank's internal **37.9% Gini** target; PR-AUC prioritised over ROC-AUC due to class imbalance; decile rank-ordering to confirm monotonic risk discrimination.

### Phase 8 — Interpretability
Global SHAP beeswarm/bar importance, SHAP dependence plots, per-customer local explanations formatted as **regulatory adverse-action reason codes**, LIME cross-validation of SHAP findings, and permutation importance / partial dependence plots.

### Phase 9–11 — Calibration & Stability Monitoring
Reliability diagrams (raw vs. Platt vs. isotonic calibration), **KS statistic**, **Population Stability Index (PSI)** for score drift, **Characteristic Stability Index (CSI)** for feature-level drift, and Weight-of-Evidence / Information Value ranking.

### Phase 12 — Scorecard Construction
Classic **PDO (Points-to-Double-Odds) scorecard** built from WOE-transformed features and a logistic regression base — the same construction method used in traditional bank scorecards — then applied back to customers to validate rank-ordering.

### Phase 13–20 — Extended Validation
Champion/challenger framework, ADASYN & Borderline-SMOTE sampling comparison, bootstrap AUC-difference significance testing, learning-curve bias/variance diagnostics, a **fairness check (80% rule)**, and a pseudo out-of-time (OOT) stability test simulating early vs. late origination cohorts.

---

## 4. Results

| Metric | Champion Model (XGBoost, Tuned) |
|---|---|
| **AUC-ROC** | 0.6926 |
| **Gini Coefficient** | **38.52%** (vs. 37.9% benchmark ✅) |
| **KS Statistic** | 31.83 |
| **PSI (train vs. test)** | 0.0031 🟢 Stable |
| **F1-Score (minority class)** | 0.1354 |
| **Operating threshold** | 0.75 (cost-matrix optimised) |
| **Est. annualised net value added** | $4,707,113 |

### Visual Artifacts

#### 1. Model Benchmarking & Champion Selection
Compared performance across 16 candidate architectures spanning linear, kernel, tree, boosting, deep learning, and ensemble families (Logistic Regression, Random Forest, LightGBM, TabNet, ANN, XGBoost, and more — full table below).
![Model Performance Comparison](results/model_comparison.png)
* [🔍 View High-Resolution Chart](https://raw.githubusercontent.com/puravi-predicts/credit-risk-scorecard-validation/main/results/model_comparison.png)

#### 2. Global Interpretability & SHAP Analysis
Identified top credit risk drivers using SHAP tree explainers.
![SHAP Global Importance](results/shap_summary.png)
* [🔍 View High-Resolution Chart](https://raw.githubusercontent.com/puravi-predicts/credit-risk-scorecard-validation/main/results/shap_summary.png)

#### 3. Scorecard Rank Ordering
Validated monotonic default rate behavior across risk deciles (Decile 1 to Decile 10).
![Decile Analysis](results/decile_rank_order.png)
* [🔍 View High-Resolution Chart](https://raw.githubusercontent.com/puravi-predicts/credit-risk-scorecard-validation/main/results/decile_rank_order.png)

#### 4. Population Stability (PSI) Monitoring
Verified score distribution consistency between train (reference) and test (current) samples (PSI = 0.0031).
![PSI Monitoring](results/psi_ks_monitoring.png)
* [🔍 View High-Resolution Chart](https://raw.githubusercontent.com/puravi-predicts/credit-risk-scorecard-validation/main/results/psi_ks_monitoring.png)

---

**Model comparison (Gini %, unSMOTE'd test set):**

| Model | Gini (%) |
|---|---:|
| **XGBoost (Tuned)** | **38.52** |
| LightGBM (Optuna) | 36.33 |
| Logistic Regression (baseline) | 35.55 |
| XGBoost (base) | 33.45 |
| WOE-LR Scorecard | 33.95 |
| LightGBM (base) | 32.36 |
| ANN (MLP) | 31.99 |
| CatBoost | 31.38 |
| Random Forest (base) | 29.56 |
| Stacking Ensemble | 29.09 |
| Gradient Boosting | 28.95 |
| ADASYN comparison run | 30.45 |
| SVM (RBF) | 25.32 |
| TabNet | 25.29 |
| AdaBoost | 23.54 |
| Decision Tree | 3.57 |

**Key finding:** tuned boosting models consistently outperform linear and deep-learning baselines on this dataset — a champion/challenger test confirmed no other candidate model beat XGBoost (Tuned) on Gini, so it retained production status without requiring further statistical testing.

**Governance note:** the fairness check (80% rule, proxy analysis) on the champion model **failed** — flagged here deliberately, in line with model-validation practice, rather than hidden. A production deployment would require bias mitigation and a full disparate-impact review before go-live.

---

## 5. Top Predictive Drivers (SHAP)

- **`payment_history_avg_dpd_0_29_bucket`** — engineered from raw payment-history strings; strongest single predictor
- **`min_months_last_30_plus`** — recency of serious delinquency
- **`feature_3`** (credit-score proxy) — bad-credit customers cluster at lower values
- Credit utilisation and recent (90-day) enquiry frequency — consistent with classic bureau risk theory: *rising utilisation + rising enquiries + deteriorating payment history = elevated default risk*

---

## 6. Repository Structure

```
credit-risk-scorecard-validation/
├── README.md
├── requirements.txt
├── notebooks/
│   └── credit_risk_scorecard_pd_model.ipynb
├── results/
│   ├── model_comparison.png
│   ├── shap_summary.png
│   ├── decile_rank_order.png
│   └── psi_ks_monitoring.png
└── docs/
    └── model_card.md
```

---

## 7. How to Run

```bash
git clone https://github.com/puravi-predicts/credit-risk-scorecard-validation.git
cd credit-risk-scorecard-validation
pip install -r requirements.txt
jupyter notebook notebooks/credit_risk_scorecard_pd_model.ipynb
```

> **Note:** the underlying dataset was provided as part of a structured training case study. Raw data is not redistributed here; the notebook documents the full schema and transformation logic so the pipeline can be reproduced against any similarly-structured bureau dataset.

---

## 8. What This Project Demonstrates

- End-to-end **PD model development lifecycle**, not just a single trained classifier
- Leak-free preprocessing discipline (train-only fitting, post-split SMOTE)
- Industry-standard credit risk validation: **Gini, KS, PSI, CSI, IV, calibration**
- Translation of a black-box model into an **auditable, points-based scorecard**
- Regulatory-style interpretability (SHAP adverse-action reason codes)
- Honest reporting of a **failed fairness check**, reflecting real model-governance practice rather than a curated "everything worked" narrative

---

*Developed as part of applied credit risk modeling work, following model-validation methodology used in banking and financial-services risk functions.*