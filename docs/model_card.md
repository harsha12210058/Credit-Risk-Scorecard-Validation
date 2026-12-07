
# MODEL CARD — Bank GoodCredit Credit Default Prediction Model

**Document generated:** 2026-07-11 00:26
**Model owner:** Credit Risk Analytics
**Status:** Candidate for production review

## 1. Intended Use
- **Primary use:** Predict probability of default (`Bad_label=1`) for new/existing credit
  customers, to support underwriting, limit-setting, and early collections targeting decisions.
- **Out of scope:** Not intended for use in employment, insurance, or any non-credit decisioning
  without a separate validation exercise.

## 2. Model Details
- **Champion algorithm:** XGBoost (Tuned)
- **Calibration method (recommended):** Platt
- **Operating threshold:** 0.75 (cost-matrix optimized; default 0.50 also available)
- **Training data:** 19,116 customers, 124 features (after engineering/encoding)
- **Class balancing:** SMOTE (training data only)

## 3. Performance Summary
- **AUC-ROC:** 0.6926
- **Gini Coefficient:** 38.52%  (Benchmark: 37.9%)
- **KS Statistic:** 31.83
- **PSI (train vs test, score-level):** 0.0031  (🟢 STABLE — no action needed)
- **F1-Score (minority class):** 0.1354

## 4. Interpretability
- Global drivers identified via SHAP (Phase 8.1) and permutation importance (Phase 8.5).
- Per-customer adverse-action reason codes available via SHAP waterfall (Phase 8.3),
  cross-checked against LIME (Phase 8.4).
- A fully transparent WOE-based points scorecard (Phase 12) is available as a lower-Gini,
  fully auditable alternative where full ML-model opacity is not acceptable to stakeholders.

## 5. Known Limitations
- All predictive features are anonymised bureau/demographic fields (`feature_1`…`feature_79`) —
  no business/regulatory interpretation of individual raw features is possible without the
  bureau's data dictionary.
- Evaluation uses a random 80/20 split, not a true chronological Out-of-Time split (see Phase 20)
  — production validation should re-run this notebook's evaluation suite on a dated OOT sample.
- No verified protected-class labels are present in the data; the fairness analysis in Phase 21
  is a methodology demonstration only and does not constitute a completed fair-lending audit.
- Illustrative cost-matrix and portfolio-size figures (Phase 18-19) are placeholders pending
  Finance/Credit Risk sign-off on real unit economics.

## 6. Monitoring Plan
- **PSI / CSI:** recompute monthly against the original development sample; escalate at PSI > 0.10,
  mandatory review at PSI > 0.25 (Phase 10.2-10.3).
- **Gini / KS drift:** recompute on a rolling window of confirmed-outcome accounts; investigate
  if Gini falls more than 3pp below 38.52%.
- **Champion-Challenger:** re-run Phase 17's bootstrap test whenever a new candidate model is
  proposed, before any production promotion decision.

## 7. Approval
| Role | Name | Date | Signature |
|---|---|---|---|
| Model Developer | | | |
| Model Validator | | | |
| Risk Committee Sign-off | | | |
