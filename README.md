# Vehicle Insurance Fraud Detection
### Python · Machine Learning · XGBoost · SHAP | Insurance Analytics Portfolio

---

## Business Problem

Insurance fraud costs the U.S. industry an estimated **$40 billion per year** (FBI, 2023), adding **$400–$700** to every household's annual premiums. Vehicle insurance fraud — staged accidents, phantom passengers, exaggerated injuries — is one of the most common and costly forms.

Traditional fraud detection relies on manual adjuster suspicion. This project replaces gut instinct with a data-driven scoring system.

> **Core question:** *What combination of policyholder behaviour, policy type, and claim circumstances best predicts fraud — and can we catch it before the cheque is written?*

---

## Key Findings

| Finding | Detail |
|---------|--------|
| **Strongest fraud signal** | Address change within 6 months of claim — by far the highest SHAP value |
| **Timing pattern** | Fraud peaks when accidents occur **8–15 days** after policy start — "early claim" fraud |
| **Agent channel risk** | External agents are disproportionately linked to fraudulent claims |
| **Age pattern** | Policyholders aged 16–25 show significantly higher fraud rates |
| **No police report** | Claims without a police report are materially more likely to be fraudulent |
| **Best model** | XGBoost — highest ROC-AUC with tuned threshold for fraud recall |

---

## Project Structure

```
vehicle_insurance_fraud_detection/
│
├── vehicle_insurance_fraud_detection.ipynb   ← Full analysis notebook
└── README.md                                 ← This file
```

---

## Methodology

### Pipeline Overview

```
Raw Data → EDA → Cleaning → Train/Test Split → Encoding → SMOTE → Model Training → Evaluation → SHAP → Risk Scoring
```

### Models Trained & Compared

| Model | Role |
|-------|------|
| Logistic Regression | Linear baseline + regulatory explainability |
| Decision Tree | Simple non-linear baseline |
| Random Forest | Ensemble to reduce overfitting |
| XGBoost | Primary model — best ROC-AUC |
| LightGBM | Highest fraud recall — catch-all mode |

### Key Technical Decisions

**Why SMOTE?**
Only ~6% of claims are fraudulent. Without resampling, models learn to predict "legitimate" for everything and achieve 94% accuracy while catching zero fraud. SMOTE generates synthetic fraud samples in training data only — the test set retains the real distribution.

**Why tune the threshold?**
Default 0.5 threshold causes the model to under-flag fraud. By lowering to 0.21 (XGBoost), we trade some precision for significantly higher recall — the right trade-off when missing fraud is costlier than a false alarm.

**Why SHAP?**
A black-box "fraud score" isn't actionable for a claims team. SHAP translates model predictions into feature-level explanations — telling investigators *why* a claim was flagged, not just *that* it was flagged.

---

## Tools & Libraries

| Library | Purpose |
|---------|---------|
| `pandas`, `numpy` | Data manipulation |
| `matplotlib`, `seaborn` | Visualisation |
| `scikit-learn` | Preprocessing, models, evaluation |
| `imbalanced-learn` | SMOTE for class imbalance |
| `xgboost` | Gradient boosting |
| `lightgbm` | Fast gradient boosting |
| `shap` | Model explainability |

---

## Fraud Risk Tier System

The final output is a 4-tier risk scoring system a claims team can operationalise:

| Tier | Fraud Probability | Recommended Action |
|------|------------------|--------------------|
| Low Risk | 0–15% | Standard processing |
| Medium Risk | 15–30% | Flag for secondary review |
| High Risk | 30–50% | Specialist investigation within 48 hrs |
| Critical — Hold | 50%+ | Hold payment pending investigation |

---

## Business Recommendations

1. **Deploy XGBoost as the primary fraud scoring model** with a 0.21 threshold — route claims above this for review before payout
2. **Flag all early claims** — any claim within 30 days of policy start triggers enhanced review
3. **Audit external agent channels** — introduce additional verification steps for externally-submitted claims
4. **Automate address-change detection** — flag any claim where policyholder changed address within 6 months
5. **Retrain quarterly** — fraud patterns evolve; static models decay in performance over time

---

## Dataset

| Detail | Info |
|--------|------|
| Records | ~15,000 insurance claims |
| Features | 33 variables (demographics, vehicle, accident, policy details) |
| Target | `FraudFound_P` — fraudulent (1) or legitimate (0) |
| Class imbalance | ~6% fraud, ~94% legitimate |

---

## How to Run

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm shap

# Open notebook
jupyter notebook vehicle_insurance_fraud_detection.ipynb
```

Run all cells sequentially. The notebook is self-contained — data loads automatically from a public Google Drive link.

---

*Part of a data analytics portfolio covering SQL, Python, R, Tableau, and Power BI across Healthcare, Fintech, E-commerce, Real Estate, Insurance, and Entertainment domains.*
