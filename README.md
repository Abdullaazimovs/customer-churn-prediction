# 📉 Telco Customer Churn Prediction

End-to-end ML project predicting telecom customer churn — from EDA to model
interpretability (SHAP) and a REST API for backend integration.

---

## 🎯 Problem & Why It Matters

Acquiring a new telecom customer costs **5–7× more** than retaining an existing one.
Predicting churn **before** the customer leaves lets the retention team make a targeted
offer (discount, upgrade, annual contract) and preserve revenue.

**ML task:** binary classification — probability that a customer will churn (`Churn = Yes`).
**Stakeholder:** retention / CRM team.

## 📊 Data

- **Source:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers × 20 features
- **Target:** `Churn` (Yes / No), **class imbalance ~26.5%**
- Features: demographics, subscribed services, contract type, payment method, charges.

## 🔍 Key Insights (EDA)

![Churn by category](reports/figures/churn_by_category.png)

- **Contract type dominates:** month-to-month churns at **42.7%** vs **2.8%** for two-year — a 15× gap.
- **Newcomers churn:** average tenure of churned customers is 18 months vs 38 for retained.
- **Add-ons retain:** without OnlineSecurity/TechSupport churn is ~42%, with them ~15% (product stickiness).
- **Non-obvious:** the *Electronic check* payment method churns at 45% vs ~15% for automatic payments.

**Churn profile:** a newcomer on a month-to-month contract, on an expensive Fiber optic plan,
without add-on services, paying manually via electronic check.

## 🤖 Approach & Results

Every model is a single `sklearn.Pipeline` (preprocessing + classifier), which prevents data
leakage and lets the exact same object be reused in the API.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **XGBoost** (final) | 0.52 | **0.81** | 0.63 | **0.846** |
| Random Forest | 0.52 | 0.79 | 0.63 | 0.843 |
| Logistic Regression | 0.50 | 0.78 | 0.61 | 0.842 |
| Decision Tree | 0.50 | 0.82 | 0.62 | 0.835 |
| KNN | 0.59 | 0.56 | 0.58 | 0.819 |

*(metrics for the churn class; 5-fold cross-validation; primary metric is ROC-AUC / recall, since accuracy is misleading under class imbalance)*

**Why XGBoost.** All models reached a similar ROC-AUC (~0.845) — the signal in the data is mostly
linear, so ensembles only marginally beat the baseline. XGBoost was chosen for the **best recall (0.81)**:
in a retention setting, missing a churner (false negative) is costlier than a false alarm. Logistic
Regression is kept as an interpretable baseline.

## 🧠 Interpretability (SHAP)

![SHAP beeswarm](reports/figures/shap_beeswarm.png)

SHAP confirms the churn drivers (`Contract`, `tenure`, `MonthlyCharges`, missing add-ons, `Electronic check`)
and provides **per-customer explanations** — the retention team sees *exactly what* to offer.
Four independent methods (EDA, LogReg weights, RF feature importance, SHAP) converge → the model is trustworthy.

## 🗂 Project Structure

```
├── data/raw/               # raw dataset
├── notebooks/
│   ├── 01_eda.ipynb              # EDA + insights
│   ├── 02_preprocessing.ipynb    # preprocessing pipeline
│   ├── 03_modeling.ipynb         # 5 models + comparison
│   └── 04_interpretability.ipynb # SHAP
├── src/
│   ├── preprocessing.py    # reusable ColumnTransformer
│   └── train.py            # train + save model
├── app/
│   └── main.py             # FastAPI /predict
├── models/model.joblib     # trained Pipeline
└── reports/figures/        # figures for README
```

## 🚀 How to Run

The project uses [uv](https://docs.astral.sh/uv/).

```bash
# 1. install dependencies
uv sync

# 2. (optional) retrain the model
uv run python src/train.py

# 3. start the API
uv run uvicorn app.main:app --reload
# Swagger UI: http://127.0.0.1:8000/docs
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":2,
       "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
       "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
       "StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month",
       "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
       "MonthlyCharges":85.7,"TotalCharges":171.4}'
# -> {"churn": true, "churn_probability": 0.8897}
```

## 🛠 Stack

Python · pandas · scikit-learn · XGBoost · SHAP · FastAPI · matplotlib/seaborn · uv
