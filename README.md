# Telco Customer Churn Prediction

Predicting which telecom customers are likely to churn, and identifying the drivers behind
it, so the business can target retention effort where it pays off.

## Problem

Retaining an existing customer is cheaper than acquiring a new one. The task is a binary
classification problem: for each customer, predict whether they will churn. The class is
imbalanced (26.5% churn), so **recall on the churn class is the primary metric** rather than
accuracy: a model that never predicts churn would score 73.5% accuracy while catching zero
churners. Missing a churner (a false negative) costs a lost customer and their lifetime
value; a false positive only costs a retention offer, so the model is tuned to catch as many
churners as possible.

## Dataset

IBM sample Telco Customer Churn dataset: 7,043 customers, 21 columns.

- **Target:** `Churn` (Yes/No)
- **Demographics:** gender, senior citizen, partner, dependents
- **Account:** tenure, contract, paperless billing, payment method, monthly and total charges
- **Services:** phone, multiple lines, internet, online security/backup, device protection,
  tech support, streaming TV/movies

Source file: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Project structure

```
data/
  raw/           original dataset
  processed/     cleaned data, engineered features, model comparison, feature importance
figures/         static charts exported from the notebooks
models/          serialized final model (churn_model.joblib)
notebook/
  01_EDA.ipynb                 exploratory analysis and class balance
  02_data_cleaning.ipynb       cleaning with documented reasoning
  03_feature_engineering.ipynb derived features and category cleanup
  04_modeling.ipynb            model training and comparison
  05_evaluation.ipynb          recall-focused evaluation and drivers
  06_plotly_dashboard.ipynb    interactive charts and business recommendations
requirements.txt
```

## Approach

- **Cleaning:** 11 blank `TotalCharges` values correspond exactly to `tenure == 0` (new,
  unbilled customers) and are set to 0. Dtypes are corrected per column; no blanket casting.
  IQR analysis found no continuous outliers requiring treatment.
- **Feature engineering:** redundant `No internet service` / `No phone service` levels are
  collapsed to `No`; tenure is bucketed for reporting; an add-on service count is added.
- **Modeling:** encoding and scaling run inside a scikit-learn `Pipeline` fitted on the
  training split only (no leakage). Class imbalance is handled with
  `class_weight='balanced'`. Three models are compared: Logistic Regression, Random Forest,
  and Histogram Gradient Boosting.

## Key findings

- Churn concentrates in **month-to-month contracts**, **fiber-optic internet**,
  **electronic-check payment**, and the **first 12 months** of tenure.
- Longer tenure and one/two-year contracts are the strongest protective factors.
- **Logistic Regression with `class_weight='balanced'` is the recommended model:** highest
  churn recall (~0.79) and highest ROC-AUC (~0.84) of the three, with directly interpretable
  coefficients.

| Model | Churn recall | Churn precision | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.79 | 0.51 | 0.84 |
| Histogram Gradient Boosting | 0.75 | 0.52 | 0.83 |
| Random Forest | 0.47 | 0.62 | 0.83 |

## How to run

```bash
pip install -r requirements.txt
```

Run the notebooks in order (`01` through `06`). Each reads the raw data or the outputs of the
previous step, so the full pipeline reproduces `data/processed/`, `figures/`, and
`models/churn_model.joblib`. To execute non-interactively:

```bash
cd notebook
jupyter nbconvert --to notebook --execute --inplace 01_EDA.ipynb
```

`06_plotly_dashboard.ipynb` uses the connected Plotly renderer, so an internet connection is
needed to view its interactive charts.
