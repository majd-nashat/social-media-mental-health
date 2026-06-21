# Social Media Impact on Teen Mental Health

Binary classification project predicting teen depression from social media usage patterns.

## Dataset
- 1,200 records, 13 features
- Target: `depression_label` (0 = not depressed, 1 = depressed)
- Class imbalance: 97.4% vs 2.6%

## Pipeline

| Phase | Description |
|-------|-------------|
| 1 — EDA | Distributions, correlations, class imbalance, categorical breakdowns |
| 2 — Preprocessing | Label encoding, standard scaling, SMOTE oversampling |
| 3 — Modeling | Logistic Regression, Random Forest, XGBoost |
| 4 — Evaluation | Confusion matrix, ROC-AUC, F1, Precision-Recall curves |
| 5 — Insights | Feature importance, key findings |

## Results

| Model | Test F1 | ROC-AUC |
|-------|---------|---------|
| Logistic Regression | 0.588 | 0.994 |
| Random Forest | 0.909 | 1.000 |
| **XGBoost** ✓ | **0.923** | **1.000** |

**Winner: XGBoost** — F1 = 0.923, perfect recall on depressed class (catches all cases).

## Key Findings
1. `sleep_hours` — strongest negative predictor (less sleep = higher risk)
2. `daily_social_media_hours` — strongest positive predictor
3. `stress_level` + `anxiety_level` — high discriminative power
4. `addiction_level`, `academic_performance` — surprisingly weak predictors

## Project Structure
```
├── main.py                         ← Full pipeline (run this)
├── Social_Media_Impact_on_...csv   ← Dataset
├── figures/
│   ├── 01_eda.png
│   ├── 02_evaluation.png
│   └── 03_insights.png
└── models/
    ├── scaler.pkl
    ├── Logistic_Regression.pkl
    ├── Random_Forest.pkl
    └── XGBoost.pkl
```

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib
python main.py
```
