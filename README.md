#  Cardio Risk Predictor

A machine learning project that predicts the likelihood of cardiovascular disease based on patient health data and clinical notes.

---

##  Project Overview

Cardiovascular disease is one of the leading causes of death worldwide. This project builds an end-to-end binary classification pipeline — from raw data cleaning to a tuned, deployment-ready model — to predict whether a patient is at risk of cardiovascular disease (`cardio = 1`) or not (`cardio = 0`).

The pipeline handles both **structured numerical/categorical features** (age, BMI, blood pressure, cholesterol, etc.) and **unstructured text** (patient visit notes), combining them through a unified `sklearn` pipeline.

---

##  Dataset

- **Source:** `heart_data.csv`
- **Records:** ~70,000 patients (after cleaning)
- **Target Column:** `cardio` — `0` (no disease) / `1` (cardiovascular disease present)


##  Workflow

### 1. Data Cleaning (`Cleaning.ipynb`)

- Dropped irrelevant columns (`index`, `id`)
- Renamed columns for consistency
- Handled missing values:
  - `cholest` → filled with mode
  - `bmi` → filled with mean
  - `bmi_cat` → derived from BMI using standard WHO thresholds
  - `notes` → filled with `"no notes"`
- Converted `age` from days to years
- Applied sanity filters for physiologically impossible values:
  - `height` in [50, 250] cm
  - `weight` in [15, 200] kg
  - `ap_hi` in [70, 250], `ap_lo` in [40, 180], with `ap_hi ≥ ap_lo`
  - `bmi` in [10, 50]
- Removed duplicate rows
- Detected outliers using the IQR method — retained them (health data: rare cases carry clinical significance)
- Exported to `cleaned_data.csv`

### 2. Exploratory Data Analysis (`EDA.ipynb`)

- Distribution plots for numerical features (age, BMI, blood pressure)
- Boxplots of numerical features vs. `cardio` target
- Correlation heatmap for numeric columns
- Count plots for categorical features (cholesterol, gender, smoking, alcohol, activity)
- Target class distribution — approximately balanced dataset
- Cross-tabulations and stacked bar charts for each categorical feature vs. `cardio`
- Scatter plots: `ap_hi` vs `ap_lo`, `age` vs `bmi`, both colored by `cardio`

### 3. Modeling (`modeling.ipynb`)

- Stratified train/test split (80/20, `random_state=42`) to preserve class balance
- **Preprocessing pipeline** using `ColumnTransformer`:
  - Numerical features → `StandardScaler`
  - Text (`notes`) → `TfidfVectorizer` (max 5000 features, bigrams, custom stop words preserving negations)
- **Models evaluated via 10-fold cross-validation:**
  - Logistic Regression
  - Random Forest
  - XGBoost ✅ *(best performer)*
  - Linear SVM
- **Hyperparameter tuning:**
  - `RandomizedSearchCV` (30 iterations, 5-fold CV) for broad search
  - `GridSearchCV` for fine-tuned search around best params
- **Final model:** XGBoost pipeline saved via `joblib`

---

##  Results

| Metric             | Value         |
|--------------------|---------------|
| Baseline Accuracy  | ~51%          |
| Final Test Accuracy| **73.15%**    |
| Train Accuracy     | ~73.70%       |
| Train–Test Gap     | ~0.55%        |
| Overfitting        | ✅ None detected |

**Confusion Matrix findings:** The model handles both classes reasonably well. False positives (1587) and false negatives (2088) remain — expected at this accuracy level on a noisy health dataset.

**Top predictive features** (XGBoost feature importance): `bmi`, `ap_hi`, `ap_lo`, `age`  
**Least predictive:** `smoke`, `alco`

---

##  Making Predictions

After training, use the saved pipeline to predict on new patients:

```python
import joblib
import pandas as pd

model = joblib.load("final_pipeline.pkl")

def predict_patient(pipeline_model, age, gender, ap_hi, ap_lo,
                    cholest, gluc, smoke, alco, active, bmi, notes):
    df = pd.DataFrame([{
        "age": age, "gender": gender, "ap_hi": ap_hi, "ap_lo": ap_lo,
        "cholest": cholest, "gluc": gluc, "smoke": smoke, "alco": alco,
        "active": active, "bmi": bmi, "notes": notes
    }])
    pred = pipeline_model.predict(df)[0]
    proba = pipeline_model.predict_proba(df)[0][1]
    return pred, proba

pred, proba = predict_patient(
    model,
    age=59, gender=0, ap_hi=112, ap_lo=83,
    cholest=3, gluc=3, smoke=1, alco=1, active=0,
    bmi=22.1, notes="chest pain"
)

print("Prediction:", "At Risk" if pred == 1 else "Not at Risk")
print(f"Probability of Cardio Disease: {proba:.2%}")
```

---


##  Tech Stack

- **Language:** Python 3.x
- **Data:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **ML:** scikit-learn, XGBoost
- **NLP:** scikit-learn TfidfVectorizer
- **Persistence:** joblib

### Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib
```

---

##  Key Design Decisions

- **Kept outliers:** Health datasets often contain rare but medically significant cases. Removing IQR-flagged outliers after applying sanity filters would discard real patient variability.
- **BMI over height/weight:** BMI is a WHO-recognized cardiovascular risk indicator. Keeping all three (height, weight, BMI) introduces multicollinearity — BMI alone was retained.
- **Preserved negation stop words:** Standard stop word lists remove "no", "not", etc. Since patient notes contain clinically meaningful negations (e.g., "no chest pain"), a custom stop word list was used that preserves these terms.
- **XGBoost chosen over Random Forest/LR/SVM:** Best cross-validation performance with negligible train–test gap, confirming generalization without overfitting.
- **Stratified split:** Ensures the train and test sets maintain the same class ratio as the full dataset, giving a reliable accuracy estimate.

---

##  Limitations

- Dataset is sourced from a single collection — results may not generalize across all populations.
- Patient notes (`notes`) are often missing or generic (`"no notes"`), limiting NLP signal.
- 73% accuracy is reasonable for this type of health classification but not sufficient for clinical deployment without further validation.
- Model is not a substitute for professional medical diagnosis.

---

##  License

This project is intended for educational and portfolio purposes.

---
