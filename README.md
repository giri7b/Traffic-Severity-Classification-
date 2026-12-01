# Traffic Severity Classification

An end-to-end machine learning pipeline for classifying the severity of US traffic incidents (scale 1–4) using temporal, weather, and road-infrastructure features from the [US Accidents dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents).

The pipeline covers data exploration, feature engineering, model benchmarking, hyperparameter tuning, error analysis, and a zero-shot LLM comparison against the trained model.

---

## Overview

- **Task:** Multi-class classification of traffic incident severity (1 = minimal disruption, 4 = severe disruption)
- **Dataset:** 100,000 records sampled from the US Accidents dataset, 46 raw columns
- **Best model:** Tuned LightGBM
- **Result:** 92.4% accuracy, Quadratic Weighted Kappa (QWK) of 0.846 on held-out test data

---

## Pipeline Steps

1. **Data Loading & Exploration** — load a 100K-row sample, inspect structure, missingness, and class distribution
2. **Exploratory Data Analysis (EDA)** — severity class distribution, missing-value heatmap, temporal patterns (hour of day, day of week), weather and correlation analysis
3. **Preprocessing & Feature Engineering** — impute missing values, drop non-informative columns, and engineer 15+ new features (temporal extraction, weather categories, road-feature interactions, day/night and weekend flags)
4. **Modeling Preparation** — separate features/target, split categorical columns by cardinality, stratified train/test split
5. **Preprocessing Pipeline** — `ColumnTransformer` combining median imputation + scaling (numeric) and constant imputation + one-hot encoding (categorical)
6. **Modeling & Evaluation** — benchmark Random Forest, LightGBM, and XGBoost with class weighting to address severe class imbalance
7. **Feature Importance Analysis** — permutation importance and tree-based feature importances for the best model
8. **Hyperparameter Tuning** — `GridSearchCV` over the best-performing model
9. **Final Predictions & Error Analysis** — confusion matrix, per-class error rates, error patterns by hour and weather condition
10. **Model Saving** — persist the best model and generate example predictions
11. **LLM Comparison** — generate structured zero-shot prompts and compare an LLM's severity judgments against the trained model's predictions on representative test samples

---

## Key Features Engineered

| Category | Features |
|---|---|
| Temporal | `Start_Hour`, `Start_DayOfWeek`, `Start_Month`, `Start_Year`, `Is_Weekend`, `Is_Night`, `Duration_Minutes` |
| Weather | `Weather_Category`, `Temperature_Category` |
| Road Infrastructure | `Road_Feature_Count`, `Junction_Signal`, `Crossing_Stop` |
| Light Conditions | `Sunrise_Sunset_Binary`, `Civil_Twilight_Binary`, `Nautical_Twilight_Binary`, `Astronomical_Twilight_Binary` |

---

## Results

### Model Comparison

| Model | Accuracy | MAE | QWK |
|---|---|---|---|
| Random Forest | 91.09% | 0.0895 | 0.8193 |
| LightGBM | 92.43% | 0.0761 | 0.8461 |
| **Tuned LightGBM (final)** | **92.43%** | **0.0761** | **0.8461** |

### Top Predictive Features
1. `Duration_Minutes`
2. `Start_Lng`
3. `Pressure(in)`
4. `Start_Lat`
5. `Temperature(F)`

### Class Imbalance & Error Analysis
The dataset is heavily imbalanced across severity classes:

| Severity | Share of Data | Error Rate |
|---|---|---|
| 1 | 0.10% | 85.0% |
| 2 | 55.03% | 6.4% |
| 3 | 44.84% | 8.8% |
| 4 | 0.03% | 100.0% |

Class weighting was applied during training to counter this imbalance. Despite strong overall accuracy, the model struggles significantly on the two minority classes (1 and 4), which make up under 0.15% of the data combined — this is why **Quadratic Weighted Kappa**, rather than raw accuracy, is used as the primary evaluation metric, since it accounts for the ordinal nature of severity and penalizes larger misclassifications more heavily.

### LLM Baseline Comparison
A zero-shot evaluation harness generates structured prompts describing an incident's time, weather, road features, and duration, then asks an LLM to rate severity on the same 1–4 scale. This provides a baseline comparison against the trained model's predictions on a representative sample stratified across severity classes.

---

## Tech Stack
- **Data processing:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Modeling:** scikit-learn, LightGBM, XGBoost
- **Imbalanced data:** imbalanced-learn (SMOTE)
- **Model interpretation:** eli5 (permutation importance)
- **Persistence:** joblib

---

## Project Structure
```
TrafficSeverity.ipynb   — full pipeline: EDA, feature engineering, modeling, tuning, error analysis, LLM comparison
best_model_lightgbm.pkl — saved final model (generated on run)
*.png                   — generated plots (severity distribution, missing values, confusion matrices, error analysis)
```

---

## Running the Notebook
1. Open in Google Colab (uses `google.colab.drive` for dataset access) or adapt the file path for local use.
2. Place the [US Accidents dataset](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) CSV at the path referenced in the data-loading cell.
3. Run cells sequentially. The LLM comparison section requires manual input of an LLM's severity ratings for the generated prompts.

---

## Notes
- Hyperparameter tuning used a lightweight grid (2 values per parameter, 3-fold CV) due to compute constraints; it did not meaningfully improve over the untuned LightGBM model.
- The dataset's extreme class imbalance (classes 1 and 4 combined make up ~0.13% of samples) is a known limitation — future work could explore oversampling minority classes (SMOTE is imported but not yet applied in the modeling pipeline) or a severity-weighted loss function.
