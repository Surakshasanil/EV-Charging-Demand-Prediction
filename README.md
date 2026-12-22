# EV Charging Demand Prediction and Usage Pattern Analysis

A machine learning project that analyses electric vehicle (EV) charging sessions, predicts how much energy a session will use, classifies sessions as high or normal demand, forecasts daily demand, explains the models, and presents everything in an interactive Streamlit dashboard.

## Project overview

An EV charging session is one plug-in event: a driver connects a vehicle to a charger, charges, and disconnects. This project uses about 72,800 sessions (Sep 2021 to Sep 2022) to answer:

- How much energy (kWh) will a charging session use? (regression)
- Is a session a high-demand or normal-demand session? (classification)
- How much total energy will be needed tomorrow? (time-series forecasting)
- Which factors drive demand? (feature importance, SHAP, LIME)

Business uses: demand forecasting, charging station planning, capacity planning, peak demand management, charger utilisation analysis and operational optimisation.

## Dataset

`ChargingRecords.csv`: 72,856 charging sessions, 2,118 chargers, 14 location types.

| Column | Meaning |
|---|---|
| UserID, ChargerID | Driver and charger identifiers |
| ChargerCompany, ChargerType | Encoded as 0 and 1 (the dataset does not name them) |
| Location | Hotel, apartment, public area, resort, and so on |
| StartDay, StartTime, EndDay, EndTime | When the session started and ended |
| Duration | Session length in minutes |
| Demand | Energy delivered in kWh (target) |

## Files in this repository

| File | Purpose |
|---|---|
| `EV_Charging_Analysis.ipynb` | Full analysis: cleaning, EDA, features, models, SHAP and LIME |
| `app.py` | Streamlit dashboard |
| `ChargingRecords.csv` | Original dataset |
| `charging_clean.csv` | Cleaned data |
| `charging_features.csv` | Data with engineered features |
| `best_regressor.pkl`, `best_classifier.pkl` | Saved Random Forest models (joblib) |
| `threshold.json` | High-demand threshold (median of training demand) |
| `regression_results.csv`, `classification_results.csv` | Model comparison tables |
| `forecast_test.csv` | Forecast vs actual for the last 60 days |
| `importance_regression.csv`, `importance_classification.csv` | Feature importance |
| `requirements.txt` | Python dependencies |

## Workflow

1. **Data cleaning:** removed 13 duplicate rows and 17 rows with negative duration, built real datetime columns from the text columns.
2. **EDA:** demand by location, charger type, company, hour, weekday and month; correlation heatmap.
3. **Feature engineering:**
   - Calendar features: hour, day of week, month, weekend flag, time of day, cyclical hour.
   - History features: the user's previous average demand, the charger's previous average demand, location-by-hour average, sessions so far, hours since the user's last session. These use only earlier sessions.
4. **Regression:** Linear Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM.
5. **Classification:** Logistic Regression, Decision Tree, Random Forest, KNN, SVM, XGBoost, LightGBM. High demand means demand at or above the training median (about 14.2 kWh).
6. **Class imbalance:** tested Random Oversampling, SMOTE and ADASYN on a stricter target (top 20% of sessions).
7. **Forecasting:** daily total demand with a Random Forest on lag features.
8. **Explainability:** permutation importance, SHAP and LIME.
9. **Dashboard:** Streamlit app with filters, charts, live predictions and model comparison.

## Key design decisions

- **No data leakage.** `Duration` is only known after a session ends, so it is not used as a feature. (Adding it would raise R² from about 0.36 to about 0.80, but the model could no longer predict a session in advance.)
- **Time-based split.** Models train on the first 80% of sessions and are tested on the most recent 20%, like real forecasting.
- **History features use the past only,** so a row's own demand never leaks into its features.
- **Threshold from training data only.**

## Results (test set: most recent 20% of sessions)

### Regression

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Random Forest** | **8.061** | **11.103** | **0.363** |
| XGBoost | 8.102 | 11.173 | 0.355 |
| LightGBM | 8.170 | 11.196 | 0.353 |
| Decision Tree | 8.352 | 11.487 | 0.318 |
| Linear Regression | 8.509 | 11.492 | 0.318 |
| Gradient Boosting | 8.786 | 11.815 | 0.279 |

### Classification (high vs normal demand)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | 0.729 | 0.699 | 0.780 | 0.737 | **0.814** |
| XGBoost | 0.727 | 0.710 | 0.744 | 0.727 | 0.813 |
| LightGBM | 0.723 | 0.713 | 0.724 | 0.719 | 0.812 |
| Decision Tree | 0.709 | 0.682 | 0.756 | 0.717 | 0.794 |
| Logistic Regression | 0.713 | 0.696 | 0.729 | 0.712 | 0.790 |
| SVM | 0.717 | 0.692 | 0.756 | 0.722 | 0.788 |
| KNN | 0.710 | 0.685 | 0.752 | 0.717 | 0.785 |

### Class imbalance experiment (top 20% as "high demand")

| Strategy | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| No resampling | 0.831 | 0.727 | 0.379 | 0.498 | 0.846 |
| Random Oversampling | 0.778 | 0.500 | 0.722 | 0.591 | 0.848 |
| SMOTE | 0.822 | 0.620 | 0.505 | 0.557 | 0.843 |
| ADASYN | 0.821 | 0.609 | 0.531 | 0.568 | 0.842 |

Oversampling roughly doubles recall of high-demand sessions at the cost of precision. ROC-AUC barely changes, so resampling mainly shifts the decision point.

### Daily demand forecast (last 60 days)

| Method | MAE (kWh/day) | RMSE | MAPE |
|---|---|---|---|
| Same weekday last week | 614.16 | 942.22 | 23.06% |
| **Random Forest (lag features)** | **509.84** | **743.88** | **20.09%** |

## Key findings

- Evening charging peaks around 18:00.
- Usage is highly concentrated: the top 10% of chargers deliver about 66% of the energy, and about half of the chargers have fewer than 10 sessions.
- Apartments and public areas have the most sessions. Accommodation and bus garage sessions are the largest per session, but those locations have few sessions.
- The strongest predictors of demand are the user's past average demand, the charger's past average demand, and time since the user's last session. Time of day and location matter less.
- Model choice mattered little: boosting models did not beat Random Forest, so the limit is the information in the features.

## Dashboard

Five tabs, driven by sidebar filters (location, charger type, company, date range):

1. **Overview:** KPIs, sessions and average demand by location, charger type and company, most and least used chargers.
2. **Time patterns:** daily demand, hourly patterns, weekday-by-hour table, demand forecast.
3. **Predict:** predicted kWh and probability of high demand for a new session.
4. **Model performance:** regression and classification comparison.
5. **Feature importance:** what drives the predictions.

## Setup and run

```bash
git clone https://github.com/SurakshaSanil/EV-Charging-Demand-Prediction.git
cd EV-Charging-Demand-Prediction
pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard opens at `http://localhost:8501`. To rerun the analysis, open `EV_Charging_Analysis.ipynb` in Jupyter and run the cells in order.

**Note:** the `.pkl` files were saved with scikit-learn 1.10.0. If you see a version warning when loading them, install that version (`pip install scikit-learn==1.10.0`) or rerun the notebook to recreate the models. Only load pickle files you trust.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, imbalanced-learn, SHAP, LIME, matplotlib, seaborn, Streamlit, joblib.

## Limitations and future work

- R² of about 0.36 is modest because energy depends on how long a driver stays and on battery size, which are not available in advance.
- Charger type and company are encoded as 0 and 1 without descriptions.
- Possible next steps: hyperparameter tuning, vehicle and battery data, multi-day forecasting, and cloud deployment of the dashboard.

## Author

Suraksha Sanil
