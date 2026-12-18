# Level 2: House Price Prediction (Regression)

**Internship:** Oasis Infobyte (OIBSIP)  
**Track:** Data Analytics — Level 2  
**Folder:** `OIBSIP/DataAnalytics-L2-HousePricePrediction/`

## Overview
This project builds and compares regression models to predict median house values from housing and demographic features, pairing exploratory data analysis with cross-validated model evaluation and diagnostic plots.

## Dataset
- **Primary / Fallback:** `sklearn.datasets.fetch_california_housing` (`MedHouseVal`, loaded automatically if no local CSV is present)
- **Optional Local CSV:** `housing.csv` (e.g., California Housing Prices with `median_house_value` and categorical features one-hot encoded in preprocessing)
- **Data Cleaning:** Checked data types, missing values, and summary statistics; dropped duplicate rows before splitting.

## Methodology
1. **Exploratory Data Analysis:** Plotted target distribution and numeric feature correlations (`Images/eda_correlation.png`).
2. **Train / Test Split & Encoding:** Applied `pd.get_dummies(..., drop_first=True)` when needed and split data 80/20 (`random_state=42`).
3. **Modeling & Pipelines:**
   - **Linear Regression** with `StandardScaler` inside a `Pipeline`
   - **Ridge Regression** (`alpha=1.0`) with `StandardScaler` inside a `Pipeline`
   - **Random Forest Regressor** (`n_estimators=200`, `max_depth=20`, `random_state=42`)
4. **Validation & Metrics:** Evaluated 5-fold cross-validation $R^2$ plus holdout **MAE**, **RMSE**, and $R^2$.
5. **Diagnostics & Interpretability:** Generated actual-vs-predicted and residual plots (`Images/model_diagnostics.png`) and top Random Forest feature importances (`Images/feature_importance.png`).

## Visualizations
- **Target Distribution & Correlation Heatmap:** `Images/eda_correlation.png`
- **Actual vs. Predicted & Residuals:** `Images/model_diagnostics.png`
- **Top Feature Importances:** `Images/feature_importance.png`

## Repository Structure
- `Task_HousePrice_Prediction.ipynb` — End-to-end EDA, pipelines, CV comparison, and plotting notebook
- `Images/eda_correlation.png` — Target histogram and correlation matrix
- `Images/model_diagnostics.png` — Fit and residual diagnostics for the top model
- `Images/feature_importance.png` — Horizontal bar chart of Random Forest feature importances
- `README.md` — Project overview, methodology, and repository structure
