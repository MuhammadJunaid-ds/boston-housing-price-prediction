# Boston Housing Price Prediction

An end-to-end supervised machine learning regression project predicting median owner-occupied home values (`MEDV`) in Boston suburbs using domain-driven feature engineering, 5-fold cross-validation, ensemble modeling, and `GridSearchCV` hyperparameter tuning.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset Summary](#dataset-summary)
- [Repository Structure](#repository-structure)
- [Workflow & Methodology](#workflow--methodology)
- [Model Performance Comparison](#model-performance-comparison)
- [Visual Diagnostics](#visual-diagnostics)
- [Getting Started](#getting-started)
- [Key Takeaways](#key-takeaways)

---

## Project Overview

Predicting residential property prices from neighborhood, structural, and environmental indicators is a classic tabular regression problem. Starting from reproducible linear and tree-based baselines on raw features, this pipeline improves predictive accuracy by engineering non-linear interaction features, benchmarking ensemble algorithms with 5-fold cross-validation, and tuning a `GradientBoostingRegressor` via `GridSearchCV`.

---

## Dataset Summary

- **Dataset File:** `data/housing data.csv`
- **Dimensions:** 506 rows × 14 columns (13 predictor features + 1 continuous target `MEDV` in `$1,000s`)
- **Train/Test Split:** 75% Training (`379` rows) / 25% Testing (`127` rows), stratified on the binary Charles River indicator (`CHAS`) with `random_state=42`

| Feature | Description |
| :--- | :--- |
| `CRIM` | Per capita crime rate by town |
| `ZN` | Proportion of residential land zoned for lots over 25,000 sq. ft. |
| `INDUS` | Proportion of non-retail business acres per town |
| `CHAS` | Charles River dummy variable (`1` if tract bounds river; `0` otherwise) |
| `NOX` | Nitric oxides concentration (parts per 10 million) |
| `RM` | Average number of rooms per dwelling |
| `AGE` | Proportion of owner-occupied units built prior to 1940 |
| `DIS` | Weighted distances to five Boston employment centers |
| `RAD` | Index of accessibility to radial highways |
| `TAX` | Full-value property-tax rate per \$10,000 |
| `PTRATIO` | Pupil-teacher ratio by town |
| `B` | 1000(B<sub>k</sub> - 0.63)<sup>2</sup> where \(B_k\) is the proportion of Black residents by town |
| `LSTAT` | Percentage of lower status of the population |
| **`MEDV`** | **Target:** Median value of owner-occupied homes in `$1,000s` |

---

## Repository Structure

```text
boston-housing-price-prediction/
├── data/
│   └── housing data.csv               # Boston Housing dataset (506 rows, 14 columns)
├── images/
│   ├── feature_importances.png        # Feature importance bar chart
│   └── model_diagnostics.png          # Actual vs. Predicted & Residual diagnostic plots
├── boston_housing_predictor.ipynb     # Complete Jupyter Notebook (EDA, FE, Tuning & Evaluation)
├── requirements.txt                   # Python dependencies
└── README.md                          # Project documentation
```

---

## Workflow & Methodology

The Jupyter Notebook (`boston_housing_predictor.ipynb`) is structured into 8 clear stages:

1. **Data Loading & Inspection:** Loaded `housing data.csv` and verified data types and completeness (`506` non-null numeric records).
2. **Exploratory Data Analysis (EDA):** Examined summary statistics (`describe()`), feature histograms, and correlations with `MEDV`—identifying `RM` (`+0.70`) and `LSTAT` (`-0.74`) as the strongest predictors, as well as the `$50,000` upper cap (`MEDV = 50.0`).
3. **Baseline Benchmarking (13 Raw Features):** Evaluated `LinearRegression`, `DecisionTreeRegressor`, and `RandomForestRegressor` on the stratified test split (`random_state=42`).
4. **Feature Engineering (18 Total Features):** Added 5 domain-driven interaction and quadratic features to capture non-linear pricing relationships:
   - `RM_LSTAT_RATIO` = `RM / (LSTAT + 1)` — Room capacity relative to lower-status population percentage
   - `TAX_PER_RM` = `TAX / RM` — Property tax burden normalized per room
   - `NOX_DIS_RATIO` = `NOX / DIS` — Pollution concentration relative to employment center distance
   - `LSTAT_SQ` = `LSTAT ** 2` — Quadratic term capturing exponential price decay
   - `RM_SQ` = `RM ** 2` — Quadratic term capturing premium room scaling
5. **5-Fold Cross-Validation:** Compared `RandomForestRegressor`, `ExtraTreesRegressor`, and `GradientBoostingRegressor` on the engineered training set using negative RMSE scoring.
6. **Hyperparameter Tuning (`GridSearchCV`):** Optimized `GradientBoostingRegressor` across `n_estimators` (`150, 250, 350`), `learning_rate` (`0.03, 0.05, 0.1`), `max_depth` (`3, 4`), `subsample` (`0.8, 1.0`), and `min_samples_leaf` (`2, 4`).
7. **Final Test Evaluation & Feature Importance:** Evaluated the best estimator on the held-out test set using **RMSE**, **MAE**, and **R²**, and ranked all 18 features by split importance.
8. **Diagnostic Visualizations:** Generated a two-panel diagnostic figure comparing **Actual vs. Predicted Prices** and **Residual Errors**.

---

## Model Performance Comparison

| Stage | Model | Feature Set | Test RMSE (`$1,000s`) |
| :--- | :--- | :--- | :---: |
| Baseline 1 | `LinearRegression` | Raw (13) | `4.9472` |
| Baseline 2 | `DecisionTreeRegressor` | Raw (13) | `3.9014` |
| Baseline 3 | `RandomForestRegressor` | Raw (13) | `3.1176` |
| **Final Tuned Model** | **`GradientBoostingRegressor` (`GridSearchCV`)** | **Engineered (18)** | `2.8529` |


---

## Visual Diagnostics

### 1. Feature Importances
![Feature Importances](images/feature_importances.png)
*Ranks all raw and engineered features by their contribution inside the tuned `GradientBoostingRegressor`, showing the strong impact of `LSTAT`, `RM`, and engineered ratio/polynomial terms.*

### 2. Actual vs. Predicted & Residual Plot
![Model Diagnostics](images/model_diagnostics.png)
* **Actual vs. Predicted Scatter Plot (Left):** Demonstrates tight clustering along the red dashed ideal-fit line across low- and mid-priced homes.
* **Residual Plot (Right):** Confirms that prediction errors (`Actual - Predicted`) are randomly distributed around `0` without systematic bias, while clearly isolating the capped `$50k` outliers.

---

## Getting Started

### Prerequisites
- Python 3.9 or higher
- Packages listed in `requirements.txt` (`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `jupyter`, `ipykernel`)

### Installation & Usage
1. **Clone the repository:**
   ```bash
   git clone https://github.com https://github.com/MuhammadJunaid-ds/boston-housing-price-prediction
   cd boston-housing-price-prediction
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Jupyter Notebook:**
   ```bash
   jupyter notebook boston_housing_predictor.ipynb
   ```

---

## Key Takeaways

- **Feature Engineering Boosts Tree Splits:** Explicitly adding non-linear terms (`LSTAT_SQ`, `RM_SQ`) and domain ratios (`RM_LSTAT_RATIO`, `TAX_PER_RM`, `NOX_DIS_RATIO`) gives gradient boosted trees cleaner split thresholds on small tabular datasets.
- **Ensemble Models Outperform Linear Regression:** Sequential tree boosting handles skewed predictors and the `$50k` target cap far better than Ordinary Least Squares regression (`4.95` baseline RMSE).
- **Proper Diagnostic Plots Matter:** Replacing sequential index plots with an **Actual vs. Predicted scatter plot** and a **Residual plot** accurately reflects independent tabular observations and highlights outlier behavior.
