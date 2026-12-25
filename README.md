# Bahrain Rent Prediction

Predicts property rent from listing details. Five regression pipelines are compared on **Mean Absolute Error (MAE)**, and the best one (XGBoost) generates the submission file.

## Results

Validation split: 25% of the training data (`random_state=42`), 20,822 training rows and 6,941 validation rows. All models are trained on `log1p(rent)` and scored on the original rent scale.

| Rank | Model | Key settings | MAE | R² |
|---|---|---|---|---|
| 1 | **XGBoost** | 400 trees, learning rate 0.05, depth 8, subsample 0.8, column sample 0.8 | **111.31** | **0.6505** |
| 2 | KNN | k=9, distance weighted | 111.64 | 0.6197 |
| 3 | Extra Trees | 100 trees | 112.36 | 0.6326 |
| 4 | Random Forest | 100 trees | 113.07 | 0.6368 |
| 5 | Ridge | alpha=10 | 131.14 | 0.3274 |

XGBoost has the lowest MAE and highest R². Its MAE lead over KNN is only 0.33 on a single split, so the top four should be treated as close.

## Project Files

| File | Purpose |
|---|---|
| `data_cleaning_.ipynb` | Drops unused columns, fills missing values, saves the cleaned CSVs |
| `eda.ipynb` | Charts of rent against property type, governorate and size |
| `pipelines.ipynb` | Builds and compares the models, writes the submission |
| `final_submission.csv` | 6,941 predictions (`Property_id`, `rent`) |

## Setup

Developed with Python 3.12.

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
```

## How to Run

The raw data is not listed above. The cleaning notebook reads it from the **parent folder** of the notebooks:

```
data/
├── train.csv
├── test.csv
└── project/
    ├── data_cleaning_.ipynb
    ├── eda.ipynb
    └── pipelines.ipynb
```

The folder names `data` and `project` are examples.

Run the notebooks in this order:

1. `data_cleaning_.ipynb` creates `train_cleaned.csv` and `test_cleaned.csv`.
2. `eda.ipynb` explores the cleaned training data.
3. `pipelines.ipynb` trains the models and creates `final_submission.csv`.

## Data Preparation

**Features used**

| Type | Columns |
|---|---|
| Numeric | `bedrooms`, `bathrooms`, `area_sqm` |
| Categorical | `property_type`, `governorate`, `city`, `area` |
| Target | `rent` |

**Cleaning**

- Columns not used for modelling are dropped, including free text, agent details, listing flags, coordinates and dates.
- Missing `bedrooms`, `bathrooms` and `area_sqm` values are filled with training-set medians, for both train and test.

**Preprocessing in the pipelines**

- Numeric features: median imputation, then standard scaling.
- Categorical features: most-frequent imputation, then one-hot encoding. Unseen categories are ignored.

## Key EDA Findings

| Area | Finding |
|---|---|
| Rent distribution | Strongly right-skewed, which supports the log transform |
| Property type | Whole buildings have by far the highest median rent |
| Governorate | Northern has the highest median rent, Central the lowest |
| Correlation with rent | `area_sqm` 0.63, `bathrooms` 0.61, `bedrooms` 0.54 |

## Final Model

XGBoost is refitted on the full cleaned training set and applied to the test set. Predictions are converted back with `expm1` and clipped at zero.

## Limitations and Next Steps

- **Single validation split:** use k-fold cross-validation to confirm the model ranking.
- **Suspicious areas:** the scatter plot shows listings with `area_sqm` at or near zero. Check these and treat invalid values as missing.
- **Little tuning:** search XGBoost settings, optionally with an absolute-error objective to match the MAE metric.
- **Imputation order:** cleaning medians are computed before the validation split. Moving all imputation into the pipelines avoids this minor leakage.
