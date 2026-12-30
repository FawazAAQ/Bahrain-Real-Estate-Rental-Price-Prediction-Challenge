# Bahrain rental price prediction

Predicting monthly rent (BHD) for Bahrain listings. Metric is MAE, submission is `Property_id, rent`.

The plan is to go clean, EDA, clean again, model. Then submit and hope the MAE score is the lowest

I worked on this for the [Bahrain Real Estate Rental Price Prediction Challenge](https://www.kaggle.com/competitions/bahrain-real-estate-rental-price-prediction-challenge). The target is monthly rent in BHD. Kaggle uses mean absolute error (MAE).

## What worked best?

Three models from the final notebook tied at 90.12 on the public leaderboard.

| Model           | Validation MAE   | Kaggle public MAE |
| `stacking3`     | 91.74            | 90.12 |
| `blend2`        | 92.00            | 90.12 |
| `blend3`        | 92.01            | 90.12 |
| `stacking`      | 91.86            | 90.28 |
| `blend`         | 92.31            | 90.44 |
| `xgboost_tuned` | 92.23            | 91.76 |

My picks are stacking3 and blen2. Stacking3 uses XGBoost and Extra Trees without tuning either one. I also tried tuning both, combining all four versions and adding SVR. None of those beat the simpler stack on validation.


## How to run it

Install the packages from the repo folder. The target encoder needs scikit-learn 1.3 or newer.

```bash
python -m pip install jupyter pandas numpy matplotlib seaborn missingno "scikit-learn>=1.3" xgboost
jupyter notebook
```

Put the competition files `train.csv` and `test.csv` in `./data/`. Run each notebook from top to bottom in this order.

1. cleaning_notebook.ipynb
2. eda_notebook.ipynb
3. modeling.ipynb

You properly should comment out what models arent needed.

See [the project notes](main/DOCUMENTATION.md) for the cleaning decisions, EDA findings and all 19 model results.
