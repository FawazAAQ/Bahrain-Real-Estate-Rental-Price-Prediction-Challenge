# Bahrain Real Estate Rental Price Prediction

Predicting monthly rent (in BHD) for residential listings across Bahrain, from studios in Manama to villas in Amwaj. Scored on **MAE** (mean absolute error), so lower is better and the number is literally "how many dinars off we are on average".

Right now we're in phase 1: building a solid, well-featured dataset. Chasing the top score comes later.

## Where things are at

| Phase | Notebook | Status |
|---|---|---|
| 1. Cleaning + features | `notebooks/cleaning.ipynb` | done (first pass) |
| 2. EDA | `notebooks/eda.ipynb` | next |
| 3. Modeling | `notebooks/modeling.ipynb` | later |

## Repo layout

```
data/
  raw/          original train.csv, test.csv, sample_submission.csv (don't touch these)
  processed/    train_clean.csv, test_clean.csv (made by cleaning.ipynb)
notebooks/
  cleaning.ipynb
docs/
  DOCUMENTATION.md   the full story: what we found, what we decided, and why
requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace cleaning.ipynb   # or just open it and run all
```

It takes about 15 seconds.

For the details on every cleaning call, read [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).
