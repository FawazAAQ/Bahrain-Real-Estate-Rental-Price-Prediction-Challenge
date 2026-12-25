# How I predicted rent in Bahrain

[Back to the README](../README.md)

## Round 1 – Cleaning

### What I did first

I combined the train and test listings to clean them the same way. I removed the fake BD 25,000 whole building listing, dropped nine empty columns and removed anything else that was more than 50% empty.

I also cleaned up the area names. For example, “Zinj, Manama” and “Zinj” were being treated as two different areas. Fixing names like that brought the number of areas down from 208 to 142.

I grouped the less common property types and used medians to fill missing bedrooms, bathrooms and areas below 15 m². I ended up with 16 columns.

### Why I went back to the raw data

One source could be missing a whole field. So even if a column was mostly empty, the listings from the other sources could still tell me something useful. I kept those columns for EDA and checked what I could fill first.

| Feature | What I changed |
| --- | --- |
| Bedrooms and bathrooms | Used property type and size together. On rows where I knew the bedroom count, I got it right about 70% of the time compared with 50% using type alone. |
| Latitude and longitude | Each area had one coordinate pair in the data. I used it to fill missing coordinates and calculated the distance in km to five landmarks. These distances are approximate for each property. |
| Dates | Used `listing_date` first and fell back to `availability_date` when it was missing. |
| Amenities | Split the list into 25 yes/no columns so I could check each amenity separately. |
| Title and description | Removed rent amounts and created 18 keyword flags. |
| Furnishing and EWA | Used the text to fill missing values. The rules matched about 97% of the values on rows I could check. EWA refers to electricity and water charges. |

Those percentages tell me how well the rules worked on known values. I can't measure how often they were right on the rows that were actually missing.

## Round 2 – EDA

I started with the distribution of rent, then checked each feature against rent and looked at the correlations. The final EDA notebook follows the same analysis as the first one. I changed the layout to match the cleaning notebook.

### What stood out?

- Rent was heavily skewed to the right. A small number of very expensive listings stretched out the distribution.
- Bathrooms had the strongest correlation with rent (0.74), followed by `area_sqm` (0.70) and bedrooms (0.64).
- Rent varied a lot by property type. The figures from my EDA were around BD 400 for apartments, BD 950 for villas and BD 2,690 for whole buildings.
- Listings with a private pool, a maid's room or a private garden had some of the biggest differences in rent. Villas also tend to have more space, so I wouldn't put the whole difference down to the amenity.
- Source, year and month showed little relationship with rent on their own.

### What did I drop?

Once I had the flags and date features, I dropped the URL, title, description, amenities, `location`, `location_full` and both raw date columns. I also dropped `plot_size_sqm` because 92% was missing.

That left 76 columns at this stage. I saved the results as `train_model.csv` and `test_model.csv`.

## Round 3 – Modeling

### How I compared the models

I used a `ColumnTransformer` and a pipeline to handle the different types of columns. I used one-hot encoding for fields with a few categories and target encoding for fields with a lot of values, like areas and agents.

Because rent was skewed, I trained on `np.log1p(rent)`. I used `np.expm1()` to get back to BHD before calculating MAE.

The two sets of predictions serve different purposes.

- **Validation** uses listings from the training data where I know the rent. This is where I compare models.
- **Kaggle** uses the listings in `test_model.csv`.

### Which individual model worked best?

| Model | Validation MAE (BHD) |
| --- | ---: |
| XGBoost tuned | 92.23 |
| XGBoost | 92.27 |
| Extra Trees tuned | 95.77 |
| Extra Trees | 96.00 |
| Random Forest | 100.37 |
| Bagging | 100.37 |
| SVR tuned | 102.71 |
| KNN | 117.39 |
| Linear Regression | 118.83 |
| Elastic Net | 119.28 |
| Decision Tree | 120.52 |

XGBoost came out on top. Tuning it only brought the MAE down by about 4 fils per listing. I wanted to see if combining it with Extra Trees would make a bigger difference.

### Stacking and blending


| Models used | Stack | MAE | Blend | MAE |
| --- | --- | ---: | --- | ---: |
| Tuned XGBoost and Extra Trees | `stacking` | 91.86 | `blend` | 92.31 |
| Tuned and untuned versions of both | `stacking2` | 92.02 | `blend2` | **92.00** |
| Untuned XGBoost and Extra Trees | `stacking3` | **91.74** | `blend3` | 92.01 |
| Tuned XGBoost, Extra Trees and SVR | `stacking4` | 92.50 | `blend4` | 93.60 |

Adding SVR made both scores worse. The stack went from 91.86 to 92.50 and the blend went from 92.31 to 93.60.
