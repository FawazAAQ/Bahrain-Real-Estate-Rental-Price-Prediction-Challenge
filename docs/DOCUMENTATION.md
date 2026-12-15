# Project documentation

This is the running log of the project: what's in the data, what we did to it, and why. It gets updated after every phase.

---

## The challenge in one paragraph

We get rental listings from Bahrain and have to predict the monthly rent in BHD. Train has 27,763 listings and test has 6,941. Scoring is **MAE**. The submission is just `Property_id,rent`.

The goal for now is a clean, well-featured dataset. We'll worry about squeezing out accuracy later.

---

## Phase 1: Cleaning (`notebooks/cleaning.ipynb`)

### First look at the data

- Rent goes from 50 to 25,000 BHD. The median is 450, and 95% of listings are under 1,380.
- Apartments are 78% of the data and villas are 19%. Everything else is pretty rare.
- Capital Governorate has almost half the listings, then Muharraq (Amwaj, Diyar, Hidd...).
- No duplicate rows, and no listing appears in both train and test.

### The big realisation: it's three datasets glued together

Most of the missing values aren't random at all. They depend on where the row was scraped from. You can tell from the URL:

| Source | Rows (train/test) | What it has |
|---|---|---|
| **bare** | 7,016 / 1,797 | no URL, title, agency or description. Just type, beds, baths, area, location and a date (2023–2024) |
| **pf_old** | 9,385 / 2,330 | older PropertyFinder listings with a short URL id. Title, agency, EWA and availability date, but mostly no description or amenities |
| **pf_new** | 11,362 / 2,814 | newer PropertyFinder listings with an 8-digit id. Everything: amenities, lat/lon, furnished, agent, description |

So we added a `source` column. The model can then tell "missing because this source never has it" apart from "missing for this one listing".

### What we cleaned and why

**Dead columns, dropped.** `price_per_sqm`, `down_payment`, `completion_status` and `floor_plans` are 100% empty. `offer`, `period`, `is_verified` and `is_exclusive` only ever have one value. `payment_methods` is 99% empty. We also dropped `URL` (after taking the id and source out of it) and `location_full` (it's just area + city + governorate stuck together).

**The 25,000 BHD building, dropped.** It's one "whole building, 80 apartments" listing. Since we're on MAE, outliers don't hurt as much as with RMSE, so this is the only row we removed. The tiny 50–90 BHD rents look like real cheap studios, so they stay.

**Fake areas, fixed.** 276 rows across train and test have `area_sqm` under 15. Most are exactly 1, like a 4-bed villa at 1 sqm. That's a placeholder, not a size. We set them to missing, flagged them with `area_was_missing`, and filled them with the median of similar listings. We try `(type, bedrooms, city)` first, then fall back to `(type, bedrooms)`, then `(type)`. Test has 66 of these too, so dropping them from train wouldn't have solved anything.

**Rare property types, merged.** Hotel Apartment + Short Term → `Hotel Apartment`. Bungalow and Chalet → `Villa`. Bulk Rent Unit → `Other`.

**Bedrooms and bathrooms.** 0 bedrooms means a studio, so we added an `is_studio` flag. The ~12 rows missing beds or baths got filled with the median for their property type. Having fewer bathrooms than bedrooms (1,600 rows) is normal, so we left it alone.

**Leaked prices in the text, wiped.** Rents in descriptions are masked as `$$$$`, but some slipped through, like "RENT: 1.200 BD" or "750 bdh inclusive". We remove any number sitting right next to BD/BHD/BDH/dinar before doing anything with the text. In total, 851 title/description fields had a currency number in them. Not all of those were the rent (some were EWA caps), but we wiped them all to be safe.

### Filling empty columns with logic

This was the experiment Fawaz asked for: work out missing values from the other columns. The rule we followed: **check every fill rule on rows where we already know the answer**, and only fill the empty ones. Each text fill also gets a `_filled` flag.

| Column | How we filled it | How well it works on known rows |
|---|---|---|
| `furnished` | "unfurnished" / "semi-furnished" / "furnished" in the title or description | 84% right. It mostly mixes up YES and PARTLY, because ads say stuff like "furnished or unfurnished available" |
| `include_w_e` (EWA) | "inclusive of EWA", "EWA included", "unlimited EWA", "exclusive of EWA"... | 97% right |
| amenities | yes/no `am_*` columns from the real list. For rows without a list, keyword flags from the text go in separate `txt_*` columns | when the text says pool, gym, balcony or sea view, the real list agrees 84–93% of the time |
| `latitude` / `longitude` | turns out the coordinates are just **area centroids** (one point per area), so we look them up by area, then city, then governorate | every row gets coordinates now |
| `date` | `listing_date`, else `availability_date` (anything before 2020 is junk) | n/a |
| `plot_size_sqm` | villas and townhouses only, using the median for the same type and bedrooms. For flats it doesn't apply, so it stays empty | n/a |

A couple of notes on these:
- For amenities, a 0 from the text means "not mentioned", not "doesn't have it". Agents tick way more boxes in the list than they write about. That's why `txt_*` is kept separate from `am_*`.
- The bare rows have no text at all, so their furnished, EWA and amenities stay `unknown` / NaN. We're not inventing data we don't have.

### Features we built

- **size**: `area_per_bedroom`, `bath_per_bed`, `is_studio`
- **text keywords** (`kw_*`): luxury, brand new, sea view, beachfront, spacious, affordable, family, bachelor, short term
- **location**: rough distance in km to Bahrain Bay, Seef, Amwaj and the airport
- **time**: year and month
- agency, agent and broker are kept, with `unknown` when they're missing

### About `price_per_sqm` (why we didn't just fill it)

It's tempting, because `price_per_sqm = rent / area` and we have both on train. But rent is the thing we're predicting. On test we don't have rent, so we can't compute it there. And on train it basically hands the model the answer. CV would look amazing and the leaderboard would crash. That's a classic target leak.

What we did instead is the safe version: the *typical* price per sqm of the neighbourhood, computed **out of fold**. Train is split into 5 folds, and each fold's value comes only from the other 4, so no listing ever sees its own rent. Test uses all of train. Small groups get pulled toward the overall average, so an area with 3 listings can't produce a crazy number.

- `te_ppsqm_area`: typical rent per sqm for that area + property type
- `te_rent_area_beds`: typical rent for that area + bedroom count
- `est_rent` = `te_ppsqm_area` × area. That's the "back of the envelope" estimate, and it's the column most correlated with rent (0.74)

Heads up for modeling: these use `KFold(5, shuffle=True, random_state=42)`. Use the same folds in CV, otherwise a bit of leak sneaks in.

### Output

`data/processed/train_clean.csv` (27,762 rows × 84 columns) and `data/processed/test_clean.csv` (6,941 × 83).

### Ideas parked for later

- try a TF-IDF or embedding of the descriptions instead of hand-picked keywords
- dig into whole buildings and penthouses. Their rents are all over the place
- check whether `agent_id` / `broker_id` carry signal, or if they're just noise
- check how rents moved over time (2023 → 2026), since a lot of test may be from 2026
