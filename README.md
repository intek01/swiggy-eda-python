# Swiggy Restaurants — Exploratory Data Analysis (Python)

End-to-end EDA on the real, public Swiggy restaurants dataset (8,680
restaurants across 9 Indian cities) using **Python, pandas, NumPy,
matplotlib and seaborn**.

**Data source:** originally published on Kaggle; fetched here via
`data/download_dataset.py` from a public GitHub mirror
(alishamahajan1/Indian-Food-Delivery-App-Swiggy-Marketing-Analysis) so
the pipeline is reproducible without a Kaggle account.

![Rating and price vs. review volume](visuals/02_rating_price_vs_popularity.png)

## Project Structure
```
swiggy-eda-python/
├── data/
│   ├── download_dataset.py   # fetches the real dataset (documents source)
│   └── swiggy_simple.csv     # raw dataset (8,680 rows, 10 columns)
├── notebooks/
│   └── eda_swiggy_simple.py  # full cleaning + EDA pipeline
├── visuals/                   # output charts (generated on run)
└── requirements.txt
```

## Workflow
Same structured approach used in the companion Olist SQL + Power BI
project: **clean → univariate → bivariate → insight**.

1. **Clean** — removed 7 duplicate restaurant listings (same
   restaurant, area and city); treated 5 restaurants with `Price == 0`
   as a data error rather than a genuinely free restaurant, and
   imputed those using a **group-aware median** (by city, not a
   single global median); split the multi-label `Food type` field
   into a `primary_food_type` for cuisine-level grouping.
2. **Univariate** — distributions of price, average rating, total
   ratings and delivery time.
3. **Bivariate**
   - Average rating and price vs. number of ratings (a reach/
     popularity proxy)
   - Average rating and price vs. delivery time
   - Cuisine-wise average price and rating (top 10 cuisines by frequency)
   - City-wise average price, rating and delivery time
4. **Insight** — every statistical finding translated into a
   plain-language, food-delivery-relevant business takeaway.

## How to Run
```bash
pip install -r requirements.txt
python data/download_dataset.py       # fetches the real dataset
python notebooks/eda_swiggy_simple.py # runs full EDA, saves charts to visuals/
```

## Key Insights (actual run output)
- Rating rises with review volume from the 20-review tier (4.01) up to
  a peak at the 500-review tier (4.18), then eases off slightly at the
  highest tiers — but the single **largest** tier (80 reviews, 3,270
  restaurants) sits at an unusually low **2.90** average. That's flagged
  honestly as a possible data-collection artifact rather than smoothed
  over into a falsely clean "more reviews = better rating" story.
- Delivery time shows only a **weak** relationship with rating (r=-0.15)
  — customers don't appear to penalise slightly slower delivery as long
  as food quality holds up.
- **Mumbai** is the most expensive city on average (₹394 for a meal)
  while **Surat** is the cheapest (₹271) — relevant for city-tier
  pricing and delivery-fee strategy.
- **Chennai** has the highest average rating among all 9 cities (3.78).
- **South Indian** is the best-rated cuisine among the top 10 most
  common cuisines (3.87 avg rating), while **North Indian** commands
  the highest average price (₹398) — a signal for menu category and
  promotion strategy.

## Tech Stack
Python · pandas · NumPy · matplotlib · seaborn

## Related Projects
- **SQL + Power BI** analysis on the Olist Brazilian e-commerce dataset
  (RFM segmentation, seller scorecards, delivery-review correlation):
  github.com/intek01/olist-ecommerce-sql-analysis
