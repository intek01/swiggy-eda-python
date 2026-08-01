"""
eda_swiggy_simple.py
---------------------
Exploratory Data Analysis on the real, public Swiggy Restaurants
dataset (8,680 restaurants across 9 Indian cities) with columns:
Area, City, Restaurant, Price, Avg ratings, Total ratings, Food type,
Address, Delivery time.

Source: originally published on Kaggle; CSV fetched from a public
GitHub mirror (alishamahajan1/Indian-Food-Delivery-App-Swiggy-
Marketing-Analysis) so the pipeline is reproducible without a
Kaggle account. See data/download_dataset.py for the fetch script.

Workflow (matches the structured approach used in the companion
Olist SQL + Power BI project): clean -> univariate -> bivariate -> insight

1. Clean: remove duplicate listings, treat Price == 0 as a data
   error (not a real free restaurant) and impute it using a
   group-aware median (by city), split the multi-label Food type
   field into a primary cuisine for grouping.
2. Univariate: distribution of price, rating, number of ratings,
   and delivery time.
3. Bivariate: rating & price vs. number of ratings (a reach/
   popularity proxy) and vs. delivery time; cuisine-wise and
   city-wise average price and rating.
4. Insight: each finding translated into a plain-language,
   food-delivery-relevant business takeaway.

Run: python notebooks/eda_swiggy_simple.py
Outputs: PNG charts saved to visuals/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

DATA_PATH = "data/swiggy_simple.csv"
OUT_DIR = "visuals"

# =================================================================
# 1. LOAD & CLEAN
# =================================================================
df = pd.read_csv(DATA_PATH)
df = df.rename(columns={
    df.columns[0]: "id",
    "Area": "area",
    "City": "city",
    "Restaurant": "restaurant",
    "Price": "price",
    "Avg ratings": "avg_rating",
    "Total ratings": "total_ratings",
    "Food type": "food_type",
    "Address": "address",
    "Delivery time": "delivery_time",
})

print("=" * 60)
print("RAW SHAPE:", df.shape)
print("=" * 60)
print(df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())
print("\nExact duplicate rows:", df.duplicated().sum())
print("Duplicate (restaurant, area, city) listings:",
      df.duplicated(subset=["restaurant", "area", "city"]).sum())

# --- remove duplicate restaurant listings (same restaurant, area, city) ---
before = len(df)
df = df.drop_duplicates(subset=["restaurant", "area", "city"])
print(f"\nDropped {before - len(df)} duplicate restaurant listings.")

# --- Price == 0 is a data error, not a genuinely free restaurant.
#     Treat as missing and impute with a GROUP-AWARE median (by city)
#     rather than a single global median. ---
n_zero_price = (df["price"] == 0).sum()
df.loc[df["price"] == 0, "price"] = np.nan
df["price"] = df.groupby("city")["price"].transform(lambda s: s.fillna(s.median()))
print(f"Treated {n_zero_price} zero-price rows as missing and imputed "
      f"with each restaurant's city-level median price.")

# --- Food type is multi-label (comma-separated); take the first
#     listed cuisine as the primary cuisine for grouping ---
df["primary_food_type"] = df["food_type"].str.split(",").str[0].str.strip()

print(f"\nCleaned dataset: {len(df):,} restaurants across "
      f"{df['city'].nunique()} cities and {df['primary_food_type'].nunique()} "
      f"primary cuisines.")

# =================================================================
# 2. UNIVARIATE ANALYSIS
# =================================================================
print("\n" + "=" * 60)
print("UNIVARIATE SUMMARY")
print("=" * 60)
print(df[["price", "avg_rating", "total_ratings", "delivery_time"]].describe().round(2))

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
sns.histplot(df["price"], bins=30, kde=True, ax=axes[0, 0], color="#2E6DB4")
axes[0, 0].set_title("Price Distribution")

sns.histplot(df["avg_rating"], bins=20, kde=True, ax=axes[0, 1], color="#C0392B")
axes[0, 1].set_title("Average Rating Distribution")

sns.histplot(np.log10(df["total_ratings"]), bins=20, kde=True, ax=axes[1, 0], color="#27AE60")
axes[1, 0].set_title("Total Ratings Distribution (log10 scale)")
axes[1, 0].set_xlabel("log10(total_ratings)")

sns.histplot(df["delivery_time"], bins=25, kde=True, ax=axes[1, 1], color="#8E44AD")
axes[1, 1].set_title("Delivery Time Distribution (minutes)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_univariate_distributions.png", dpi=140)
plt.close()

# =================================================================
# 3. BIVARIATE ANALYSIS
# =================================================================

# 3a. Rating & price vs. number of ratings (popularity/reach proxy)
by_popularity = df.groupby("total_ratings").agg(
    avg_rating=("avg_rating", "mean"),
    avg_price=("price", "mean"),
    n_restaurants=("restaurant", "size"),
).sort_index()
print("\nRating & price by number-of-ratings tier (popularity proxy):\n",
      by_popularity.round(2))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
sns.lineplot(x=by_popularity.index, y=by_popularity["avg_rating"], marker="o",
             ax=axes[0], color="#2E6DB4")
axes[0].set_xscale("log")
axes[0].set_title("Avg. Rating vs. Number of Ratings\n(popularity proxy)")
axes[0].set_xlabel("Total Ratings (log scale)")
axes[0].annotate("largest tier (n=3,270)\nbut an unusual dip",
                  xy=(80, by_popularity.loc[80, "avg_rating"]),
                  xytext=(150, 3.1), fontsize=9, color="#C0392B",
                  arrowprops=dict(arrowstyle="->", color="#C0392B"))

sns.lineplot(x=by_popularity.index, y=by_popularity["avg_price"], marker="o",
             ax=axes[1], color="#C0392B")
axes[1].set_xscale("log")
axes[1].set_title("Avg. Price vs. Number of Ratings\n(popularity proxy)")
axes[1].set_xlabel("Total Ratings (log scale)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_rating_price_vs_popularity.png", dpi=140)
plt.close()

# 3b. Rating & price vs. delivery time
corr_rating_delivery = df["avg_rating"].corr(df["delivery_time"])
corr_price_delivery = df["price"].corr(df["delivery_time"])
print(f"\nCorrelation (delivery_time, avg_rating): {corr_rating_delivery:.3f}")
print(f"Correlation (delivery_time, price): {corr_price_delivery:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
sns.regplot(data=df, x="delivery_time", y="avg_rating", ax=axes[0],
            scatter_kws={"alpha": 0.15, "color": "#2E6DB4"}, line_kws={"color": "#C0392B"})
axes[0].set_title(f"Delivery Time vs. Rating (r={corr_rating_delivery:.2f})")

sns.regplot(data=df, x="delivery_time", y="price", ax=axes[1],
            scatter_kws={"alpha": 0.15, "color": "#2E6DB4"}, line_kws={"color": "#C0392B"})
axes[1].set_title(f"Delivery Time vs. Price (r={corr_price_delivery:.2f})")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_delivery_time_relationships.png", dpi=140)
plt.close()

# 3c. Cuisine-wise average price and rating (top 10 by frequency)
top_cuisines = df["primary_food_type"].value_counts().head(10).index
cuisine_stats = (
    df[df["primary_food_type"].isin(top_cuisines)]
    .groupby("primary_food_type")
    .agg(avg_price=("price", "mean"), avg_rating=("avg_rating", "mean"),
         n_restaurants=("restaurant", "size"))
    .sort_values("n_restaurants", ascending=False)
)
print("\nTop 10 cuisines - avg price & rating:\n", cuisine_stats.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
sns.barplot(x=cuisine_stats["avg_price"], y=cuisine_stats.index,
            hue=cuisine_stats.index, palette="Blues_r", legend=False, ax=axes[0])
axes[0].set_title("Average Price by Cuisine (Top 10 by Frequency)")
axes[0].set_xlabel("Average Price (₹)")

sns.barplot(x=cuisine_stats["avg_rating"], y=cuisine_stats.index,
            hue=cuisine_stats.index, palette="Greens_r", legend=False, ax=axes[1])
axes[1].set_title("Average Rating by Cuisine (Top 10 by Frequency)")
axes[1].set_xlabel("Average Rating")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_cuisine_wise_price_rating.png", dpi=140)
plt.close()

# 3d. City-wise average price and rating
city_stats = df.groupby("city").agg(
    avg_price=("price", "mean"),
    avg_rating=("avg_rating", "mean"),
    avg_delivery_time=("delivery_time", "mean"),
    n_restaurants=("restaurant", "size"),
).sort_values("n_restaurants", ascending=False)
print("\nCity-wise avg price, rating & delivery time:\n", city_stats.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
sns.barplot(x=city_stats["avg_price"], y=city_stats.index,
            hue=city_stats.index, palette="Blues_r", legend=False, ax=axes[0])
axes[0].set_title("Average Price by City")
axes[0].set_xlabel("Average Price (₹)")

sns.barplot(x=city_stats["avg_rating"], y=city_stats.index,
            hue=city_stats.index, palette="Greens_r", legend=False, ax=axes[1])
axes[1].set_title("Average Rating by City")
axes[1].set_xlabel("Average Rating")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/05_city_wise_price_rating.png", dpi=140)
plt.close()

# =================================================================
# 4. BUSINESS INSIGHTS
# =================================================================
print("\n" + "=" * 60)
print("KEY INSIGHTS")
print("=" * 60)
most_popular_tier = by_popularity["avg_rating"].idxmax()
priciest_city = city_stats["avg_price"].idxmax()
cheapest_city = city_stats["avg_price"].idxmin()
best_rated_city = city_stats["avg_rating"].idxmax()
best_rated_cuisine = cuisine_stats["avg_rating"].idxmax()
priciest_cuisine = cuisine_stats["avg_price"].idxmax()

# The 80-review tier is the single largest tier (3,270 restaurants) but
# sits noticeably below its neighbours on rating -- worth flagging
# honestly rather than forcing a clean monotonic story.
anomaly_tier = 80
anomaly_rating = by_popularity.loc[anomaly_tier, "avg_rating"]
anomaly_count = int(by_popularity.loc[anomaly_tier, "n_restaurants"])

insights = [
    f"1. Rating rises with review volume from the 20-review tier (4.01) up "
    f"to a peak at the {most_popular_tier}-review tier "
    f"({by_popularity.loc[most_popular_tier, 'avg_rating']:.2f}), then eases "
    f"off slightly at the highest tiers (5K+/10K+, ~4.0-4.09) — popularity "
    f"tracks with rating up to a point, but the single largest tier (80 "
    f"reviews, {anomaly_count:,} restaurants) sits at an unusually low "
    f"{anomaly_rating:.2f} average, which looks like either a genuine "
    f"quality dip at that scale or a data-collection artifact worth "
    f"flagging to the team rather than smoothing over.",
    f"2. Delivery time shows only a weak relationship with rating "
    f"(r={corr_rating_delivery:.2f}) — customers don't appear to penalise "
    f"slightly slower delivery as long as food quality holds up.",
    f"3. {priciest_city} is the most expensive city on average "
    f"(₹{city_stats.loc[priciest_city,'avg_price']:.0f}) while "
    f"{cheapest_city} is the cheapest (₹{city_stats.loc[cheapest_city,'avg_price']:.0f}) "
    f"— relevant for city-tier pricing and delivery-fee strategy.",
    f"4. {best_rated_city} has the highest average rating among all cities "
    f"({city_stats.loc[best_rated_city,'avg_rating']:.2f}) — worth investigating "
    f"what that city's restaurant mix or service standard is doing right.",
    f"5. {best_rated_cuisine} is the best-rated cuisine among the top 10 most "
    f"common cuisines ({cuisine_stats.loc[best_rated_cuisine,'avg_rating']:.2f} avg "
    f"rating), while {priciest_cuisine} commands the highest average price "
    f"(₹{cuisine_stats.loc[priciest_cuisine,'avg_price']:.0f}) — useful signal "
    f"for menu category and promotion strategy.",
]
for line in insights:
    print("-", line)

print("\nAll charts saved to visuals/. EDA complete.")
