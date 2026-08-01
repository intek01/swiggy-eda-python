"""
download_dataset.py
--------------------
Fetches the real Swiggy restaurants dataset used in this project
(8,680 restaurants across 9 Indian cities, with columns: Area, City,
Restaurant, Price, Avg ratings, Total ratings, Food type, Address,
Delivery time).

This is a different, smaller Swiggy dataset than the 148K-listing
one used in other Swiggy portfolio projects -- this version includes
an explicit Delivery time field, which is the basis for the delivery-
time analysis in this notebook.

Original source: Kaggle (Swiggy restaurant dataset with delivery
time). Fetched here from a public GitHub mirror
(alishamahajan1/Indian-Food-Delivery-App-Swiggy-Marketing-Analysis)
so the pipeline is reproducible without a Kaggle account.
"""

import os
import urllib.request

MIRROR_URL = (
    "https://raw.githubusercontent.com/alishamahajan1/"
    "Indian-Food-Delivery-App-Swiggy-Marketing-Analysis/main/swiggy-1.csv"
)
OUT_PATH = "data/swiggy_simple.csv"


def main():
    print(f"Downloading dataset from {MIRROR_URL} ...")
    urllib.request.urlretrieve(MIRROR_URL, OUT_PATH)
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    main()
