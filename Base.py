# Importing Our Libraries 
# pandas: works with data tables (DataFrames), similar to Excel in Python
import pandas as pd

# numpy: math library for working with arrays of numbers
import numpy as np

# os: lets Python interact with operating system (checking if files exist, etc)
import os

# fetch_openml: downloads public datasets from the internet
from sklearn.datasets import fetch_openml

# joblib: saves and loads Python objects to/from disk efficiently
import joblib

# PART 1: LOAD THE AMES HOUSING DATASET (primary dataset)
print("=" * 60)
print("Loading Ames Housing Dataset from OpenML...")
print("(May take a moment on first run — downloads and caches the data)")
print("=" * 60)

# Connect to internet w/ fetch_openml, download dataset, and save for offline access
# as_frame=True gives data as a pandas DataFrame (a table).
housing = fetch_openml(name="house_prices", as_frame=True)

# .frame gives full table. .copy() makes a fresh copy so original stays untouched;
# if ames_df accidentally changed.
ames_df = housing.frame.copy()

# SalePrice colum might come in as text ("123456.0"). Forced into float.
ames_df["SalePrice"] = ames_df["SalePrice"].astype(float)

#Quick summary
print("\n── AMES DATASET SUMMARY ──")
print(f"  Rows (houses):      {ames_df.shape[0]}")       # .shape[0] = number of rows
print(f"  Columns (features): {ames_df.shape[1]}")       # .shape[1] = number of columns
print(f"  Price range:        ${ames_df['SalePrice'].min():,.0f}  to  ${ames_df['SalePrice'].max():,.0f}")
print(f"  Average price:      ${ames_df['SalePrice'].mean():,.0f}")
print(f"\nFirst 3 rows:")
print(ames_df.head(3))   # .head(3) shows just first 3 rows

# PART 2: LOAD KAGGLE DATASET (secondary/validation dataset)

print("\n" + "=" * 60)
print("Loading Kaggle Housing Price Prediction Dataset...")
print("=" * 60)

#rename CSV file 
KAGGLE_CSV = "Housing.csv"

# Check if file is already here 
if not os.path.exists(KAGGLE_CSV):
    # File not found — download it automatically via the Kaggle API
    try:
        #subproces lets Python run terminal commands
        import subprocess
        print("Attempting automatic download via Kaggle API...")
        # This runs: kaggle datasets download -d harishkumardatalab/... --unzip
        subprocess.run(
            [
                "kaggle", "datasets", "download",
                "-d", "harishkumardatalab/housing-price-prediction",
                "--unzip"
            ],
            check=True  # if command fails, raise error
        )
        print("Download successful!")
    except Exception as e:
        # The API download failed — print manual instructions instead
        print(f"\nAutomatic download failed ({e})")
        print("\n>>> MANUAL DOWNLOAD STEPS:")
        print("  1. Go to: https://www.kaggle.com/datasets/harishkumardatalab/housing-price-prediction/data")
        print("  2. Sign in to Kaggle (free account)")
        print("  3. Click the Download button and unzip the file")
        print("  4. Place 'Housing.csv' in the same folder as this script")
        print("  5. Re-run this script")
        kaggle_df = None  # signals to later steps that Kaggle data is missing

# If file now exists (either downloaded or manually placed), read it
if os.path.exists(KAGGLE_CSV):
    #reads a .csv file and turns it into a DataFrame (table)
    kaggle_df = pd.read_csv(KAGGLE_CSV)

    print("\n── KAGGLE DATASET SUMMARY ──")
    print(f"  Rows (houses):      {kaggle_df.shape[0]}")
    print(f"  Columns (features): {kaggle_df.shape[1]}")
    print(f"  Column names: {kaggle_df.columns.tolist()}")
    print(f"\n  Price stats (NOTE: likely Indian Rupees, not USD):")
    print(kaggle_df["price"].describe())   # show min/max/mean/etc.
    print(f"\n  Missing values: {kaggle_df.isnull().sum().sum()} total")
    # This dataset is clean — no missing values: good advantage
    print(f"\nFirst 3 rows:")
    print(kaggle_df.head(3))
else:
    # File still not found — continue with just Ames
    kaggle_df = None
    print("Kaggle dataset not found. Continuing with Ames only.")
    print("The remaining steps will still work — Kaggle is optional.")

# PART 3: SAVE BOTH DATASETS TO DISK
# Save both DataFrames into a single file called raw_datasets.pkl
# Later steps will  load this file instead of re-downloading everything each time
# joblib.dump(object, filename) saves Python objects to disk

joblib.dump(
    {"ames": ames_df, "kaggle": kaggle_df},  # save both as a dictionary
    "raw_datasets.pkl"
)

print("\n── Saved: raw_datasets.pkl ──")
print("Step 1 complete! Proceed to phase2.py")