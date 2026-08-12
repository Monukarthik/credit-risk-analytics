"""
download_dataset.py
===================
Downloads the LendingClub dataset from Kaggle using kagglehub
and copies it to data/loan.csv so the pipeline can use it.

Usage:
    python download_dataset.py

Requirements:
    pip install kagglehub

Authentication:
    kagglehub uses your Kaggle credentials. On first run it will prompt you
    OR you can set environment variables:
        KAGGLE_USERNAME=<your_username>
        KAGGLE_KEY=<your_api_key>
    Get your API key from: https://www.kaggle.com/settings -> API -> Create New Token
"""

import os
import shutil
import kagglehub

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TARGET   = os.path.join(DATA_DIR, "loan.csv")

print("=" * 55)
print("  Downloading LendingClub Dataset via kagglehub")
print("=" * 55)

print("\n[1/3] Downloading from Kaggle (this may take a few minutes)...")
path = kagglehub.dataset_download("wordsforthewise/lending-club")
print(f"      Downloaded to cache: {path}")

# Find the accepted loans CSV (the large one we need)
print("\n[2/3] Locating accepted_2007_to_2018Q4.csv ...")
found = None
for root, dirs, files in os.walk(path):
    for fname in files:
        if "accepted" in fname.lower() and fname.endswith(".csv"):
            found = os.path.join(root, fname)
            print(f"      Found: {found}")
            break
    if found:
        break

if not found:
    # Fallback: take the largest CSV in the download
    all_csvs = []
    for root, dirs, files in os.walk(path):
        for fname in files:
            if fname.endswith(".csv"):
                fp = os.path.join(root, fname)
                all_csvs.append((os.path.getsize(fp), fp))
    if all_csvs:
        all_csvs.sort(reverse=True)
        found = all_csvs[0][1]
        print(f"      Using largest CSV: {found}")
    else:
        print("\n❌  No CSV found in download. Files available:")
        for root, dirs, files in os.walk(path):
            for fname in files:
                print(f"      {os.path.join(root, fname)}")
        raise FileNotFoundError("Could not locate the LendingClub CSV.")

print(f"\n[3/3] Copying to data/loan.csv ...")
os.makedirs(DATA_DIR, exist_ok=True)
shutil.copy2(found, TARGET)
size_mb = os.path.getsize(TARGET) / (1024 * 1024)
print(f"      Saved: {TARGET} ({size_mb:.0f} MB)")
print(f"\n✅  Dataset ready. Run the pipeline next:\n")
print("      python run_pipeline.py")
