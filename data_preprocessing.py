
import os
import glob
import pandas as pd
import numpy as np

DATA_FOLDER = "data/CIC-IDS2017/MachineLearningCVE"
OUTPUT_FOLDER = "data/processed"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

csv_files = glob.glob(os.path.join(DATA_FOLDER, "*.csv"))

print("CSV files found:", len(csv_files))

cleaned_files = []

for file in csv_files:
    print("\nProcessing:", os.path.basename(file))

    # Read one CSV file at a time
    df = pd.read_csv(file, low_memory=False)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Remove unnecessary spaces from text labels
    df["Label"] = df["Label"].astype(str).str.strip()

    # Replace infinite values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Remove rows without a valid label
    df.dropna(subset=["Label"], inplace=True)

    # Remove duplicates within this file
    df.drop_duplicates(inplace=True)

    output_file = os.path.join(
        OUTPUT_FOLDER,
        os.path.basename(file)
    )

    df.to_csv(output_file, index=False)

    print("Saved rows:", len(df))
    cleaned_files.append(output_file)

print("\nPreprocessing completed!")

print("Cleaned files:", len(cleaned_files))
print("Output folder:", OUTPUT_FOLDER)
