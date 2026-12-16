
import pandas as pd
import glob
import os

folder = "data/CIC-IDS2017/MachineLearningCVE"
files = glob.glob(os.path.join(folder, "*.csv"))

if not files:
    print("No CSV files found. Check the dataset folder.")
    raise SystemExit

counts = {}

for file in files:
    print("Reading:", os.path.basename(file))
    df = pd.read_csv(file, low_memory=False)

    if " Label" in df.columns:
        label_col = " Label"
    elif "Label" in df.columns:
        label_col = "Label"
    else:
        print("Label column not found:", file)
        continue

    for label, count in df[label_col].value_counts().items():
        counts[label] = counts.get(label, 0) + int(count)

total = sum(counts.values())

print("\nTOTAL RECORDS:", total)
print("\nCLASS DISTRIBUTION:")
print("-" * 55)

for label, count in sorted(counts.items()):
    percentage = count / total * 100
    print(f"{label:25} {count:12,} {percentage:8.2f}%")

print("\nTOTAL CLASSES:", len(counts))
