import os

folder = "data/CIC-IDS2017/MachineLearningCVE"

files = [
    file for file in os.listdir(folder)
    if file.lower().endswith(".csv")
]

print("CSV files found:", len(files))

for file in files:
    print(file)