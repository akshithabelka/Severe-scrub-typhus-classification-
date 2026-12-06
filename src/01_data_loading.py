import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

files = list(DATA_DIR.glob("*.csv")) + list(DATA_DIR.glob("*.xlsx"))

print("Available datasets:", files)

if not files:
    raise FileNotFoundError("No CSV or Excel dataset found in data folder.")

file_path = files[0]

if file_path.suffix == ".csv":
    df = pd.read_csv(file_path)
else:
    df = pd.read_excel(file_path)

print("\nDataset loaded successfully!")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())