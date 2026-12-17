
import pandas as pd
import os

path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "raw", "asl_alphabet.csv"
)

df = pd.read_csv(path)

print("\nSIGNBRIDGE DATASET REPORT")
print("-------------------------")
print("Total samples:", len(df))
print("Total letters:", df["label"].nunique())
print("\nSamples per letter:")
print(df["label"].value_counts().sort_index())

print("\nMissing values:", df.isnull().sum().sum())
print("Feature columns:", len(df.columns) - 1)

expected = list("ABCDEFGHI") + list("KLMNOPQRSTUVWXY")
missing = set(expected) - set(df["label"].unique())

print("Missing letters:", sorted(missing) if missing else "None")
