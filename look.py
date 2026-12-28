import pandas as pd

df = pd.read_csv("data/raw_games.csv")

print("ROWS AND COLUMNS:", df.shape)

print("\nCOLUMN NAMES AND TYPES:")
print(df.dtypes)

print("\nFIRST 5 GAMES:")
print(df.head().to_string())

print("\nBLANKS IN EACH COLUMN:")
print(df.isna().sum())

print("\nEXACT REPEATS:", df.duplicated().sum())

print("\nUSER SCORES THAT SAY 'tbd':", (df["User_Score"] == "tbd").sum())

print("\nOLDEST AND NEWEST YEAR:", df["Year_of_Release"].min(), df["Year_of_Release"].max())