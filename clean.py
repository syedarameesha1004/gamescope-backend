import pandas as pd

df = pd.read_csv("data/raw_games.csv")
print("Before:", len(df))

# 1. Remove games with no name, genre or year
df = df.dropna(subset=["Name", "Genre", "Year_of_Release"])
print("After removing blanks:", len(df))

# 2. Look at the games after 2016, then remove them
late = df[df["Year_of_Release"] > 2016]
print(late[["Name", "Platform", "Year_of_Release", "Global_Sales"]])
df = df[df["Year_of_Release"] <= 2016]

# 3. Make years whole numbers (2006, not 2006.0)
df["Year_of_Release"] = df["Year_of_Release"].astype(int)

# 4. Fill in missing publishers
df["Publisher"] = df["Publisher"].fillna("Unknown")

# 5. Turn "tbd" into a blank and make scores real numbers
df["User_Score"] = pd.to_numeric(df["User_Score"], errors="coerce")

# 6. Same game, platform and year: keep the best-selling row
df = df.sort_values("Global_Sales", ascending=False)
df = df.drop_duplicates(subset=["Name", "Platform", "Year_of_Release"])

print("After:", len(df))
print("User_Score type:", df["User_Score"].dtype)
df.to_csv("data/clean_games.csv", index=False)
print("Saved!")