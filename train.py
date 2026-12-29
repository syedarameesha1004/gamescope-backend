import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("data/clean_games.csv")

words = ["Platform", "Genre", "Publisher"]
X = df[words + ["Year_of_Release"]]
y = df["Global_Sales"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

to_numbers = ColumnTransformer(
    [("words", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), words)],
    remainder="passthrough",
)

baseline = DummyRegressor(strategy="mean")
forest = Pipeline([
    ("to_numbers", to_numbers),
    ("forest", RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)),
])

for name, model in [("Baseline", baseline), ("Random forest", forest)]:
    model.fit(X_train, y_train)
    guess = model.predict(X_test)
    mae = mean_absolute_error(y_test, guess)
    rmse = np.sqrt(mean_squared_error(y_test, guess))
    r2 = r2_score(y_test, guess)
    print(f"{name}: MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")

joblib.dump(forest, "model.joblib", compress=3)
print("Saved!")