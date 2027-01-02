import json
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chat import ask

app = FastAPI(title="GameScope API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://gamescope-omega.vercel.app", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

df = pd.read_csv("data/clean_games.csv")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/summary")
def summary():
    return {
        "total_games": len(df),
        "total_sales": round(float(df["Global_Sales"].sum()), 2),
        "platforms": int(df["Platform"].nunique()),
        "genres":  int(df["Genre"].nunique()),
        "publishers" : int(df["Publisher"].nunique()),
    }
def to_list(table):
    return json.loads(table.to_json(orient="records"))


def pick_games(genre=None, platform=None, publisher=None, year=None, search=None):
    games = df
    if genre:
        games = games[games["Genre"] == genre]
    if platform:
        games = games[games["Platform"] == platform]
    if publisher:
        games = games[games["Publisher"] == publisher]
    if year:
        games = games[games["Year_of_Release"] == year]
    if search:
        games = games[games["Name"].str.contains(search, case=False, regex=False)]
    return games


@app.get("/api/filters")
def filters():
    return {
        "genres": sorted(df["Genre"].unique().tolist()),
        "platforms": sorted(df["Platform"].unique().tolist()),
        "publishers": sorted(df["Publisher"].unique().tolist()),
        "years": sorted(df["Year_of_Release"].unique().tolist()),
    }


@app.get("/api/games")
def games(genre: str = None, platform: str = None, publisher: str = None,
          year: int = None, search: str = None, page: int = 1,
          sort: Literal["Name", "Year_of_Release", "Global_Sales"] = None,
          order: Literal["asc", "desc"] = "asc"):
    found = pick_games(genre, platform, publisher, year, search)
    if sort:
        # "stable" keeps equal games in the same order, so no game repeats on the next page
        found = found.sort_values(sort, ascending=order == "asc", kind="stable",
                                  key=lambda c: c.str.strip().str.lower() if sort == "Name" else c)
    start = (max(page, 1) - 1) * 20
    return {"total": len(found), "page": page, "games": to_list(found.iloc[start:start + 20])}
model = joblib.load("model.joblib")


class NewGame(BaseModel):
    platform: str
    genre: str
    publisher: str
    year: int


@app.post("/api/predict")
def predict(game: NewGame):
    clues = pd.DataFrame([{
        "Platform": game.platform,
        "Genre": game.genre,
        "Publisher": game.publisher,
        "Year_of_Release": game.year,
    }])
    guess = model.predict(clues)[0]
    return {
        "predicted_sales": round(float(guess), 2),
        "unit": "million copies",
        "note": "This is only an estimate from past games, not a promise.",
    }
SALES = ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]


@app.get("/api/top-games")
def top_games(genre: str = None, platform: str = None, publisher: str = None, year: int = None):
    found = pick_games(genre, platform, publisher, year)
    return to_list(found.nlargest(10, "Global_Sales")[["Name", "Platform", "Year_of_Release"] + SALES])


@app.get("/api/top-publishers")
def top_publishers():
    table = df.groupby("Publisher")[SALES].sum().round(2)
    return to_list(table.nlargest(10, "Global_Sales").reset_index())


@app.get("/api/trends")
def trends(genre: str = None, platform: str = None):
    found = pick_games(genre, platform)
    table = found.groupby("Year_of_Release").agg(games=("Name", "count"), sales=("Global_Sales", "sum"))
    return to_list(table.round(2).reset_index())


@app.get("/api/regional-sales")
def regional_sales():
    table = df.groupby("Genre")[SALES].sum().round(2)
    return to_list(table.reset_index())


@app.get("/api/compare")
def compare(game1: str, game2: str):
    answer = []
    for name in [game1, game2]:
        found = df[df["Name"].str.lower() == name.strip().lower()]
        if found.empty:
            raise HTTPException(status_code=404, detail=f"Game not found: {name}")
        totals = found[SALES].sum().round(2).to_dict()
        answer.append({"Name": found.iloc[0]["Name"], "Platforms": found["Platform"].tolist(), **totals})
    return answer

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.post("/api/chat")
def chat(body: Question):
    try:
        return ask(body.question)
    except Exception as error:
        print("Chat error:", type(error).__name__)
        raise HTTPException(status_code=503, detail="The assistant is busy. Please try again in a minute.")