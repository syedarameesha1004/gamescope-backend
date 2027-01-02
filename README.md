# GameScope Backend

GameScope is a data science project about video game sales. This repository is the backend: it cleans the data, predicts sales, answers questions from documents and sends everything to the website through an API.

**Live API:** https://gamescope-backend.vercel.app/docs

**Frontend repository:** https://github.com/bsdsf25a025-nimra/gamescope-frontend

**Live website:** https://gamescope-omega.vercel.app

## The problem

What makes a video game sell? Sales depend on the platform, genre, publisher and region, and that is hard to see in a table of 16,000 rows. GameScope lets a user explore the data, estimate the sales of a game and ask questions in plain language.

## Features

- Cleaned dataset of 16,443 game releases from 1980 to 2016
- API for totals, filters, search, rankings, yearly trends, regional sales and game comparison
- Sales prediction with a Random Forest
- RAG chatbot that answers only from our documents and dataset, and shows its sources
- Docker setup

## Architecture

```mermaid
flowchart LR
    A[Kaggle CSV] --> B[clean.py]
    B --> C[clean_games.csv]
    C --> D[train.py]
    D --> E[model.joblib]
    F[docs] --> G[build_index.py]
    G --> H[FAISS index]
    C --> I[FastAPI main.py]
    E --> I
    H --> J[chat.py and Gemini]
    J --> I
    I --> K[React website]
```

## Dataset

[Video Game Sales with Ratings](https://www.kaggle.com/rush4ratio/video-game-sales-with-ratings/) from Kaggle. Each row is one game on one platform. Sales are in millions of copies. The sales come from VGChartz and the ratings from Metacritic. Column meanings are in [docs/dataset_info.txt](docs/dataset_info.txt).

Licence: No license is listed on the Kaggle page

### Cleaning decisions

| Problem | Rows | Decision | Reason |
|---|---|---|---|
| No name, genre or year | 271 | Removed | Under 2% of the data, and the model needs these columns |
| Year after 2016 | 4 | Removed | Outside the period the dataset covers |
| Same name, platform and year | 1 | Removed | Repeated game |
| Missing publisher | - | Changed to "Unknown" | The rest of the row is still useful |
| User score "tbd" | - | Changed to blank | It means there is no score yet |
| Missing critic score | - | Left blank | About half of the games have none |

16,719 rows became 16,443.

## Prediction model

The model estimates global sales from platform, genre, publisher and release year. Regional sales are not used, because they add up to the answer (data leakage). We trained on 80% of the rows and tested on the other 20%.

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Baseline (always guesses the average) | 0.619 | 2.057 | 0.000 |
| Random Forest, 200 trees | 0.503 | 1.932 | 0.117 |

The Random Forest beats the baseline, but it explains only a small part of sales.

### Limitations

- The model does not know the marketing budget, quality or fame of a game.
- It guesses too low for giant hits. Mario Kart Wii sold 35.52 million copies, and the model estimates about 11.87 million for a game with the same details, even though similar games were in its data.
- The train and test split is random, not by date.
- The data stops in 2016, so results do not describe today's market.

## Chatbot (RAG)

The chatbot has two ways to answer:

**Questions about games**, such as "GTA" or "best selling barbie game of 2015": `chat.py` looks up the sales in the cleaned dataset with Pandas. The AI is not used, so it cannot guess a number.

**Other questions**, such as "Do critic scores affect sales?":

1. `build_index.py` has already cut the four files in `docs` into 10 pieces, turned them into embeddings and saved them in a FAISS index.
2. `chat.py` finds the 4 pieces closest to the question.
3. Gemini writes an answer using only those pieces, and the API returns it with its sources.

If the documents and dataset do not contain the answer, the chatbot says it does not know. For example, it refuses "Who won the 2022 football World Cup?".

## API

| Method | Address | What it returns |
|---|---|---|
| GET | `/api/health` | Shows that the API is running |
| GET | `/api/summary` | Total games, sales, platforms, genres and publishers |
| GET | `/api/filters` | Choices for the website's dropdowns |
| GET | `/api/games` | Games, 20 per page. Options: `genre`, `platform`, `publisher`, `year`, `search`, `page`, `sort` (`Name`, `Year_of_Release` or `Global_Sales`), `order` (`asc` or `desc`) |
| GET | `/api/top-games` | 10 best-selling games. Options: `genre`, `platform`, `publisher`, `year` |
| GET | `/api/top-publishers` | 10 best-selling publishers |
| GET | `/api/trends` | Number of games and sales per year. Options: `genre`, `platform` |
| GET | `/api/regional-sales` | Sales by genre and region |
| GET | `/api/compare` | Two games side by side. Needs `game1` and `game2` |
| POST | `/api/predict` | Estimated sales |
| POST | `/api/chat` | Chatbot answer with sources |

Example for `/api/predict`:

```json
{"platform": "Wii", "genre": "Racing", "publisher": "Nintendo", "year": 2008}
```

Example for `/api/chat`:

```json
{"question": "Which genre is most popular in Japan?"}
```

## Run it on your computer (Windows)

You need Python 3.14 and a Google Gemini API key. The key is only needed for the chatbot.

```
git clone https://github.com/syedarameesha1004/gamescope-backend.git
cd gamescope-backend
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and put your own key in it. Then run:

```
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs

### Run it with Docker

After making the `.env` file:

```
docker build -t gamescope-backend .
docker run --rm -p 8000:8000 --env-file .env gamescope-backend
```

### Build everything again

Download the Kaggle file, save it as `data/raw_games.csv`, then run:

```
python clean.py
python train.py
python build_index.py
```

## Screenshots

GameScope website with the time machine set to 1985:

![GameScope website](images/website.png)

All API addresses:

![API list](images/api-list.png)

Totals from the dataset:

![API summary](images/summary.png)

Sales prediction:

![Sales prediction](images/prediction.png)

Chatbot answering a question about a game, with its source:

![Chatbot answer](images/chatbot.png)

Chatbot refusing a question its documents do not cover:

![Chatbot refusal](images/chatbot-refuses.png)

Backend running in Docker:

![Docker container](images/docker.png)

## Tools

Python, Pandas, NumPy, Scikit-learn, FastAPI, LangChain, FAISS, Google Gemini, Docker, GitHub and Vercel.

The frontend and backend are deployed on Vercel instead of Render with our TA's permission, because Render asked for a payment card.

## Who did what

| Person | Work |
|---|---|
| Rameesha Fatima | Data cleaning, prediction model, API, chatbot, Docker, backend deployment and 3D design of the website |
| Nimra Muaz | EDA notebook and charts, React website, and the first set of chatbot documents |

We used Claude to help write and explain code. We ran and tested the code ourselves.
