from functools import lru_cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

games = pd.read_csv("data/clean_games.csv")


def clean(text):
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


clean_names = games["Name"].map(clean)

RULES = """You are the GameScope assistant. You answer questions about video game sales.
Use ONLY the pieces of text below. Do not use anything else you know.
If the pieces do not contain the answer, reply exactly: I don't know. My documents do not cover that.
Keep the answer short and in simple words.

Pieces:
"""


@lru_cache
def get_tools():
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    index = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    ai = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    return index, ai


def get_link(piece):
    whole_file = Path("docs", piece.metadata["file"]).read_text(encoding="utf-8")
    for line in (piece.page_content + "\n" + whole_file).splitlines():
        if line.startswith("Link: "):
            return line.replace("Link: ", "")
    return None


def describe(found):
    lines = []
    for game in found.nlargest(5, "Global_Sales").itertuples():
        lines.append(f"- {game.Name} ({game.Platform}, {game.Year_of_Release}): {game.Global_Sales} million copies")
    return "\n".join(lines)


def ask(question):
    words = clean(question)
    data_source = {
        "title": "GameScope cleaned dataset",
        "link": "https://www.kaggle.com/rush4ratio/video-game-sales-with-ratings/",
    }

    # A. The person typed only a game name, so answer straight from the data
    found = games[(" " + clean_names + " ").str.contains(f" {words} ", regex=False)]
    if words and len(found) > 0:
        answer = f"I found {len(found)} releases with that name. Best sellers:\n{describe(found)}"
        return {"answer": answer, "sources": [{**data_source, "snippet": describe(found)[:200]}]}

    # B. The question mentions a game, so give its numbers to the AI too
    mentioned = games[[len(name) > 3 and f" {name} " in f" {words} " for name in clean_names]]

    index, ai = get_tools()

    pieces = index.similarity_search(question, k=4)
    text = "\n\n".join(piece.page_content for piece in pieces)
    if len(mentioned) > 0:
        text += "\n\nGames from the dataset:\n" + describe(mentioned)

    answer = ai.invoke([("system", RULES + text), ("human", question)]).text.strip()

    if answer.startswith("I don't know"):
        return {"answer": answer, "sources": []}
    sources = []
    if len(mentioned) > 0:
        sources.append({**data_source, "snippet": describe(mentioned)[:200]})
    for piece in pieces:
        sources.append({
            "title": piece.metadata["title"],
            "link": get_link(piece),
            "snippet": piece.page_content[:200],
        })
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    for question in ["barbie", "How many copies did Wii Sports sell?", "Which genre is most popular in Japan?", "Who won the 2022 football World Cup?"]:
        result = ask(question)
        print("\nQ:", question)
        print("A:", result["answer"])
        print("Sources:", [source["title"] for source in result["sources"]])