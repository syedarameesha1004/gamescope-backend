from difflib import get_close_matches
from functools import lru_cache
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

games = pd.read_csv("data/clean_games.csv")

RULES = """You are the GameScope assistant. You answer questions about video game sales.
Use ONLY the pieces of text below. Do not use anything else you know.
If the pieces do not contain the answer, reply exactly: I don't know. My documents do not cover that.
Keep the answer short and in simple words.

Pieces:
"""

# Short names people type, and the real names in the dataset
NICKNAMES = {
    "gta 3": "grand theft auto iii",
    "gta 4": "grand theft auto iv",
    "gta 5": "grand theft auto v",
    "gta": "grand theft auto",
    "cod": "call of duty",
    "nfs": "need for speed",
    "ac": "assassin s creed",
    "ff": "final fantasy",
}

# Words that only ask the question and never name a game
ASKING = set("""a about all an and any are at best better biggest by can copies copy did do does ever for from game games
give had has have highest how i in is it list many me million most much name of on one or popular release released
releases sale sales sell selling sells show sold tell than that the their there these top total versus vs was were what
when which with year you""".split())

# Questions with these words are about the documents, not about one game
TOPICS = {"genre", "genres", "platform", "platforms", "publisher", "publishers", "region", "regions", "critic", "critics",
          "score", "scores", "rating", "ratings", "model", "data", "dataset", "peak", "trend", "trends"}

REGIONS = {
    "japan": "JP_Sales",
    "europe": "EU_Sales",
    "north america": "NA_Sales",
}

DATA_SOURCE = {
    "title": "GameScope cleaned dataset",
    "link": "https://www.kaggle.com/rush4ratio/video-game-sales-with-ratings/",
}


def clean(text):
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


clean_names = " " + games["Name"].map(clean) + " "

name_sets = clean_names.map(lambda name: set(name.split()))
all_words = sorted({word for name in name_sets for word in name if len(word) > 4})

# Words such as "wii", "racing" and "nintendo", with the column each one belongs to
publishers = games["Publisher"].value_counts()
LABELS = {clean(p): ("Publisher", p) for p in publishers[publishers >= 50].index if p != "Unknown"}
LABELS.update({clean(g): ("Genre", g) for g in games["Genre"].unique() if g not in ("Platform", "Misc")})
LABELS.update({clean(p): ("Platform", p) for p in games["Platform"].unique()})


def describe(found, sales="Global_Sales"):
    place = "worldwide" if sales == "Global_Sales" else "in " + next(r for r in REGIONS if REGIONS[r] == sales).title()
    lines = [f"Releases found: {len(found)}. Total sales {place}: {found[sales].sum():.2f} million copies. Best sellers:"]
    for _, game in found.nlargest(5, sales).iterrows():
        lines.append(f"- {game['Name']} ({game['Platform']}, {game['Year_of_Release']}): {game[sales]} million copies")
    return "\n".join(lines)


def almost(words, found):
    """Forgive small spelling mistakes: "princess" also finds "princesses"."""
    near = [{w, *(get_close_matches(w, all_words, n=20, cutoff=0.8) if len(w) > 4 else [])} for w in words]
    return found[[all(group & name for group in near) for name in name_sets[found.index]]]


def find_games(question):
    """Look for games in the dataset. Returns the facts as text, or None."""
    text = f" {clean(question)} "
    for short, full in NICKNAMES.items():
        text = text.replace(f" {short} ", f" {full} ")

    # 1. Is a region mentioned? Then use that region's sales
    sales = "Global_Sales"
    for region, column in REGIONS.items():
        if f" {region} " in text:
            sales = column
            text = text.replace(f" {region} ", " ")

    words = text.split()
    if "why" in words:
        return None

    # 2. Is the whole text part of a game's name?
    if words and text.strip() not in LABELS:
        found = games[clean_names.str.contains(f" {' '.join(words)} ", regex=False)]
        if len(found) > 0:
            return describe(found, sales)

    # 3. Is a full game name inside the question? Longest names first, and no name words may be left over
    rest, names = text, []
    for name in sorted({n for n in clean_names if len(n) > 5 and n in text and n.strip() not in LABELS}, key=len)[::-1]:
        if name in rest and not set(name.split()) <= ASKING:
            names.append(name)
            rest = rest.replace(name, " ")
    left = set(rest.split()) - ASKING - TOPICS - set(LABELS)
    if names and not any(not w.isdigit() for w in left):
        return describe(games[clean_names.isin(names)], sales)
    if TOPICS & set(words):
        return None

    # 4. Use the platform, genre or publisher, then look for the words that are left in the names
    found = games
    for label, (column, value) in LABELS.items():
        if f" {label} " in text:
            found = found[found[column] == value]
            text = text.replace(f" {label} ", " ")
    years = [int(w) for w in text.split() if w.isdigit() and 1980 <= int(w) <= 2016]
    name_words = {w for w in text.split() if w not in ASKING and not (w.isdigit() and int(w) in years)}
    if name_words:
        exact = found[[name_words <= name for name in name_sets[found.index]]]
        # Try the forgiving search only for two or more name words, or for a very short question
        forgive = len(exact) == 0 and (len(name_words) > 1 or len(words) <= 2)
        found = almost(name_words, found) if forgive else exact
    elif len(found) == len(games) and not years and sales == "Global_Sales" and not {"game", "games"} & set(words):
        return None
    if len(found) == 0:
        return None

    # 5. Keep only the year they asked for
    if years:
        in_year = found[found["Year_of_Release"].isin(years)]
        if len(in_year) == 0:
            return f"The dataset has no such releases from {years[0]}. From other years:\n{describe(found, sales)}"
        found = in_year
    return describe(found, sales)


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


def ask(question):
    if clean(question) in ("hello", "hey", "hey there", "hello there"):
        return {"answer": "Hello! Ask me about a game, a genre or video game sales.", "sources": []}

    if clean(question) in ("thanks", "thank you"):
        return {"answer": "You're welcome! Ask me another one.", "sources": []}

    # A. If the question is about games in the dataset, answer with the real numbers
    facts = find_games(question)
    if facts:
        return {"answer": facts, "sources": [{**DATA_SOURCE, "snippet": "Looked up in the cleaned data, without AI."}]}

    # B. If not, search the documents and let the AI answer from them
    index, ai = get_tools()
    pieces = index.similarity_search(question, k=4)
    text = "\n\n".join(piece.page_content for piece in pieces)
    answer = ai.invoke([("system", RULES + text), ("human", question)]).text.strip()

    if answer.startswith("I don't know"):
        return {"answer": answer, "sources": []}
    sources = []
    for piece in pieces:
        sources.append({
            "title": piece.metadata["title"],
            "link": get_link(piece),
            "snippet": piece.page_content[:200],
        })
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    for question in ["GTA", "which is the best selling barbie game of 2015", "Which genre is most popular in Japan?",
                     "Who won the 2022 football World Cup?"]:
        result = ask(question)
        print("\nQ:", question)
        print("A:", result["answer"])
        print("Sources:", [source["title"] for source in result["sources"]])
