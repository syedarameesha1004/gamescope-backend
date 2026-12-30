from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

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


def ask(question):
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
    for question in ["Which genre is most popular in Japan?", "Who won the 2022 football World Cup?"]:
        result = ask(question)
        print("\nQ:", question)
        print("A:", result["answer"])
        print("Sources:", [source["title"] for source in result["sources"]])