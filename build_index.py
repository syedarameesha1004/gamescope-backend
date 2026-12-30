from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

documents = []
for file in sorted(Path("docs").glob("*.txt")):
    text = file.read_text(encoding="utf-8")
    title = text.splitlines()[0].replace("Title: ", "")
    documents.append(Document(page_content=text, metadata={"title": title, "file": file.name}))

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
pieces = splitter.split_documents(documents)
print("Documents:", len(documents), " Pieces:", len(pieces))

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
index = FAISS.from_documents(pieces, embeddings)
index.save_local("faiss_index")
print("Saved!")

question = "Which games are popular in Japan?"
for piece in index.similarity_search(question, k=3):
    print("\n---", piece.metadata["title"])
    print(piece.page_content[:200])