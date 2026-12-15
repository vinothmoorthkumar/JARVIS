"""Shared RAG core: config, models, prompt, Milvus connection, search + answer.

Imported by ingest.py, ask.py, check.py (and later bot.py).
Importing this file does NOT connect to Milvus or call any model.
"""
import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_milvus import Milvus
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path

load_dotenv()

# ---------- Config (override any of these in .env) ----------
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
MILVUS_URI = os.getenv("MILVUS_URI", "http://localhost:19530")   # Milvus Standalone (Docker)
COLLECTION = os.getenv("MILVUS_COLLECTION", "docs")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434") 
TOP_K = 3

CONNECTION = {"uri": MILVUS_URI}
INDEX_PARAMS = {"index_type": "FLAT", "metric_type": "COSINE"}   # exact search, fine for small data

DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).parent / "data"))   # files the app writes (a volume in Docker)
MANIFEST = DATA_DIR / "manifest.json"

# ---------- Embeddings ----------
class NomicEmbeddings(OllamaEmbeddings):
    """nomic-embed-text expects these prefixes for best search quality."""

    def embed_documents(self, texts):          # used by ingest.py (via Milvus.from_documents)
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text):               # used for every question (via search)
        return super().embed_query(f"search_query: {text}")


embeddings = NomicEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)


# ---------- Chat model + prompt chain ----------
llm = ChatOllama(model=CHAT_MODEL, temperature=0.2, base_url=OLLAMA_URL)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below.\n"
     
     "Keep the answer short."),
    MessagesPlaceholder("history"),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

chain = prompt | llm | StrOutputParser()


# ---------- Vector store (created on first use) ----------
_vectorstore = None


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Milvus(
            embedding_function=embeddings,
            connection_args=CONNECTION,
            collection_name=COLLECTION,
            index_params=INDEX_PARAMS,
            auto_id=True,
        )
    return _vectorstore


# ---------- RAG ----------
def search(question, k=TOP_K, expr=None):
    """Embed the question and return the k most similar chunks."""
    results = get_vectorstore().similarity_search_with_score(question, k=k, expr=expr)
    return [
        {"text": doc.page_content,
         "source": doc.metadata.get("source"),
         "location": doc.metadata.get("location"),
         "score": score}
        for doc, score in results
    ]


def answer(question, history=None):
    """Retrieve chunks, ask the chat model, return (reply, chunks)."""
    chunks = search(question)
    context = "\n\n".join(f"[{c['source']} | {c['location']}]\n{c['text']}" for c in chunks)
    reply = chain.invoke({"context": context, "question": question, "history": history or []})
    return reply, chunks