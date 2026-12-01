"""Tools the agent can use (v5).
Step 2: search_docs — RAG as a tool, optionally limited to one document.
Run: python tools.py   (quick test without the LLM)
"""
import json
from pathlib import Path

from langchain_core.tools import tool

import rag

MANIFEST = Path(__file__).parent / "manifest.json"


def known_files():
    """File names currently synced into Milvus (read from ingest's manifest.json)."""
    try:
        return sorted(json.loads(MANIFEST.read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def match_files(document):
    """Files whose name contains `document`, ignoring case: 'pan' → ['private/PAN.pdf']."""
    d = document.lower().strip()
    return [f for f in known_files() if d in f.lower()] if d else []


def source_in(files):
    """Milvus filter for several files:  source in ["a.pdf", "private/PAN.pdf"]"""
    names = ", ".join(json.dumps(f, ensure_ascii=False) for f in files)   # adds quotes + escapes
    return f"source in [{names}]"


@tool
def search_docs(query: str, document: str = "") -> str:
    """Search the user's personal documents (PDFs, Word, text files, scanned ID cards,
    certificates, marksheets, Excel rows) and return the most relevant passages with
    their file name. Use this for any question about the user's own information.

    query: what to look for in plain words, e.g. "name on the card" or "leave days".
    document: optional part of a file name to search ONLY that document, e.g. "PAN",
    "birth", "marksheet", "flat". Use it when the question names a document.
    Leave it empty to search all documents.
    """
    files = match_files(document)
    note = ""
    if document and not files:
        note = f"(No file name matches '{document}', so all documents were searched.)\n\n"
    chunks = rag.search(query, expr=source_in(files) if files else None)
    if not chunks:
        return note + "No matching passages found."
    return note + "\n\n".join(f"[{c['source']} | {c['location']}]\n{c['text']}" for c in chunks)


SEARCH_DOCS_BASE = search_docs.description


def refresh_tool_descriptions():
    """Add the real file names to search_docs, so the model picks from them instead of guessing."""
    files = known_files()
    listing = "\n".join(f"- {f}" for f in files) if files else "(no documents synced yet)"
    search_docs.description = f"{SEARCH_DOCS_BASE}\n\nAvailable documents:\n{listing}"


refresh_tool_descriptions()
if __name__ == "__main__":
    print(search_docs.invoke({"query": "name on the card", "document": "PAN"}))