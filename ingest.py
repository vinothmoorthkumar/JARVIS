"""Load files from docs/ (incl. subfolders) → split into chunks → embed → store in Milvus.

v3: images and scanned PDF pages are read with RapidOCR (local, pip only — works on macOS, Linux, Docker).
Full rebuild every run (drop_old=True). v4 will make it incremental.
Run: python ingest.py
"""
from pathlib import Path
import pandas as pd
import pypdfium2 as pdfium
from PIL import Image, ImageOps
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_milvus import Milvus
import rag
import hashlib
import json
from pymilvus import MilvusClient
import argparse

DOCS_DIR = Path(__file__).parent / "docs"
MANIFEST = Path(__file__).parent / "manifest.json"

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

MIN_PAGE_TEXT = 20      # PDF page with less text than this = scanned → OCR
OCR_SCALE = 3           # render scanned PDF pages at ~216 DPI
OCR_MIN_SCORE = 0.5     # drop OCR lines RapidOCR is unsure about (mostly background noise)


# ---------- OCR ----------
_engine = None

def file_hash(path):
    """SHA-256 fingerprint of the file's content (read in 1 MB blocks)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def scan_docs():
    """{ 'docs/PAN.pdf': Path(...), ... } for every supported file in docs/."""
    files = {}
    for path in sorted(DOCS_DIR.rglob("*")):
        if path.is_dir() or any(p.startswith(".") for p in path.relative_to(DOCS_DIR).parts):
            continue                                            # skip folders, .DS_Store, hidden
        if path.suffix.lower() in LOADERS:
            files[src(path)] = path
        else:
            print(f"Skipped (unsupported): {src(path)}")
    return files

def load_manifest():
    """Fingerprints from the last successful sync ({} on the first run, or if empty/broken)."""
    if not MANIFEST.exists():
        return {}
    try:
        return json.loads(MANIFEST.read_text())
    except json.JSONDecodeError:
        print(f"⚠️  {MANIFEST.name} is empty or broken → treating all files as NEW")
        return {}

def save_manifest(manifest):
    MANIFEST.write_text(json.dumps(manifest, indent=2))

def compare(old, new):
    added = [f for f in new if f not in old]
    changed = [f for f in new if f in old and new[f] != old[f]]
    deleted = [f for f in old if f not in new]
    return added, changed, deleted

def source_filter(name):
    """Milvus filter for one file's chunks, e.g.  source == "private/PAN.pdf" """
    escaped = name.replace("\\", "\\\\").replace('"', '\\"')
    return f'source == "{escaped}"'

def delete_chunks(client, name):
    """Remove every chunk of one file from Milvus (no-op if the collection doesn't exist yet)."""
    if client.has_collection(rag.COLLECTION):
        client.delete(collection_name=rag.COLLECTION, filter=source_filter(name))

def load_file(path):
    """Run the right loader and drop empty chunks."""
    return [d for d in LOADERS[path.suffix.lower()](path) if d.page_content.strip()]
def ocr_engine():
    """Load RapidOCR only when the first image/scan needs it (takes a few seconds)."""
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR(params={"Global.log_level": "warning"})   # hide model-loading messages
    return _engine


def ocr_image(img):
    """PIL image → text, one detected line per row; low-confidence lines dropped."""
    result = ocr_engine()(img.convert("RGB"))
    lines = [t for t, s in zip(result.txts or [], result.scores or []) if s >= OCR_MIN_SCORE]
    return "\n".join(lines)


# ---------- Helpers ----------
def src(path):
    """Source = path relative to docs/, e.g. 'policy.pdf' or 'private/PAN.pdf'."""
    return path.relative_to(DOCS_DIR).as_posix()


def labeled(path, text):
    """Prefix OCR text with the file name, so 'PAN number' also matches 'PAN.pdf'."""
    title = path.stem.replace("_", " ").replace("-", " ")
    return f"Document: {title}\n{text}"


# ---------- Loaders (every chunk gets ONLY 'source' + 'location' metadata) ----------
def load_pdf(path):
    """Text pages read normally; pages with (almost) no text are rendered and OCR'd."""
    pages = PyPDFLoader(str(path)).load()           # one Document per page, in order
    docs, pdf = [], None
    for i, page in enumerate(pages):
        text, location = page.page_content, f"page {i + 1}"
        if len(text.strip()) < MIN_PAGE_TEXT:
            if pdf is None:
                pdf = pdfium.PdfDocument(str(path))
            text = labeled(path, ocr_image(pdf[i].render(scale=OCR_SCALE).to_pil()))
            location += " (OCR)"
        docs.append(Document(page_content=text, metadata={"source": src(path), "location": location}))
    if pdf is not None:
        pdf.close()
    return splitter.split_documents(docs)


def load_image(path):
    """Photo or scan (certificate, marksheet, ID card…) → OCR → usually one chunk."""
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im)               # fix phone-photo rotation
        text = labeled(path, ocr_image(img))
    doc = Document(page_content=text, metadata={"source": src(path), "location": "image (OCR)"})
    return splitter.split_documents([doc])


def load_docx(path):
    docs = Docx2txtLoader(str(path)).load()
    for d in docs:
        d.metadata = {"source": src(path), "location": "document"}
    return splitter.split_documents(docs)


def load_txt(path):
    docs = TextLoader(str(path), encoding="utf-8").load()
    for d in docs:
        d.metadata = {"source": src(path), "location": "document"}
    return splitter.split_documents(docs)


def fmt(val):
    """Clean Excel values: dates → 2026-01-05, 25000.0 → 25000."""
    if isinstance(val, pd.Timestamp):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, float) and val.is_integer():
        return int(val)
    return val


def load_excel(path):
    """Each row → one Document (not split), with column headers included."""
    docs = []
    for sheet, df in pd.read_excel(path, sheet_name=None).items():
        df = df.dropna(how="all")
        for idx, row in df.iterrows():
            pairs = [f"{col}: {fmt(val)}" for col, val in row.items() if pd.notna(val)]
            if pairs:
                docs.append(Document(
                    page_content=f"Sheet: {sheet} | " + " | ".join(pairs),
                    metadata={"source": src(path), "location": f"{sheet} row {idx + 2}"},
                ))
    return docs


LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
    ".md": load_txt,
    ".xlsx": load_excel,
    ".png": load_image,
    ".jpg": load_image,
    ".jpeg": load_image,
}

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(description="Sync docs/ into Milvus.")
    parser.add_argument("--full", action="store_true",
                        help="rebuild everything (use after changing chunking, metadata, OCR or embedding settings)")
    args = parser.parse_args()

    if not DOCS_DIR.exists():
        raise SystemExit(f"Folder not found: {DOCS_DIR}  →  mkdir docs and add files")

    if args.full:
        client = MilvusClient(uri=rag.MILVUS_URI)
        if client.has_collection(rag.COLLECTION):
            client.drop_collection(rag.COLLECTION)              # remove all chunks
        MANIFEST.unlink(missing_ok=True)                        # forget all fingerprints
        print("Full rebuild: collection and manifest cleared.")
        
    files = scan_docs()                                         # name → Path
    new = {name: file_hash(path) for name, path in files.items()}
    old = load_manifest()
    added, changed, deleted = compare(old, new)
    print(f"New: {len(added)} · Changed: {len(changed)} · Deleted: {len(deleted)} · "
          f"Unchanged: {len(new) - len(added) - len(changed)}")

    if not (added or changed or deleted):
        print("Everything is up to date.")
        return

    client = MilvusClient(uri=rag.MILVUS_URI)
    store = rag.get_vectorstore()
    manifest = dict(old)                    # updated file by file, saved after each success

    for name in deleted:
        delete_chunks(client, name)
        manifest.pop(name, None)
        save_manifest(manifest)
        print(f"🗑  {name}: removed")

    for name in added + changed:
        try:
            docs = load_file(files[name])                # 1. load first (old chunks still safe)
            print("###########",docs)
            delete_chunks(client, name)                  # 2. remove old chunks (if any)
            if docs:
                store.add_documents(docs)                # 3. embed + insert new chunks
            manifest[name] = new[name]                   # 4. remember it as synced
            save_manifest(manifest)
        except Exception as e:
            print(f"❌ {name}: {e}  (will retry next run)")
            continue
        ocr = sum("(OCR)" in d.metadata["location"] for d in docs)
        status = "new" if name in added else "updated"
        print(f"✅ {name}: {status}, {len(docs)} chunks" + (f" ({ocr} via OCR)" if ocr else ""))

    print("Sync finished.")

if __name__ == "__main__":
    main()