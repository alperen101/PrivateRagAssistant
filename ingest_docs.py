import os
from datetime import datetime
import chromadb
from pypdf import PdfReader
from docx import Document

SCAN_DIRS = [
    "data/docs",
    os.path.expanduser("~/Documents"),
    os.path.expanduser("~/Desktop"),
    os.path.expanduser("~/Downloads")
]
IGNORED_DIRS = {"PrivateRagAssistant", "venv", ".git", "node_modules", "__pycache__"}
TEXT_EXTS = (".pdf", ".docx", ".txt", ".md", ".py", ".java", ".csv", ".json")
BINARY_EXTS = (".dmg", ".exe", ".zip", ".pkg", ".iso", ".rar", ".7z")

DB_DIR = "vector_db"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_or_create_collection(
    name="personal_data",
    metadata={"hnsw:space": "cosine"}
)

_embedder = None
def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("intfloat/multilingual-e5-base")
    return _embedder

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks

def format_size(size_bytes):
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{max(1, size_bytes // 1024)} KB"

def extract_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".pdf":
            reader = PdfReader(file_path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        if ext == ".docx":
            doc = Document(file_path)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if ext in (".txt", ".md", ".py", ".java", ".csv", ".json"):
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
    except Exception:
        return ""
    return ""

def ingest_docs():
    existing = collection.get(where={"source": "document"}, include=["metadatas"])
    existing_map = {}
    for cid, meta in zip(existing["ids"], existing["metadatas"]):
        path_key = cid.split("::")[1] if "::" in cid else ""
        if path_key:
            existing_map.setdefault(path_key, {"ts": meta.get("timestamp", 0), "ids": []})
            existing_map[path_key]["ids"].append(cid)

    current_files = {}
    for base_dir in SCAN_DIRS:
        if not os.path.exists(base_dir):
            continue
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".")]
            for file_name in files:
                if file_name.startswith("."):
                    continue
                ext = os.path.splitext(file_name)[1].lower()
                if ext not in TEXT_EXTS and ext not in BINARY_EXTS:
                    continue
                file_path = os.path.join(root, file_name)
                try:
                    current_files[file_path] = os.path.getmtime(file_path)
                except OSError:
                    continue

    deleted_paths = set(existing_map.keys()) - set(current_files.keys())
    deleted_ids = []
    for p in deleted_paths:
        deleted_ids.extend(existing_map[p]["ids"])
    if deleted_ids:
        collection.delete(ids=deleted_ids)

    updated_files = 0
    added_chunks = 0

    for file_path, ts in current_files.items():
        if file_path in existing_map and abs(existing_map[file_path]["ts"] - ts) < 1.0:
            continue

        if file_path in existing_map:
            collection.delete(ids=existing_map[file_path]["ids"])

        file_name = os.path.basename(file_path)
        ext = os.path.splitext(file_name)[1].lower()
        formatted_date = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
        folder_label = os.path.basename(os.path.dirname(file_path))
        size_str = format_size(os.path.getsize(file_path))

        if ext in BINARY_EXTS:
            chunk_id = f"doc::{file_path}::0"
            enriched_text = (
                f"[Doküman: {file_name} | Klasör: {folder_label} | Boyut: {size_str} | Tarih: {formatted_date}]\n"
                f"Bu dosya ({file_name}) bir kurulum veya arşiv dosyasıdır ({ext}). "
                f"Metin içeriği bulunmamaktadır; dosya boyutu {size_str} olup {formatted_date} tarihinde {folder_label} klasörüne kaydedilmiştir."
            )
            vector = get_embedder().encode("passage: " + enriched_text, normalize_embeddings=True).tolist()
            collection.upsert(
                ids=[chunk_id],
                embeddings=[vector],
                documents=[enriched_text],
                metadatas=[{
                    "source": "document",
                    "file_name": file_name,
                    "folder": folder_label,
                    "date": formatted_date,
                    "timestamp": ts
                }]
            )
            added_chunks += 1
            updated_files += 1
            continue

        raw_text = " ".join(extract_text(file_path).split())
        if not raw_text:
            continue

        chunks = chunk_text(raw_text[:12000])
        for i, chunk in enumerate(chunks):
            chunk_id = f"doc::{file_path}::{i}"
            enriched_text = f"[Doküman: {file_name} | Klasör: {folder_label} | Boyut: {size_str} | Tarih: {formatted_date}]\n{chunk}"
            vector = get_embedder().encode("passage: " + enriched_text, normalize_embeddings=True).tolist()
            collection.upsert(
                ids=[chunk_id],
                embeddings=[vector],
                documents=[enriched_text],
                metadatas=[{
                    "source": "document",
                    "file_name": file_name,
                    "folder": folder_label,
                    "date": formatted_date,
                    "timestamp": ts
                }]
            )
            added_chunks += 1
        updated_files += 1

    print(f"Dokümanlar: {updated_files} yeni/güncel dosya eklendi ({added_chunks} parça), {len(deleted_paths)} silinen dosya temizlendi.")

if __name__ == "__main__":
    ingest_docs()