import io
import os
from datetime import datetime
import chromadb
from pypdf import PdfReader
from docx import Document
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
DB_DIR = "vector_db"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MAX_DOWNLOAD_BYTES = 10 * 1024 * 1024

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

def get_drive_service():
    creds = None
    if os.path.exists("token_drive.json"):
        creds = Credentials.from_authorized_user_file("token_drive.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token_drive.json", "w") as token:
            token.write(creds.to_json())
    return build("drive", "v3", credentials=creds)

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

def download_file_text(service, file_id, mime_type, size_bytes):
    if size_bytes and int(size_bytes) > MAX_DOWNLOAD_BYTES:
        return ""
    try:
        if mime_type == "application/vnd.google-apps.document":
            data = service.files().export(fileId=file_id, mimeType="text/plain").execute()
            return data.decode("utf-8", errors="ignore")
        if mime_type == "application/vnd.google-apps.spreadsheet":
            data = service.files().export(fileId=file_id, mimeType="text/csv").execute()
            return data.decode("utf-8", errors="ignore")
        if mime_type == "application/vnd.google-apps.presentation":
            data = service.files().export(fileId=file_id, mimeType="text/plain").execute()
            return data.decode("utf-8", errors="ignore")

        if mime_type not in (
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ) and not mime_type.startswith("text/"):
            return ""

        request = service.files().get_media(fileId=file_id)
        fh = io.BytesIO()
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        fh.seek(0)

        if mime_type == "application/pdf":
            reader = PdfReader(fh)
            return "\n".join(page.extract_text() or "" for page in reader.pages[:15])
        if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            doc = Document(fh)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if mime_type.startswith("text/"):
            return fh.read().decode("utf-8", errors="ignore")
    except Exception:
        return ""
    return ""

def ingest_drive():
    service = get_drive_service()

    existing = collection.get(where={"source": "drive"}, include=["metadatas"])
    existing_map = {}
    for cid, meta in zip(existing["ids"], existing["metadatas"]):
        fid = cid.split("::")[1] if "::" in cid else ""
        if fid:
            existing_map[fid] = meta.get("timestamp", 0)

    folder_res = service.files().list(
        q="mimeType = 'application/vnd.google-apps.folder' and trashed = false",
        pageSize=200,
        includeItemsFromAllDrives=True,
        supportsAllDrives=True,
        fields="files(id, name)"
    ).execute()
    folder_map = {f["id"]: f["name"] for f in folder_res.get("files", [])}

    seen_files = {}
    recent_res = service.files().list(
        q="mimeType != 'application/vnd.google-apps.folder' and trashed = false",
        pageSize=25,
        orderBy="modifiedTime desc",
        includeItemsFromAllDrives=True,
        supportsAllDrives=True,
        fields="files(id, name, mimeType, modifiedTime, parents, size)"
    ).execute()
    for f in recent_res.get("files", []):
        seen_files[f["id"]] = f

    for folder_id in folder_map:
        sub_res = service.files().list(
            q=f"'{folder_id}' in parents and mimeType != 'application/vnd.google-apps.folder' and trashed = false",
            pageSize=30,
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
            fields="files(id, name, mimeType, modifiedTime, parents, size)"
        ).execute()
        for f in sub_res.get("files", []):
            seen_files[f["id"]] = f

    updated_files = 0
    added_chunks = 0

    for f in seen_files.values():
        file_id = f["id"]
        file_name = f["name"]
        mime_type = f["mimeType"]
        mod_time = f.get("modifiedTime", "")
        size_bytes = f.get("size", 0)
        parents = f.get("parents", [])
        folder_name = folder_map.get(parents[0], "Drive Ana Dizin") if parents else "Drive Ana Dizin"

        try:
            dt = datetime.fromisoformat(mod_time.replace("Z", "+00:00"))
            ts = dt.timestamp()
            date_str = dt.strftime("%Y-%m-%d %H:%M")
        except Exception:
            ts = 0.0
            date_str = mod_time

        if file_id in existing_map and abs(existing_map[file_id] - ts) < 1.0:
            continue

        raw_text = " ".join(download_file_text(service, file_id, mime_type, size_bytes).split())
        if not raw_text:
            raw_text = f"Bu dosya ({file_name}) Google Drive üzerindeki '{folder_name}' klasöründe yer almaktadır."

        chunks = chunk_text(raw_text[:8000])
        for i, chunk in enumerate(chunks):
            chunk_id = f"drive::{file_id}::{i}"
            enriched_text = (
                f"[Google Drive Dosyası: {file_name} | Klasör: {folder_name} | Tarih: {date_str}]\n{chunk}"
            )
            vector = get_embedder().encode("passage: " + enriched_text, normalize_embeddings=True).tolist()
            collection.upsert(
                ids=[chunk_id],
                embeddings=[vector],
                documents=[enriched_text],
                metadatas=[{
                    "source": "drive",
                    "file_name": f"Drive: {file_name}",
                    "folder": folder_name,
                    "date": date_str,
                    "timestamp": ts
                }]
            )
            added_chunks += 1
        updated_files += 1

    print(f"Drive: {updated_files} yeni/güncel dosya eklendi ({added_chunks} parça).")

if __name__ == "__main__":
    ingest_drive()