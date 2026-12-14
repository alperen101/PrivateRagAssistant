import os
import io
import time
import chromadb
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
CHROMA_PATH = "vector_db"
COLLECTION_NAME = "personal_data"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
MAX_FILES = 100
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

TEXT_MIMES = {
    "text/plain",
    "text/markdown",
    "text/csv",
    "application/json",
    "text/x-python",
    "text/x-java-source",
}


def get_drive_service():
    creds = None
    if os.path.exists("token_drive.json"):
        creds = Credentials.from_authorized_user_file("token_drive.json", SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception:
                print("Drive token süresi dolmuş veya geçersiz, yeniden giriş başlatılıyor...")
                if os.path.exists("token_drive.json"):
                    os.remove("token_drive.json")
                creds = None

        if not creds:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)

        with open("token_drive.json", "w") as token:
            token.write(creds.to_json())

    return build("drive", "v3", credentials=creds)


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def download_bytes(request):
    fh = io.BytesIO()
    downloader = MediaIoBaseDownload(fh, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    fh.seek(0)
    return fh


def extract_text_from_drive_file(service, file_meta):
    file_id = file_meta["id"]
    mime_type = file_meta.get("mimeType", "")

    try:
        # Google Workspace dokümanları
        if mime_type == "application/vnd.google-apps.document":
            req = service.files().export_media(fileId=file_id, mimeType="text/plain")
            return download_bytes(req).read().decode("utf-8", errors="ignore")

        if mime_type == "application/vnd.google-apps.spreadsheet":
            req = service.files().export_media(fileId=file_id, mimeType="text/csv")
            return download_bytes(req).read().decode("utf-8", errors="ignore")

        if mime_type == "application/vnd.google-apps.presentation":
            req = service.files().export_media(fileId=file_id, mimeType="text/plain")
            return download_bytes(req).read().decode("utf-8", errors="ignore")

        # Standart dosyalar
        if mime_type == "application/pdf":
            req = service.files().get_media(fileId=file_id)
            fh = download_bytes(req)
            reader = PdfReader(fh)
            return "\n".join(page.extract_text() or "" for page in reader.pages)

        if mime_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            req = service.files().get_media(fileId=file_id)
            fh = download_bytes(req)
            doc = Document(fh)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

        if mime_type in TEXT_MIMES or mime_type.startswith("text/"):
            req = service.files().get_media(fileId=file_id)
            return download_bytes(req).read().decode("utf-8", errors="ignore")

    except Exception as e:
        print(f"Dosya okunamadı ({file_meta.get('name')}): {e}")

    return ""


def ingest_drive():
    print("Google Drive API bağlantısı kuruluyor...")
    service = get_drive_service()

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    existing = collection.get(where={"source": "drive"}, include=["metadatas"])
    existing_versions = {}
    for m in existing.get("metadatas", []):
        if m and m.get("file_id"):
            existing_versions[m["file_id"]] = m.get("modified_time", "")

    print(f"Veritabanında mevcut Drive dosyası sayısı: {len(existing_versions)}")

    results = service.files().list(
        pageSize=MAX_FILES,
        q="trashed = false and mimeType != 'application/vnd.google-apps.folder'",
        fields="files(id, name, mimeType, modifiedTime)",
    ).execute()
    files = results.get("files", [])

    files_to_process = []
    for f in files:
        fid = f["id"]
        mod_time = f.get("modifiedTime", "")
        if fid not in existing_versions:
            files_to_process.append((f, False))
        elif existing_versions[fid] != mod_time:
            files_to_process.append((f, True))

    if not files_to_process:
        print("Tüm Google Drive dosyaları güncel, eklenecek yeni dosya bulunamadı.")
        return

    print(f"{len(files_to_process)} yeni/güncellenmiş Drive dosyası işleniyor...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    docs_to_add = []
    metadatas_to_add = []
    ids_to_add = []

    for f, is_updated in files_to_process:
        fid = f["id"]
        fname = f.get("name", "Adsız Dosya")
        mod_time = f.get("modifiedTime", "")

        if is_updated:
            collection.delete(where={"file_id": fid})

        text = extract_text_from_drive_file(service, f)
        time.sleep(0.15)
        clean_text = " ".join(text.split())
        if not clean_text:
            continue

        full_text = f"Kaynak: Google Drive | Dosya: {fname} | Tarih: {mod_time[:10]}\nİçerik: {clean_text}"
        chunks = chunk_text(full_text)

        for idx, chunk in enumerate(chunks):
            docs_to_add.append(f"passage: {chunk}")
            metadatas_to_add.append({
                "source": "drive",
                "file_id": fid,
                "filename": fname[:200],
                "modified_time": mod_time,
                "date": mod_time[:10],
                "chunk_index": idx,
            })
            ids_to_add.append(f"drive_{fid}_{idx}")

    if not docs_to_add:
        print("İndekslenecek uygun metin içeriğine sahip Drive dosyası bulunamadı.")
        return

    print(f"Toplam {len(docs_to_add)} metin parçası vektörleştiriliyor...")
    embeddings = model.encode(docs_to_add, normalize_embeddings=True).tolist()

    batch_size = 200
    for i in range(0, len(docs_to_add), batch_size):
        collection.add(
            documents=[d.replace("passage: ", "", 1) for d in docs_to_add[i:i + batch_size]],
            embeddings=embeddings[i:i + batch_size],
            metadatas=metadatas_to_add[i:i + batch_size],
            ids=ids_to_add[i:i + batch_size],
        )

    print(f"Başarılı! {len(files_to_process)} Drive dosyası ({len(docs_to_add)} parça) veritabanına eklendi.")


if __name__ == "__main__":
    ingest_drive()