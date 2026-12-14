import os
import time
import base64
from email.utils import parsedate_to_datetime
from bs4 import BeautifulSoup
import chromadb
from sentence_transformers import SentenceTransformer
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
CHROMA_PATH = "vector_db"
COLLECTION_NAME = "personal_data"
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
MAX_EMAILS = 100
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def get_gmail_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception:
                print("Token süresi dolmuş veya geçersiz, yeniden giriş başlatılıyor...")
                if os.path.exists("token.json"):
                    os.remove("token.json")
                creds = None

        if not creds:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)

        with open("token.json", "w") as token:
            token.write(creds.to_json())

    return build("gmail", "v1", credentials=creds)


def extract_body_and_attachments(payload):
    body_parts = []
    attachments = []

    def walk(part):
        filename = part.get("filename")
        if filename:
            attachments.append(filename)

        mime_type = part.get("mimeType", "")
        data = part.get("body", {}).get("data", "")

        if data and mime_type in ("text/plain", "text/html"):
            decoded = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
            if mime_type == "text/html":
                soup = BeautifulSoup(decoded, "html.parser")
                text = soup.get_text(" ", strip=True)
            else:
                text = decoded.strip()
            if text:
                body_parts.append(text)

        for sub in part.get("parts", []):
            walk(sub)

    walk(payload)
    clean_body = " ".join(" ".join(body_parts).split())
    return clean_body, attachments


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


def ingest_email():
    print("Gmail API bağlantısı kuruluyor...")
    service = get_gmail_service()

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    existing = collection.get(where={"source": "email"}, include=["metadatas"])
    existing_msg_ids = {
        m.get("msg_id") for m in existing.get("metadatas", []) if m and m.get("msg_id")
    }
    print(f"Veritabanında mevcut e-posta sayısı: {len(existing_msg_ids)}")

    results = service.users().messages().list(
        userId="me", maxResults=MAX_EMAILS, includeSpamTrash=False
    ).execute()
    messages = results.get("messages", [])

    new_messages = [m for m in messages if m["id"] not in existing_msg_ids]
    if not new_messages:
        print("Tüm e-postalar güncel, eklenecek yeni e-posta bulunamadı.")
        return

    print(f"{len(new_messages)} yeni e-posta bulundu, işleniyor...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    docs_to_add = []
    metadatas_to_add = []
    ids_to_add = []

    for msg_meta in new_messages:
        msg_id = msg_meta["id"]
        try:
            msg = service.users().messages().get(
                userId="me", id=msg_id, format="full"
            ).execute()
            time.sleep(0.2)
        except Exception as e:
            print(f"E-posta okunamadı ({msg_id}): {e}")
            continue

        payload = msg.get("payload", {})
        headers = {h["name"].lower(): h["value"] for h in payload.get("headers", [])}

        subject = headers.get("subject", "(Konusuz)")
        sender = headers.get("from", "Bilinmeyen Gönderen")
        recipient = headers.get("to", "Bilinmeyen Alıcı")
        raw_date = headers.get("date", "")

        try:
            dt = parsedate_to_datetime(raw_date)
            iso_date = dt.strftime("%Y-%m-%d %H:%M")
        except Exception:
            iso_date = raw_date

        body, attachments = extract_body_and_attachments(payload)
        att_text = f" | Ekler: {', '.join(attachments)}" if attachments else ""
        full_text = (
            f"Tarih: {iso_date} | Gönderen: {sender} | Alıcı: {recipient} | "
            f"Konu: {subject}{att_text}\nİçerik: {body}"
        )

        chunks = chunk_text(full_text)
        for idx, chunk in enumerate(chunks):
            docs_to_add.append(f"passage: {chunk}")
            metadatas_to_add.append({
                "source": "email",
                "msg_id": msg_id,
                "subject": subject[:200],
                "sender": sender[:200],
                "recipient": recipient[:200],
                "date": iso_date,
                "chunk_index": idx,
            })
            ids_to_add.append(f"email_{msg_id}_{idx}")

    if not docs_to_add:
        print("İndekslenecek geçerli içerik bulunamadı.")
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

    print(f"Başarılı! {len(new_messages)} yeni e-posta ({len(docs_to_add)} parça) veritabanına eklendi.")


if __name__ == "__main__":
    ingest_email()