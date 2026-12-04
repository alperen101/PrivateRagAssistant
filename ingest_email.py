import base64
import os
from datetime import datetime
from email.utils import parsedate_to_datetime
import chromadb
from bs4 import BeautifulSoup
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
DB_DIR = "vector_db"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MAX_EMAILS = 250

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

def get_gmail_service():
    creds = None
    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file("credentials.json", SCOPES)
            creds = flow.run_local_server(port=0)
        with open("token.json", "w") as token:
            token.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)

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

def extract_body_and_attachments(payload):
    body_parts = []
    attachments = []

    def walk(part):
        filename = part.get("filename")
        if filename:
            attachments.append(filename)

        mime = part.get("mimeType", "")
        data = part.get("body", {}).get("data")
        if data and mime in ("text/plain", "text/html"):
            decoded = base64.urlsafe_b64decode(data).decode("utf-8", errors="ignore")
            if mime == "text/html":
                soup = BeautifulSoup(decoded, "html.parser")
                decoded = soup.get_text(" ", strip=True)
            body_parts.append(decoded)

        for sub in part.get("parts", []):
            walk(sub)

    walk(payload)
    return " ".join(" ".join(body_parts).split()), attachments

def ingest_email():
    service = get_gmail_service()

    existing = collection.get(where={"source": "email"}, include=[])
    existing_msg_ids = {
        cid.split("::")[1] for cid in existing["ids"] if "::" in cid
    }

    results = service.users().messages().list(userId="me", maxResults=MAX_EMAILS).execute()
    messages = results.get("messages", [])
    new_messages = [m for m in messages if m["id"] not in existing_msg_ids]

    if not new_messages:
        print("E-posta: 0 yeni mail bulundu (veritabanı güncel).")
        return

    added_emails = 0
    added_chunks = 0

    for msg_info in new_messages:
        msg_id = msg_info["id"]
        msg = service.users().messages().get(userId="me", id=msg_id, format="full").execute()
        label_ids = msg.get("labelIds", [])
        direction = "sent" if "SENT" in label_ids else "received"
        direction_tag = "[Gönderilen Mail]" if direction == "sent" else "[Gelen Mail]"

        headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
        subject = headers.get("subject", "(Konu Yok)")
        sender = headers.get("from", "Bilinmiyor")
        recipient = headers.get("to", "Bilinmiyor")
        raw_date = headers.get("date", "")

        try:
            dt = parsedate_to_datetime(raw_date)
            ts = dt.timestamp()
            formatted_date = dt.strftime("%Y-%m-%d %H:%M")
        except Exception:
            ts = int(msg.get("internalDate", 0)) / 1000.0
            formatted_date = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else raw_date

        body, attachments = extract_body_and_attachments(msg.get("payload", {}))
        if not body and not attachments:
            continue

        att_str = ", ".join(attachments) if attachments else "Yok"
        chunks = chunk_text(body[:8000]) or ["(İçerik yok, yalnızca ek dosya bulunuyor)"]

        for i, chunk in enumerate(chunks):
            chunk_id = f"email::{msg_id}::{i}"
            enriched_text = (
                f"{direction_tag} [Konu: {subject} | Kimden: {sender} | Kime: {recipient} | Tarih: {formatted_date} | Ekler: {att_str}]\n"
                f"{chunk}"
            )
            vector = get_embedder().encode("passage: " + enriched_text, normalize_embeddings=True).tolist()

            collection.upsert(
                ids=[chunk_id],
                embeddings=[vector],
                documents=[enriched_text],
                metadatas=[{
                    "source": "email",
                    "direction": direction,
                    "subject": f"Mail: {subject}",
                    "sender": sender,
                    "date": formatted_date,
                    "timestamp": ts
                }]
            )
            added_chunks += 1

        added_emails += 1

    print(f"E-posta: {added_emails} yeni mail eklendi ({added_chunks} parça).")

if __name__ == "__main__":
    ingest_email()