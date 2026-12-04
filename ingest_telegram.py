import asyncio
import os
from collections import defaultdict
from datetime import datetime
import chromadb
from dotenv import load_dotenv
from telethon import TelegramClient

load_dotenv()

API_ID = int(os.getenv("TELEGRAM_API_ID", "0"))
API_HASH = os.getenv("TELEGRAM_API_HASH", "")
SESSION_NAME = "telegram_session"
DB_DIR = "vector_db"
DIALOG_LIMIT = 30
MSG_LIMIT_PER_CHAT = 100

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

async def fetch_and_ingest():
    if not API_ID or not API_HASH:
        print("Hata: .env dosyasında TELEGRAM_API_ID ve TELEGRAM_API_HASH tanımlı olmalı.")
        return

    existing = collection.get(where={"source": "telegram"}, include=[])
    existing_ids = set(existing["ids"])
    today_str = datetime.now().strftime("%Y-%m-%d")

    tg_client = TelegramClient(SESSION_NAME, API_ID, API_HASH)
    await tg_client.start()

    updated_days = 0
    added_chunks = 0

    async for dialog in tg_client.iter_dialogs(limit=DIALOG_LIMIT):
        chat_id = dialog.id
        chat_name = dialog.name or "Bilinmeyen Sohbet"
        if dialog.is_channel and not dialog.is_group:
            continue

        grouped_by_day = defaultdict(list)
        async for msg in tg_client.iter_messages(dialog.entity, limit=MSG_LIMIT_PER_CHAT):
            if not msg.text or not msg.date:
                continue
            local_dt = msg.date.astimezone()
            day_key = local_dt.strftime("%Y-%m-%d")
            time_str = local_dt.strftime("%H:%M")
            sender_tag = "Ben (Giden Mesaj)" if msg.out else f"{chat_name} (Gelen Mesaj)"
            grouped_by_day[day_key].append((
                local_dt.timestamp(),
                msg.out,
                f"[{time_str}] {sender_tag}: {' '.join(msg.text.split())}"
            ))

        for day_key, entries in grouped_by_day.items():
            doc_id = f"tg::{chat_id}::{day_key}"
            if doc_id in existing_ids and day_key != today_str:
                continue

            entries.sort(key=lambda x: x[0])
            latest_ts = entries[-1][0]
            latest_date_str = datetime.fromtimestamp(latest_ts).strftime("%Y-%m-%d %H:%M")

            has_sent = any(e[1] for e in entries)
            has_received = any(not e[1] for e in entries)
            if has_sent and has_received:
                direction = "mixed"
            elif has_sent:
                direction = "sent"
            else:
                direction = "received"

            combined_lines = "\n".join(e[2] for e in entries)[:8000]
            enriched_text = (
                f"[Telegram Mesajı | Sohbet: {chat_name} | Tarih: {latest_date_str}]\n"
                f"{combined_lines}"
            )
            vector = get_embedder().encode("passage: " + enriched_text, normalize_embeddings=True).tolist()

            collection.upsert(
                ids=[doc_id],
                embeddings=[vector],
                documents=[enriched_text],
                metadatas=[{
                    "source": "telegram",
                    "chat_name": f"Telegram ({chat_name})",
                    "file_name": f"Telegram ({chat_name})",
                    "direction": direction,
                    "date": latest_date_str,
                    "timestamp": latest_ts
                }]
            )
            updated_days += 1
            added_chunks += 1

    await tg_client.disconnect()
    print(f"Telegram: {updated_days} yeni/güncel sohbet günü işlendi ({added_chunks} parça).")

def ingest_telegram():
    asyncio.run(fetch_and_ingest())

if __name__ == "__main__":
    ingest_telegram()