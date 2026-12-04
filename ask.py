from datetime import datetime
import re
import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

DB_DIR = "vector_db"
SIMILARITY_THRESHOLD = 0.75
TOP_K_PER_SOURCE = 3
MAX_CONTEXT_CHUNKS = 10
RECENT_COUNT = 5
LLM_MODEL = "openai/gpt-oss-120b"
FAST_MODEL = "openai/gpt-oss-20b"
DEFAULT_RESPONSE = "Bununla ilgili yeterli veri yok, cevap veremem."
USER_NAME = "Ahmet Alperen Doğan"
SOURCES = ["document", "email", "telegram", "drive"]

RECENCY_WORDS = [
    "en son", "son gönder", "son gelen", "son attığım", "son yazdığım",
    "son mesaj", "son mail", "son dosya", "son doküman", "en yeni",
    "latest", "most recent", "last", "newest"
]
SENT_WORDS = ["gönderdim", "yolladım", "attım", "gönderdiğim", "attığım", "yazdığım", "i sent", "did i send"]
RECEIVED_WORDS = ["gelen", "aldım", "bana gelen", "received", "got"]

FOLDER_ALIASES = {
    "Downloads": ["indirilen", "downloads"],
    "Desktop": ["masaüstü", "masa üstü", "desktop"],
    "Documents": ["belgeler", "documents"],
    "docs": ["data/docs", "yerel klasör"]
}

SYSTEM_PROMPT = """Sen {user_name} adlı kullanıcının kişisel yapay zeka asistanısın. Kullanıcı "ben", "benim", "I", "my" dediğinde {user_name} kişisinden bahsediyordur.
SADECE sana verilen <context> etiketleri içindeki bilgileri kullanarak cevap ver.
Dokümanlar, mailler, Telegram mesajları ve Google Drive dosyaları Türkçe veya İngilizce olabilir; soru kaynaklardan farklı bir dilde sorulmuş olabilir.

Kurallar:
1. Kesinlikle genel kültürünü kullanma, tahmin yürütme ve bilgi uydurma.
2. Eğer <context> içinde soruyu yanıtlayan bilgi varsa, kısa, net ve profesyonel şekilde cevapla.
3. Eğer <context> içindeki bilgiler soruyu yanıtlamak için yetersizse veya konuyla ilgisizse, başka hiçbir şey yazmadan tam olarak şu cevabı ver: "{default}"
4. Kullandığın kaynakları cümle sonlarında [1], [2] şeklinde belirt.
5. Tarih, kişi, konum, dosya adı, klasör adı ve mail ekleri sorularında köşeli parantez içindeki başlık bilgilerini (Tarih, Klasör, Kimden, Kime, Ekler, Doküman, Telegram Mesajı, Sohbet, Yön, Google Drive Dosyası) mutlaka kullan.
6. "[Gönderilen Mail]" ve "Ben (Giden Mesaj)" kullanıcının gönderdiği içeriklerdir; "[Gelen Mail]" ve "(Gelen Mesaj)" kullanıcıya gelen içeriklerdir. "En son / latest" sorularında Tarih değerlerini karşılaştırıp en güncel olanı seç.
7. Soruyu SORULDUĞU DİLDE (Türkçe sorulduysa Türkçe, İngilizce sorulduysa İngilizce) cevapla.
Bugünün tarihi: {today}"""

TRANSLATE_PROMPT = """Translate the user's question into both Turkish and English.
Do NOT answer the question. Return exactly two lines:
TR: <Turkish version>
EN: <English version>"""

embedder = SentenceTransformer("intfloat/multilingual-e5-base")
client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_or_create_collection(
    name="personal_data",
    metadata={"hnsw:space": "cosine"}
)
llm = Groq()

def expand_query(question):
    response = llm.chat.completions.create(
        model=FAST_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": TRANSLATE_PROMPT},
            {"role": "user", "content": question}
        ]
    )
    queries = [question]
    for line in response.choices[0].message.content.splitlines():
        line = line.strip()
        if line.startswith(("TR:", "EN:")):
            translated = line[3:].strip()
            if translated and translated not in queries:
                queries.append(translated)
    return queries

def strip_turkish_suffix(word):
    suffixes = ["nden", "ndan", "ye", "ya", "yi", "yı", "yu", "yü", "den", "dan", "ten", "tan", "in", "ın", "un", "ün", "le", "la", "e", "a", "i", "ı"]
    for s in suffixes:
        if len(word) - len(s) >= 3 and word.endswith(s):
            return word[:-len(s)]
    return word

def get_telegram_chat_matches(question):
    q_lower = question.lower()
    raw_words = [w for w in re.findall(r"[a-zçğıöşü]+", q_lower) if len(w) >= 3]
    stop_words = {
        "telegram", "telegramda", "mesaj", "mesajları", "mesajlar", "attığım",
        "yazdığım", "gönderdiğim", "gelen", "oku", "yaz", "nedir", "neler",
        "kim", "kime", "ne", "zaman", "son", "bana", "benim", "ile", "hakkında",
        "indirilenler", "indirilenlerdeki", "masaüstü", "masaüstündeki", "belgeler",
        "belgelerdeki", "dosya", "dosyam", "dosyamı", "özetle", "drive"
    }
    candidate_names = []
    for w in raw_words:
        if w in stop_words:
            continue
        candidate_names.append(w)
        stem = strip_turkish_suffix(w)
        if stem not in candidate_names and stem not in stop_words:
            candidate_names.append(stem)

    if not candidate_names:
        return []

    data = collection.get(where={"source": "telegram"}, include=["documents", "metadatas"])
    matched = []
    want_sent = any(w in q_lower for w in SENT_WORDS)
    want_received = any(w in q_lower for w in RECEIVED_WORDS)

    for cid, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        chat_lower = meta.get("chat_name", "").lower()
        if any(name in chat_lower for name in candidate_names):
            direction = meta.get("direction", "")
            if want_sent and direction and direction != "sent":
                continue
            if want_received and direction and direction != "received":
                continue
            matched.append((cid, text, meta))

    matched.sort(key=lambda item: item[2].get("timestamp", 0), reverse=True)
    return [
        {"id": cid, "text": text, "meta": meta, "similarity": 1.0, "recent": True}
        for cid, text, meta in matched[:5]
    ]

def detect_target_folder(q_lower):
    for folder_name, keywords in FOLDER_ALIASES.items():
        if any(kw in q_lower for kw in keywords):
            return folder_name
    return None

def search_database(queries):
    all_selected = []

    for src in SOURCES:
        best_hits_for_source = {}
        for q in queries:
            query_vector = embedder.encode("query: " + q, normalize_embeddings=True).tolist()
            try:
                results = collection.query(
                    query_embeddings=[query_vector],
                    n_results=TOP_K_PER_SOURCE,
                    where={"source": src}
                )
            except Exception:
                continue

            if not results["ids"] or not results["ids"][0]:
                continue

            for chunk_id, text, meta, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                similarity = 1 - distance
                if chunk_id not in best_hits_for_source or similarity > best_hits_for_source[chunk_id]["similarity"]:
                    best_hits_for_source[chunk_id] = {
                        "id": chunk_id,
                        "text": text,
                        "meta": meta,
                        "similarity": similarity,
                        "recent": False
                    }

        sorted_src_hits = sorted(best_hits_for_source.values(), key=lambda x: x["similarity"], reverse=True)
        all_selected.extend(sorted_src_hits[:TOP_K_PER_SOURCE])

    all_selected.sort(key=lambda x: x["similarity"], reverse=True)
    return all_selected

def get_recent_items(question):
    q_lower = question.lower()
    target_folder = detect_target_folder(q_lower)
    is_recent = any(word in q_lower for word in RECENCY_WORDS)

    if not is_recent and not target_folder:
        return []

    if target_folder:
        where_filter = {"source": "document"}
    elif "telegram" in q_lower or "mesaj" in q_lower:
        where_filter = {"source": "telegram"}
    elif "drive" in q_lower:
        where_filter = {"source": "drive"}
    elif "dosya" in q_lower or "doküman" in q_lower or "belge" in q_lower:
        where_filter = {"source": "document"}
    elif any(word in q_lower for word in SENT_WORDS):
        where_filter = {"$and": [{"source": "email"}, {"direction": "sent"}]}
    elif any(word in q_lower for word in RECEIVED_WORDS):
        where_filter = {"$and": [{"source": "email"}, {"direction": "received"}]}
    else:
        where_filter = {"source": "email"}

    data = collection.get(where=where_filter, include=["documents", "metadatas"])
    items = []
    for cid, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        if meta.get("source") in ("email", "drive") and not cid.endswith("::0"):
            continue
        if target_folder and meta.get("folder", "").lower() != target_folder.lower():
            continue
        items.append((cid, text, meta))

    items.sort(key=lambda item: item[2].get("timestamp", 0), reverse=True)

    return [
        {"id": cid, "text": text, "meta": meta, "similarity": 1.0, "recent": True}
        for cid, text, meta in items[:RECENT_COUNT]
    ]

def ask(question):
    queries = expand_query(question)
    print("\nArama sorguları:", queries)

    chat_hits = get_telegram_chat_matches(question)
    recent_hits = [] if chat_hits else get_recent_items(question)
    priority_hits = chat_hits + recent_hits
    semantic_hits = search_database(queries)

    print("--- Arama Sonuçları (+ = eşiği geçti, R = doğrudan/tarih eşleşmesi) ---")
    for hit in priority_hits:
        folder_info = f" ({hit['meta'].get('folder')})" if hit['meta'].get('folder') else ""
        print(f" [R] Tarih: {hit['meta'].get('date', '')} | Kaynak: {hit['meta'].get('file_name', '')}{folder_info}")
    for hit in semantic_hits:
        status = "+" if hit["similarity"] >= SIMILARITY_THRESHOLD else "-"
        source_name = hit["meta"].get("file_name") or hit["meta"].get("subject") or hit["id"]
        print(f" [{status}] Benzerlik: {hit['similarity']:.3f} | Kaynak: {source_name}")

    priority_ids = {r["id"] for r in priority_hits}
    valid_semantic = [
        h for h in semantic_hits
        if h["similarity"] >= SIMILARITY_THRESHOLD and h["id"] not in priority_ids
    ]
    valid_hits = (priority_hits + valid_semantic)[:MAX_CONTEXT_CHUNKS]

    if not valid_hits:
        return DEFAULT_RESPONSE

    context = "\n\n---\n\n".join(
        f"[{i}] {hit['text']}" for i, hit in enumerate(valid_hits, 1)
    )

    system_msg = SYSTEM_PROMPT.format(
        user_name=USER_NAME,
        default=DEFAULT_RESPONSE,
        today=datetime.now().strftime("%Y-%m-%d")
    )

    response = llm.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": f"<context>\n{context}\n</context>\n\nSoru: {question}"}
        ]
    )

    return response.choices[0].message.content

if __name__ == "__main__":
    print("Asistan hazır! Çıkmak için 'q' yazabilirsin.")
    while True:
        user_question = input("\nSoru: ").strip()
        if not user_question:
            continue
        if user_question.lower() == "q":
            print("Görüşmek üzere!")
            break
        answer = ask(user_question)
        print("\nCevap:", answer)