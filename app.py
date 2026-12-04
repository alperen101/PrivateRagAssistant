from datetime import datetime
import re
import subprocess
import sys
import chromadb
import streamlit as st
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
    "en son", "son ", "en yeni", "latest", "most recent", "last", "newest"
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
5. Tarih, kişi, konum, dosya adı, klasör adı, boyut ve mail ekleri sorularında köşeli parantez içindeki başlık bilgilerini (Tarih, Klasör, Boyut, Kimden, Kime, Konu, Ekler, Doküman, Telegram Mesajı, Sohbet, Yön, Google Drive Dosyası) mutlaka kullan.
6. "[Gönderilen Mail]" ve "Ben (Giden Mesaj)" kullanıcının gönderdiği içeriklerdir; "[Gelen Mail]" ve "(Gelen Mesaj)" kullanıcıya gelen içeriklerdir. "Son / en son / latest" sorularında [Tarih Sırası: 1 (En Yeni)] etiketinden başlayarak en güncel kayıtları sırala ve özetle.
7. Soruyu SORULDUĞU DİLDE (Türkçe sorulduysa Türkçe, İngilizce sorulduysa İngilizce) cevapla.
Bugünün tarihi: {today}"""

TRANSLATE_PROMPT = """Translate the user's question into both Turkish and English.
Do NOT answer the question. Return exactly two lines:
TR: <Turkish version>
EN: <English version>"""

st.set_page_config(page_title="Private RAG Assistant", page_icon="🔒", layout="wide")

@st.cache_resource
def load_resources():
    embedder = SentenceTransformer("intfloat/multilingual-e5-base")
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(
        name="personal_data",
        metadata={"hnsw:space": "cosine"}
    )
    llm = Groq()
    return embedder, collection, llm

embedder, collection, llm = load_resources()

def tr_lower(text):
    return text.replace("İ", "i").replace("I", "ı").lower()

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

def get_telegram_chat_matches(question, active_sources):
    if "telegram" not in active_sources:
        return []
    q_lower = tr_lower(question)
    if any(w in q_lower for w in ["mail", "e-posta", "eposta", "drive", "drivede", "drive'da", "indirilen", "masaüstü", "belgeler", "dosya", "klasör"]):
        if "telegram" not in q_lower and "mesaj" not in q_lower:
            return []

    raw_words = [w for w in re.findall(r"[a-zçğıöşü]+", q_lower) if len(w) >= 3]
    stop_words = {
        "telegram", "telegramda", "mesaj", "mesajları", "mesajlar", "attığım",
        "yazdığım", "gönderdiğim", "gelen", "oku", "yaz", "nedir", "neler",
        "kim", "kime", "ne", "zaman", "son", "iki", "üç", "bana", "benim",
        "ile", "hakkında", "indirilenler", "indirilenlerdeki", "masaüstü",
        "masaüstündeki", "belgeler", "belgelerdeki", "dosya", "dosyam",
        "dosyamı", "özetle", "drive", "drivede", "klasör", "klasörünün",
        "içinde", "mail", "mailim", "mailimi", "maillerimi", "söyle"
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
        chat_lower = tr_lower(meta.get("chat_name", ""))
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

def get_drive_folder_matches(question, active_sources):
    if "drive" not in active_sources:
        return []
    q_lower = tr_lower(question)
    if "drive" not in q_lower and "klasör" not in q_lower:
        return []

    data = collection.get(where={"source": "drive"}, include=["documents", "metadatas"])
    seen_parents = set()
    matched = []

    paired = sorted(
        zip(data["ids"], data["documents"], data["metadatas"]),
        key=lambda x: x[2].get("timestamp", 0),
        reverse=True
    )

    for cid, text, meta in paired:
        folder_name = meta.get("folder", "")
        folder_lower = tr_lower(folder_name)
        if not folder_lower or folder_lower == "drive ana dizin":
            continue
        if folder_lower in q_lower:
            parent_id = cid.rsplit("::", 1)[0] if "::" in cid else cid
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            matched.append((cid, text, meta))

    return [
        {"id": cid, "text": text, "meta": meta, "similarity": 1.0, "recent": True}
        for cid, text, meta in matched[:MAX_CONTEXT_CHUNKS]
    ]

def detect_target_folder(q_lower):
    for folder_name, keywords in FOLDER_ALIASES.items():
        if any(kw in q_lower for kw in keywords):
            return folder_name
    return None

def search_database(queries, active_sources):
    all_selected = []
    for src in active_sources:
        best_hits = {}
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
                if chunk_id not in best_hits or similarity > best_hits[chunk_id]["similarity"]:
                    best_hits[chunk_id] = {
                        "id": chunk_id,
                        "text": text,
                        "meta": meta,
                        "similarity": similarity,
                        "recent": False
                    }

        sorted_src = sorted(best_hits.values(), key=lambda x: x["similarity"], reverse=True)
        all_selected.extend(sorted_src[:TOP_K_PER_SOURCE])

    all_selected.sort(key=lambda x: x["similarity"], reverse=True)
    return all_selected

def get_recent_items(question, active_sources):
    q_lower = tr_lower(question)
    target_folder = detect_target_folder(q_lower)
    is_recent = any(word in q_lower for word in RECENCY_WORDS)

    if not is_recent and not target_folder:
        return []

    if target_folder and "document" in active_sources:
        where_filter = {"source": "document"}
    elif ("telegram" in q_lower or "mesaj" in q_lower) and "telegram" in active_sources:
        where_filter = {"source": "telegram"}
    elif "drive" in q_lower and "drive" in active_sources:
        where_filter = {"source": "drive"}
    elif ("dosya" in q_lower or "doküman" in q_lower or "belge" in q_lower) and "document" in active_sources:
        where_filter = {"source": "document"}
    elif "email" in active_sources:
        if any(word in q_lower for word in SENT_WORDS):
            where_filter = {"$and": [{"source": "email"}, {"direction": "sent"}]}
        elif any(word in q_lower for word in RECEIVED_WORDS):
            where_filter = {"$and": [{"source": "email"}, {"direction": "received"}]}
        else:
            where_filter = {"source": "email"}
    else:
        return []

    data = collection.get(where=where_filter, include=["documents", "metadatas"])
    items = []
    seen_parents = set()

    paired = sorted(
        zip(data["ids"], data["documents"], data["metadatas"]),
        key=lambda x: x[2].get("timestamp", 0),
        reverse=True
    )

    for cid, text, meta in paired:
        if target_folder and tr_lower(meta.get("folder", "")) != tr_lower(target_folder):
            continue
        parent_id = cid.rsplit("::", 1)[0] if "::" in cid else cid
        if parent_id in seen_parents:
            continue
        seen_parents.add(parent_id)
        items.append((cid, text, meta))

    ranked = []
    for rank, (cid, text, meta) in enumerate(items[:RECENT_COUNT], 1):
        label = f"[Tarih Sırası: {rank}{' (En Yeni)' if rank == 1 else ''}]\n{text}"
        ranked.append({"id": cid, "text": label, "meta": meta, "similarity": 1.0, "recent": True})
    return ranked

def run_rag(question, active_sources):
    queries = expand_query(question)
    chat_hits = get_telegram_chat_matches(question, active_sources)
    drive_folder_hits = [] if chat_hits else get_drive_folder_matches(question, active_sources)
    recent_hits = [] if (chat_hits or drive_folder_hits) else get_recent_items(question, active_sources)
    priority_hits = chat_hits + drive_folder_hits + recent_hits
    semantic_hits = search_database(queries, active_sources)

    priority_ids = {r["id"] for r in priority_hits}
    valid_semantic = [
        h for h in semantic_hits
        if h["similarity"] >= SIMILARITY_THRESHOLD and h["id"] not in priority_ids
    ]
    valid_hits = (priority_hits + valid_semantic)[:MAX_CONTEXT_CHUNKS]

    if not valid_hits:
        return DEFAULT_RESPONSE, [], queries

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

    return response.choices[0].message.content, valid_hits, queries

with st.sidebar:
    st.title("🔒 Private RAG")
    st.caption(f"Kullanıcı: **{USER_NAME}**")
    st.metric("Toplam Vektör Parçası", collection.count())

    st.subheader("Aktif Veri Kaynakları")
    use_docs = st.checkbox("📄 Yerel Dosyalar (Mac)", value=True)
    use_email = st.checkbox("📧 Gmail E-postaları", value=True)
    use_tg = st.checkbox("✈️ Telegram Mesajları", value=True)
    use_drive = st.checkbox("☁️ Google Drive", value=True)

    active_sources = []
    if use_docs:
        active_sources.append("document")
    if use_email:
        active_sources.append("email")
    if use_tg:
        active_sources.append("telegram")
    if use_drive:
        active_sources.append("drive")

    st.divider()
    st.subheader("Veri Senkronizasyonu")
    if st.button("📄 Yerel Dosyaları Güncelle", use_container_width=True):
        with st.spinner("Mac dosyaları taranıyor..."):
            subprocess.run([sys.executable, "ingest_docs.py"], check=True)
        st.success("Dosyalar güncellendi!")
        st.rerun()

    if st.button("📧 Mailleri Güncelle", use_container_width=True):
        with st.spinner("Gmail taranıyor..."):
            subprocess.run([sys.executable, "ingest_email.py"], check=True)
        st.success("Mailler güncellendi!")
        st.rerun()

    if st.button("✈️ Telegram'ı Güncelle", use_container_width=True):
        with st.spinner("Telegram taranıyor..."):
            subprocess.run([sys.executable, "ingest_telegram.py"], check=True)
        st.success("Telegram mesajları güncellendi!")
        st.rerun()

    if st.button("☁️ Drive'ı Güncelle", use_container_width=True):
        with st.spinner("Google Drive taranıyor..."):
            subprocess.run([sys.executable, "ingest_drive.py"], check=True)
        st.success("Drive dosyaları güncellendi!")
        st.rerun()

    if st.button("🗑️ Sohbeti Temizle", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.header("Kişisel Veri Asistanı")
st.caption("Mac dosyalarınız, Gmail e-postalarınız, Telegram mesajlarınız ve Google Drive dosyalarınız üzerinden sıfır halüsinasyon ile yanıt üretir.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("🔍 Kullanılan Kaynaklar ve Skorlar"):
                for idx, s in enumerate(msg["sources"], 1):
                    src_name = s["meta"].get("file_name") or s["meta"].get("subject") or s["id"]
                    folder_tag = f" ({s['meta'].get('folder')})" if s["meta"].get("folder") else ""
                    badge = "Doğrudan / Tarih Eşleşmesi [R]" if s.get("recent") else f"Benzerlik: {s['similarity']:.3f}"
                    st.markdown(f"**[{idx}] {src_name}{folder_tag}** — `{badge}`")
                    st.caption(s["text"][:350] + ("..." if len(s["text"]) > 350 else ""))

if prompt := st.chat_input("Dosyalarınız, mailleriniz, Telegram mesajlarınız veya Drive hakkında soru sorun..."):
    if not active_sources:
        st.warning("Lütfen sol menüden en az bir veri kaynağı seçin.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Veri kaynakları taranıyor..."):
                answer, sources, queries = run_rag(prompt, active_sources)
            st.markdown(answer)
            if sources:
                with st.expander("🔍 Kullanılan Kaynaklar ve Skorlar"):
                    for idx, s in enumerate(sources, 1):
                        src_name = s["meta"].get("file_name") or s["meta"].get("subject") or s["id"]
                        folder_tag = f" ({s['meta'].get('folder')})" if s["meta"].get("folder") else ""
                        badge = "Doğrudan / Tarih Eşleşmesi [R]" if s.get("recent") else f"Benzerlik: {s['similarity']:.3f}"
                        st.markdown(f"**[{idx}] {src_name}{folder_tag}** — `{badge}`")
                        st.caption(s["text"][:350] + ("..." if len(s["text"]) > 350 else ""))

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })