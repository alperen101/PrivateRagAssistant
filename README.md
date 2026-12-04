# Private RAG Assistant

A privacy-first personal AI assistant that answers questions strictly using your own local files, Gmail, Telegram messages, and Google Drive documents with zero hallucination.

## Features
- **Multi-Source Ingestion:** Indexes local Mac files (.pdf, .docx, .txt, .md, .py, .java, .csv, .json), Gmail (sent & received), Telegram chats, and Google Drive folders.
- **Incremental Sync & Lazy Loading:** Only new or modified items are processed and vectorized, keeping sync times fast.
- **Hybrid Retrieval:** Combines semantic vector search (`intfloat/multilingual-e5-base`) with metadata filtering (dates, folders, chat names, and Turkish/English query expansion).
- **Zero-Hallucination Guardrails:** Enforces strict similarity thresholds and context-only system prompts so the model never guesses or fabricates answers.
- **Interactive Web UI:** Clean Streamlit interface with source toggles, one-click sync buttons, and expandable citation scores.

## Tech Stack
- **LLM:** Groq API (`openai/gpt-oss-120b` & `openai/gpt-oss-20b`)
- **Embeddings:** `intfloat/multilingual-e5-base` (SentenceTransformers)
- **Vector Database:** ChromaDB (Local Persistent Storage)
- **Frontend:** Streamlit
- **Integrations:** Gmail API, Google Drive API, Telethon

## Setup & Installation
1. Clone the repository and enter the directory.
2. Create and activate a virtual environment: `python3 -m venv venv && source venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Create a `.env` file with `GROQ_API_KEY`, `TELEGRAM_API_ID`, and `TELEGRAM_API_HASH`, and place your Google Cloud `credentials.json` in the root folder.
5. Run the app: `streamlit run app.py`