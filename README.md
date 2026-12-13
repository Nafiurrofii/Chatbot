# Chatbot Tanya-Jawab Panduan KTI Berbasis RAG-LLM

Asisten tanya-jawab berbasis **Retrieval-Augmented Generation (RAG)** dengan sumber korpus resmi `data/KTI 2026.pdf` (*Buku Pedoman Penulisan Karya Tulis Ilmiah Tahun 2026* Universitas Nusantara PGRI Kediri, 155 halaman), indeks vektor **FAISS**, embedding **HuggingFace (`all-MiniLM-L6-v2`)**, dan LLM lokal **Ollama (`gemma3:4b`)**.

## Struktur Proyek

| File / Folder | Fungsi |
|---|---|
| `app.py` | Aplikasi web **FastAPI** + endpoint API (`/api/chat/`, `/api/panduan/`, `/api/server/status/`, `/api/dataset/reload/`) |
| `rag_engine.py` | Mesin inti RAG: ekstraksi PDF PyMuPDF, deteksi Bab/Subbab/Halaman, *chunking*, cache indeks FAISS di disk, & prompt LLM |
| `ui.py` | Antarmuka web HTML/CSS/JS interaktif (chat, filter Bab/Kategori, penjelajah korpus, & monitor status server) |
| `data/` | Folder sumber dokumen PDF Panduan KTI (`KTI 2026.pdf`) |
| `faiss_index/` | Indeks vektor FAISS yang tersimpan di disk (`index.faiss`, `index.pkl`, `index_meta.json`) |
| `docs/PRODUCT.md` | Catatan panduan produk & desain antarmuka |
| `RUNDOWN.md` | Rencana kerja migrasi proyek & log hasil pengujian |
| `.env` | Pengaturan provider AI (`ollama` / `openai`), nama model, dan parameter *chunking* |

## Cara Menjalankan Aplikasi Web & UI

1. Pastikan Ollama berjalan (`ollama serve`) dan model `gemma3:4b` tersedia (`ollama list`).
2. Jalankan aplikasi dari folder root proyek:
   ```powershell
   python app.py
   ```
   *(Atau: `uvicorn app:app --reload --port 8000`)*
3. Buka **`http://localhost:8000`** di browser.

> Jika Ollama sedang mati, matikan centang **Gunakan LLM Ollama** di sidebar UI untuk memakai **Mode Retrieval Langsung**.
