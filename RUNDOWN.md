# Rundown Migrasi Proyek: Chatbot Tanya-Jawab Panduan KTI Berbasis RAG-LLM

Dokumen ini berisi rencana kerja lengkap dan log hasil akhir migrasi proyek lama (**Chatbot Coffee Shop & Wisata Tulungagung**) menjadi **Chatbot Tanya-Jawab Panduan KTI Berbasis RAG-LLM** menggunakan sumber data pada folder `data/`.

> **Standar Dokumentasi Kode:** Seluruh file kode Python (`rag_engine.py`, `app.py`, `ui.py`) dan seluruh 22 fungsi JavaScript pada `ui.py` telah dilengkapi **komentar/docstring penjelasan per fungsi**.

---

## 1. Ringkasan Kondisi Sumber Data & Lingkungan

- **Sumber Data Utama:** `data/KTI 2026.pdf`
  - Judul dokumen: *Buku Pedoman Penulisan Karya Tulis Ilmiah (KTI) Tahun 2026* — Universitas Nusantara PGRI Kediri.
  - Jumlah halaman PDF: **155 halaman** (304.923 karakter teks; halaman 155 kosong/sampul belakang).
  - Cakupan isi: Halaman Awal, **BAB I – BAB XI**, serta **Lampiran 1 – 22** (terdeteksi menjadi **13 kelompok Bab/Bagian**).
- **Embedding & LLM Lokal:**
  - Embedding lokal: `sentence-transformers/all-MiniLM-L6-v2`
  - LLM lokal (Ollama): `gemma3:4b`

---

## 2. Rundown Pekerjaan

### Fase 1 — Analisis & Pemrosesan Dokumen PDF (`data/KTI 2026.pdf`)
- [x] **1.1** Membuat modul/fungsi ekstraksi teks PDF per halaman menggunakan `pymupdf` (`_bersihkan_teks_halaman`, `_muat_satu_pdf`) lengkap dengan pembersihan nomor halaman header/footer dan penyaringan halaman daftar isi bertitik-titik (`_adalah_halaman_daftar_isi`).
- [x] **1.2** Menambahkan deteksi otomatis struktur **Bab / Bagian** (`KTI_2026_PAGE_MAP` untuk `Halaman Awal`, `BAB I`–`BAB XI`, `Lampiran-Lampiran 1–22`), deteksi **Subbab** (`_deteksi_subbab`), serta pelacakan **nomor halaman PDF** dan **nomor halaman buku**.
- [x] **1.3** Menerapkan *chunking* lintas-halaman dalam Bab yang sama menggunakan `RecursiveCharacterTextSplitter` (`chunk_size=900`, `chunk_overlap=150`, `add_start_index=True`) dan pemetaan offset ke halaman asal (`_cari_info_halaman_dari_offset`), menghasilkan **440 chunks**.

### Fase 2 — Pembaruan Mesin Inti RAG (`rag_engine.py`)
- [x] **2.1** Mengganti pipeline pembacaan Excel lama menjadi pipeline pembacaan seluruh `.pdf` di folder `data/` (`muat_dokumen_data`).
- [x] **2.2** Membangun ulang indeks vektor **FAISS** ke folder `faiss_index/` (`index.faiss`, `index.pkl`, `index_meta.json`) dengan validasi *data signature*, model embedding, dan parameter *chunking* (`pastikan_vector_store`).
- [x] **2.3** Mengimplementasikan pencarian hibrida (**semantik FAISS + skor leksikal kata kunci bahasa Indonesia**) pada seluruh korpus beserta filter metadata **Bab** dan **Kategori** (`cari_panduan_rag`, `lolos_filter`, `_hitung_skor_leksikal`), serta *keyword fallback* jika FAISS tidak tersedia.
- [x] **2.4** Menyusun mode **Retrieval Langsung** (`ringkas_retrieval_tanpa_llm`) dan memperbarui **System Prompt LLM** khusus Asisten Panduan KTI 2026 (`jawab_pertanyaan`) dengan aturan ketat anti-halusinasi dan sitasi Bab/Halaman.
- [x] **2.5** Menambahkan docstring/komentar penjelasan **per fungsi** pada seluruh fungsi di `rag_engine.py` (0 fungsi tanpa docstring).

### Fase 3 — Pembaruan Backend API (`app.py`)
- [x] **3.1** Memperbarui skema Pydantic (`ChatHistoryTurn`, `ChatRequest`, `ReferensiPanduan`, `ChatResponse`, `PanduanListResponse`, `ServerStatusResponse`) agar sesuai domain Panduan KTI.
- [x] **3.2** Memperbarui seluruh endpoint FastAPI:
  - `GET /` & `GET /monitor` — antarmuka web Chatbot Panduan KTI.
  - `GET /health` — status layanan `chatbot-panduan-kti` versi `3.0.0`.
  - `GET /api/panduan/` — daftar, pencarian kata kunci, dan filter *chunk* pedoman berdasarkan Bab & Kategori.
  - `POST /api/chat/` — tanya-jawab RAG-LLM (mendukung filter Bab/Kategori, `top_k`, riwayat percakapan, dan toggle LLM vs Retrieval Langsung).
  - `POST /api/dataset/reload/` — membaca ulang folder `data/` dan membangun ulang indeks FAISS.
  - `GET /api/server/status/` — status Ollama/OpenAI, statistik dokumen PDF & jumlah *chunk*, status FAISS, dan 15 riwayat chat terbaru.
- [x] **3.3** Menambahkan docstring/komentar penjelasan **per fungsi** dan skema di `app.py` (0 fungsi/kelas tanpa docstring).

### Fase 4 — Pembaruan Antarmuka Web (`ui.py`)
- [x] **4.1** Memperbarui judul, identitas visual (tema akademik cobalt OKLCH), deskripsi, dan 4 *preset* pertanyaan seputar Panduan KTI 2026.
- [x] **4.2** Mengganti panel filter di sidebar dengan daftar **Pertanyaan yang Sering Ditanyakan (FAQ)** yang dapat langsung diklik untuk mengirim pertanyaan ke chat, serta memindahkan toggle **Gunakan LLM Ollama** ke panel Status Sistem & RAG.
- [x] **4.3** Memperbarui kartu **Rujukan Sumber Pedoman KTI** pada setiap jawaban chatbot untuk menampilkan **Bab, Subbab, Nomor Halaman Buku & PDF, Kategori, cuplikan isi, dan skor jarak L2 FAISS**.
- [x] **4.4** Memperbarui Tab **Riwayat & Korpus Panduan** untuk meninjau riwayat kueri dan menelusuri potongan isi pedoman sesuai filter.
- [x] **4.5** Menambahkan docstring Python (`render_chatbot_ui`) dan komentar JSDoc pada seluruh 22 fungsi JavaScript di `ui.py`.

### Fase 5 — Dokumentasi, Dependensi, & Penataan File Proyek
- [x] **5.1** Memperbarui `requirements.txt` (menambahkan `pymupdf`, `pypdf`, `langchain-text-splitters`) dan `.env.example`.
- [x] **5.2** Memperbarui `README.md` dan `docs/PRODUCT.md` sesuai arsitektur Chatbot Panduan KTI RAG-LLM.
- [x] **5.3** Menghapus aset proyek wisata lama (`Dataset_Coffeeshop_Tulungagung-v2.xlsx`, `Rag.ipynb`, `evaluasi/`, `docs/PERHITUNGAN_MANUAL_RAG.md`, serta indeks FAISS lama sebelum dibangun ulang).

### Fase 6 — Pengujian, Verifikasi, & Update Rundown
- [x] **6.1** Membangun ulang indeks FAISS dari `data/KTI 2026.pdf` (**440 chunks** dari 13 kelompok Bab/Lampiran dalam **21,939 detik**) dan menyimpannya ke `faiss_index/`.
- [x] **6.2** Menguji retrieval & seluruh endpoint FastAPI (`/health`, `/`, `/api/server/status/`, `/api/panduan/?bab=BAB IX`, `/api/chat/` mode Retrieval Langsung & RAG + Ollama `gemma3:4b`).
- [x] **6.3** Memverifikasi seluruh fungsi Python dan JavaScript memiliki komentar penjelasan per fungsi.
- [x] **6.4** Memperbarui `RUNDOWN.md` dengan seluruh status selesai dan hasil pengujian aktual.

---

## 3. Log Progres & Hasil Implementasi Aktual

- **Status Akhir:** **Selesai & Terverifikasi**
- **Statistik Korpus & Vector Store:**
  - Dokumen terindeks: `KTI 2026.pdf` (155 halaman PDF; halaman teks terbaca hingga PDF #153)
  - Total *chunk*: **440 chunks** (`chunk_size=900`, `chunk_overlap=150`)
  - Backend vector store: `faiss_aktif (disk)` di `faiss_index/` dengan `sentence-transformers/all-MiniLM-L6-v2`
- **Hasil Uji Endpoint & Pipeline:**
  - `GET /health` → `200 OK` (`chatbot-panduan-kti`, v3.0.0)
  - `GET /` → `200 OK` (HTML UI lengkap, 43.647 karakter)
  - `GET /api/server/status/` → `200 OK` (`OLLAMA · gemma3:4b` online, 440 chunks, 13 Bab)
  - `GET /api/panduan/?bab=BAB IX` → `200 OK` (8 chunks BAB IX Pencetakan dan Penjilidan)
  - `POST /api/chat/` (Mode Retrieval Langsung) → `200 OK` (mengembalikan 3 referensi teratas dari `BAB I`)
  - `POST /api/chat/` (RAG + Ollama `gemma3:4b`) → `200 OK` (waktu respons **26,124 detik**, berhasil menjawab *"Durasi minimal ujian sidang KTI adalah 60 menit..."* beserta rujukan `BAB I, Hal. 4` dan aspek penilaian `BAB I, Hal. 5`)
