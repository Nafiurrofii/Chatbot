# Flowchart Pipeline RAG-LLM Chatbot Panduan KTI 2026

Dokumen ini memvisualisasikan alur kerja lengkap sistem **Chatbot Tanya-Jawab Panduan KTI 2026** dari tahap awal **pengolahan data PDF** (`data/KTI 2026.pdf`) hingga tahap **pembangkitan dan penyajian jawaban** kepada pengguna di antarmuka web.

---

## 1. Flowchart Keseluruhan (End-to-End: Olah Data sampai Selesai)

```mermaid
flowchart TD
    A(["Mulai"]) --> B["Baca File PDF di Folder data/ (KTI 2026.pdf, 155 hal)"]
    B --> C["Ekstraksi Teks per Halaman dengan PyMuPDF (_muat_satu_pdf)"]
    C --> D["Pembersihan Teks & Nomor Halaman Buku (_bersihkan_teks_halaman)"]
    D --> E{"Halaman Kosong (<25 kar) atau Daftar Isi (....)?"}
    E -- "Ya" --> F["Lewati Halaman"]
    E -- "Tidak" --> G["Deteksi Bab, Kategori, & Subbab (_deteksi_metadata_halaman)"]
    G --> H["Gabungkan Teks Halaman Berurutan dalam Bab yang Sama"]
    H --> I["Chunking Teks (chunk_size=900, overlap=150, add_start_index=True)"]
    I --> J["Petakan Offset ke Halaman PDF, Halaman Buku, & Subbab (440 Chunks)"]
    J --> K{"Manifest faiss_index/index_meta.json Valid?"}
    K -- "Ya" --> L["Muat Indeks FAISS dari Disk (faiss_index/)"]
    K -- "Tidak" --> M["Ubah Teks Chunk ke Vektor 384-D (all-MiniLM-L6-v2)"]
    M --> N["Bangun & Simpan Indeks FAISS + index_meta.json ke Disk"]
    L --> O["Server FastAPI Siap Menerima Pertanyaan (app.py)"]
    N --> O

    O --> P["Pengguna Mengirim Pertanyaan via Web UI / FAQ (POST /api/chat/)"]
    P --> Q["Ekstrak Token Kata Kunci & Hitung Vektor Query 384-D"]
    Q --> R{"Indeks FAISS Tersedia?"}
    R -- "Ya" --> S["Hitung Jarak L2 Kuadrat FAISS untuk 440 Chunks"]
    S --> T["Hitung Skor Gabungan: 0.55 x S_vektor + 0.45 x S_leksikal"]
    R -- "Tidak (Fallback)" --> U["Hitung Skor Leksikal Kata Kunci (_hitung_skor_leksikal)"]
    T --> V["Urutkan & Ambil Top-K Chunk Terbaik (default top_k=5)"]
    U --> V
    V --> W{"Hasil Retrieval Ditemukan?"}
    W -- "Tidak" --> X["Kembalikan Pesan Tidak Ditemukan"]
    W -- "Ya" --> Y{"Toggle gunakan_ai = True?"}
    Y -- "Tidak" --> Z["Susun Ringkasan Kutipan Langsung (ringkas_retrieval_tanpa_llm)"]
    Y -- "Ya" --> AA["Susun Grounded System Prompt + 5 Konteks + 4 Riwayat Chat"]
    AA --> AB["Generasi Jawaban via Ollama gemma3:4b (temp=0.2, max_tokens=700)"]
    Z --> AC["Kembalikan JSON Jawaban, Sumber Bab/Halaman, & Skor L2"]
    AB --> AC
    X --> AC
    AC --> AD["Tampilkan Jawaban + Kartu Rujukan di UI (ui.py) & Simpan Log"]
    AD --> AE(["Selesai"])
```

---

## 2. Flowchart Detail Bagian 1: Tahap Olah Data & Indexing (`rag_engine.py`)

Tahap ini berjalan saat server mulai (`lifespan` -> `pastikan_vector_store`) atau saat tombol **Muat Ulang Indeks** ditekan (`POST /api/dataset/reload/`).

```mermaid
flowchart TD
    S1(["Mulai Olah Data"]) --> S2["Pindai File *.pdf di Folder data/ (muat_dokumen_data)"]
    S2 --> S3["Hitung Signature File: Nama + Ukuran + Waktu Modifikasi"]
    S3 --> S4{"Cache Memori DataFrame Masih Cocok?"}
    S4 -- "Ya" --> S10["Gunakan DataFrame 440 Chunks dari Memori"]
    S4 -- "Tidak" --> S5["Buka PDF dengan pymupdf.open() Halaman 1 sampai 155"]
    S5 --> S6["Hapus Nomor Halaman Terisolasi & Rapikan Spasi (_bersihkan_teks_halaman)"]
    S6 --> S7["Filter Halaman Sampul Kosong & Halaman Daftar Isi (_adalah_halaman_daftar_isi)"]
    S7 --> S8["Petakan ke 13 Bab Resmi (KTI_2026_PAGE_MAP) & Deteksi Subbab"]
    S8 --> S9["Gabungkan Teks per Bab -> Split 900 Kar Overlap 150 -> Catat Hal. Asal"]
    S9 --> S10
    S10 --> S11["Format Teks Indeks: Sumber | Bab | Subbab | Kategori | Halaman | Isi"]
    S11 --> S12{"Indeks di faiss_index/ Cocok dengan Signature & Parameter?"}
    S12 -- "Ya" --> S13["FAISS.load_local() dari faiss_index/"]
    S12 -- "Tidak" --> S14["Embedding all-MiniLM-L6-v2 -> FAISS.from_documents() -> save_local()"]
    S13 --> S15(["Indeks Vector Store Siap"])
    S14 --> S15
```

---

## 3. Flowchart Detail Bagian 2: Tahap Tanya-Jawab RAG-LLM (`app.py` & `ui.py`)

Tahap ini berjalan setiap kali pengguna mengetik pertanyaan atau mengeklik tombol **Pertanyaan yang Sering Ditanyakan** di sidebar.

```mermaid
flowchart TD
    Q1(["Pengguna Kirim Pertanyaan"]) --> Q2["UI Kirim POST /api/chat/ (pertanyaan, top_k=5, gunakan_ai, riwayat)"]
    Q2 --> Q3["Ekstrak Token Bebas Stopwords (_ekstrak_token_kueri)"]
    Q3 --> Q4["Hitung Jarak L2 Kuadrat FAISS terhadap 440 Chunks"]
    Q4 --> Q5["Konversi Jarak L2 ke S_vektor = max(0, 1 - L2^2 / 2)"]
    Q5 --> Q6["Hitung S_leksikal (+1.0 di isi teks, +0.6 di header Bab/Subbab)"]
    Q6 --> Q7["Hitung S_gabungan = 0.55 x S_vektor + 0.45 x S_leksikal"]
    Q7 --> Q8["Ambil 5 Chunk Teratas sebagai Referensi Panduan"]
    Q8 --> Q9{"Mode AI Aktif (gunakan_ai)?"}
    Q9 -- "False (Retrieval Langsung)" --> Q10["Format 5 Kutipan Bab, Subbab, Hal. Buku/PDF, & Skor L2"]
    Q9 -- "True (RAG + LLM)" --> Q11["Kirim Prompt Terikat Konteks ke Ollama gemma3:4b"]
    Q11 --> Q12["LLM Susun Jawaban Terstruktur + Sitasi Bab & Halaman"]
    Q10 --> Q13["Simpan ke RIWAYAT_CHAT_LOG (maks 15 sesi) & Kirim ChatResponse"]
    Q12 --> Q13
    Q13 --> Q14["UI Render Jawaban Markdown & Kartu Rujukan Sumber PDF"]
    Q14 --> Q15(["Selesai"])
```

---

## Ringkasan Komponen per Tahap

| Tahap | Fungsi / File Utama | Input | Output |
|---|---|---|---|
| **1. Ekstraksi & Pembersihan** | `_muat_satu_pdf`, `_bersihkan_teks_halaman` (`rag_engine.py`) | `data/KTI 2026.pdf` (155 hal) | Teks bersih per halaman bebas header nomor & daftar isi |
| **2. Deteksi Struktur & Chunking** | `_deteksi_metadata_halaman`, `_pecah_teks_ke_chunks` (`rag_engine.py`) | Teks bersih per Bab | 440 *chunks* (`chunk_size=900`, `overlap=150`) + metadata Bab/Hal |
| **3. Embedding & Vector Store** | `pastikan_vector_store` (`rag_engine.py`) | 440 teks terformat | Vektor 384-D & indeks `faiss_index/` |
| **4. Hybrid Retrieval** | `cari_panduan_rag`, `_hitung_skor_leksikal` (`rag_engine.py`) | Pertanyaan pengguna | Top-5 *chunks* berdasarkan `0.55*S_vektor + 0.45*S_leksikal` |
| **5. Generasi & Penyajian** | `jawab_pertanyaan` (`rag_engine.py`), `chat_panduan_kti` (`app.py`), `tambahPesanBot` (`ui.py`) | Top-5 konteks + riwayat | Jawaban terstruktur + sitasi Bab/Halaman + kartu referensi |
