# Product

## Register

product

## Users
Mahasiswa (D3, S1, S2, dan PPG), dosen pembimbing, dan penguji karya tulis ilmiah yang membutuhkan rujukan cepat terhadap aturan, sistematika, format penulisan, dan prosedur KTI berdasarkan dokumen resmi `data/KTI 2026.pdf`, ditambah pengembang yang memantau kesehatan mesin AI (Ollama) dan indeks RAG.

## Product Purpose
Menyediakan asisten percakapan berbasis Retrieval-Augmented Generation (RAG-LLM) yang akurat dan terverifikasi berdasarkan korpus PDF resmi `data/KTI 2026.pdf` (155 halaman: Bab I–XI dan Lampiran 1–22), lengkap dengan filter cepat per Bab dan Kategori, rujukan nomor halaman buku/PDF, serta panel pemantau status server dan vektor FAISS.

## Brand Personality
Akademis, presisi, bersih, dan dapat dipercaya. Antarmuka terinspirasi dari kesederhanaan fungsional Linear dan Notion: fokus langsung pada tanya-jawab pedoman dan verifikasi sumber tanpa dekorasi berlebihan.

## Design Principles
1. **Utamakan akurasi & keterlacakan sumber**: Setiap jawaban chatbot disertai kartu referensi Bab, Subbab, dan nomor halaman buku/PDF agar pengguna dapat langsung memverifikasi aturan pada dokumen resmi.
2. **Alat menyatu dengan tugas**: Input chat, preset pertanyaan KTI populer, pencarian kata kunci isi pedoman, dan filter Bab/Kategori berada dalam satu alur kerja tanpa modal yang mengganggu.
3. **Transparansi status sistem**: Kesiapan Ollama, jumlah halaman/chunk PDF terindeks, dan status indeks FAISS tampil ringkas di sidebar.
4. **Ketahanan offline & responsif**: Bekerja mulus di jaringan lokal tanpa CDN eksternal, lengkap dengan fallback Retrieval Langsung apabila LLM sedang offline.
