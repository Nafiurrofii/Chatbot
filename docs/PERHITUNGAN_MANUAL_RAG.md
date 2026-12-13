# Perhitungan Manual Pipeline RAG-LLM Chatbot Panduan KTI 2026

Dokumen ini disusun sebagai bahan presentasi dan penjelasan matematis langkah demi langkah kepada dosen mengenai cara kerja sistem **Retrieval-Augmented Generation (RAG-LLM)** pada proyek **Chatbot Tanya-Jawab Panduan KTI 2026**.

Seluruh angka pada dokumen ini dihitung secara aktual dari dokumen korpus `data/KTI 2026.pdf`, indeks vektor `faiss_index/`, model embedding `sentence-transformers/all-MiniLM-L6-v2` (384 dimensi), dan fungsi pencarian hibrida pada `rag_engine.py`.

---

## 1. Statistik Korpus & Segmentasi Dokumen (*Chunking*)

Sumber pengetahuan berasal dari file PDF resmi `data/KTI 2026.pdf` (155 halaman PDF, 304.923 karakter teks). Setelah menyaring halaman kosong (hal. 155) dan halaman daftar isi bertitik-titik (hal. 4–6), teks dalam setiap Bab digabungkan dan dipecah menggunakan `RecursiveCharacterTextSplitter` dengan parameter:

- $\text{chunk\_size} = 900 \text{ karakter}$
- $\text{chunk\_overlap} = 150 \text{ karakter}$

Total potongan teks (*chunks*) yang terbentuk dan diindeks ke FAISS:

$$N_{\text{total}} = 440 \text{ chunks}$$

Statistik panjang rata-rata per *chunk*:
- Panjang karakter minimum / maksimum: $30$ / $899$ karakter
- Rata-rata panjang per *chunk*: $678{,}77$ karakter ($\approx 87{,}78$ kata)

Sebaran jumlah *chunk* dan persentase per Bab ($\text{Persentase} = \frac{n_{\text{bab}}}{440} \times 100\%$):

| No | Bagian / Bab | Jumlah Chunk ($n$) | Persentase |
|---:|---|---:|---:|
| 1 | Halaman Awal & Daftar Isi | 5 | $\frac{5}{440} \times 100\% = 1{,}14\%$ |
| 2 | BAB I — Ketentuan Umum | 17 | $\frac{17}{440} \times 100\% = 3{,}86\%$ |
| 3 | BAB II — Jenis-Jenis Penelitian | 29 | $\frac{29}{440} \times 100\% = 6{,}59\%$ |
| 4 | BAB III — Penelitian Kuantitatif | 81 | $\frac{81}{440} \times 100\% = 18{,}41\%$ |
| 5 | BAB IV — Penelitian Kualitatif | 38 | $\frac{38}{440} \times 100\% = 8{,}64\%$ |
| 6 | BAB V — Penelitian Tindakan Kelas (PTK) | 95 | $\frac{95}{440} \times 100\% = 21{,}59\%$ |
| 7 | BAB VI — Penelitian Pengembangan | 69 | $\frac{69}{440} \times 100\% = 15{,}68\%$ |
| 8 | BAB VII — Publikasi Karya Ilmiah | 25 | $\frac{25}{440} \times 100\% = 5{,}68\%$ |
| 9 | BAB VIII — Kebahasaan | 32 | $\frac{32}{440} \times 100\% = 7{,}27\%$ |
| 10 | BAB IX — Pencetakan dan Penjilidan | 8 | $\frac{8}{440} \times 100\% = 1{,}82\%$ |
| 11 | BAB X — Etika Penulisan Karya Ilmiah | 8 | $\frac{8}{440} \times 100\% = 1{,}82\%$ |
| 12 | BAB XI — Kelaikan Etik | 7 | $\frac{7}{440} \times 100\% = 1{,}59\%$ |
| 13 | Lampiran-Lampiran (1–22) | 26 | $\frac{26}{440} \times 100\% = 5{,}91\%$ |
| | **Total** | **440** | **100,00%** |

---

## 2. Tahap Retrieval: Perhitungan Vektor FAISS, Cosine Similarity, Skor Leksikal, & Hybrid Reranking

Sistem ini menggunakan **pencarian hibrida (Hybrid Retrieval)** pada seluruh $440$ *chunk* dengan menggabungkan dua skor:
1. **Kemiripan Semantik Vektor ($S_{\text{vektor}}$)** dari indeks FAISS (`IndexFlatL2`) dengan model embedding `all-MiniLM-L6-v2` ($D = 384$ dimensi).
2. **Skor Kecocokan Kata Kunci Leksikal ($S_{\text{leksikal}}$)** untuk menjaga akurasi istilah teknis berbahasa Indonesia.

### 2.1 Rumus Matematis yang Digunakan

1. **Jarak Euclidean Kuadrat ($L_2^2$) pada FAISS `IndexFlatL2`:**

$$d^2(q, d) = \sum_{i=1}^{384} (q_i - d_i)^2$$

2. **Hubungan dengan Cosine Similarity ($\cos\theta$):**
   Karena vektor query $q$ dan vektor dokumen $d$ dari `all-MiniLM-L6-v2` sudah ternormalisasi satuan ($\|q\|_2 = 1{,}0$ dan $\|d\|_2 = 1{,}0$), berlaku identitas:

$$d^2(q, d) = \|q\|_2^2 + \|d\|_2^2 - 2(q \cdot d) = 1 + 1 - 2\cos\theta = 2 - 2\cos\theta$$

$$\cos\theta = 1 - \frac{d^2(q, d)}{2}$$

3. **Normalisasi Skor Vektor ($S_{\text{vektor}}$):**

$$S_{\text{vektor}} = \max\left(0,\; 1 - \frac{d^2(q, d)}{2}\right)$$

4. **Skor Kecocokan Leksikal ($S_{\text{leksikal}}$):**
   Pertanyaan dibersihkan dari tanda baca dan *stopwords* bahasa Indonesia menjadi $K$ token unik ($K = |T|$). Setiap token $t \in T$ diberi bobot $+1{,}0$ jika muncul di isi teks *chunk* (`teks_isi`) dan tambahan $+0{,}6$ jika muncul di header metadata (`bab`, `subbab`, `kategori`):

$$S_{\text{leksikal}} = \frac{\sum_{t \in T} \left(1{,}0 \cdot \mathbb{I}(t \in \text{isi}) + 0{,}6 \cdot \mathbb{I}(t \in \text{header})\right)}{K}$$

5. **Skor Gabungan (*Hybrid Reranking*) pada `cari_panduan_rag()`:**

$$S_{\text{gabungan}} = 0{,}55 \cdot S_{\text{vektor}} + 0{,}45 \cdot S_{\text{leksikal}}$$

*Chunk* diurutkan dari nilai $S_{\text{gabungan}}$ terbesar ke terkecil, lalu diambil sebanyak `top_k` (default $5$) sebagai konteks LLM.

---

### 2.2 Contoh Perhitungan Numerik Aktual (Langkah demi Langkah)

Misalkan pengguna mengajukan pertanyaan:
> **Query ($q$):** *"durasi minimal ujian sidang KTI"*

**Langkah 1 — Ekstraksi Token Kueri:**
$$T = \{\text{durasi},\; \text{minimal},\; \text{ujian},\; \text{sidang},\; \text{kti}\}, \quad K = 5$$

**Langkah 2 — Vektor Embedding Query $q$ (5 komponen pertama dari 384 dimensi):**
$$q_{1..5} = [-0{,}031064,\; 0{,}153694,\; -0{,}024638,\; -0{,}037771,\; -0{,}112567], \quad \|q\|_2 = 1{,}0$$

Berikut perhitungan rinci untuk **3 kandidat teratas** di `BAB I — Ketentuan Umum`:

#### Kandidat 1: `kti_kti_2026_0016` (*BAB I | H. Ujian/sidang | Hal. Buku 4 — memuat aturan "Durasi minimal ujian adalah 60 menit"*)
- 5 komponen pertama vektor dokumen $d^{(1)}$ ($\|d^{(1)}\|_2 = 1{,}0$):

$$d^{(1)}_{1..5} = [0{,}000551,\; 0{,}000001,\; 0{,}000261,\; -0{,}017973,\; -0{,}090102]$$

- Selisih kuadrat 5 dimensi pertama $(q_i - d_i^{(1)})^2$:
  - Dimensi 1: $(-0{,}031064 - 0{,}000551)^2 = (-0{,}031615)^2 = 0{,}001000$
  - Dimensi 2: $(0{,}153694 - 0{,}000001)^2 = (0{,}153693)^2 = 0{,}023622$
  - Dimensi 3: $(-0{,}024638 - 0{,}000261)^2 = (-0{,}024899)^2 = 0{,}000620$
  - Dimensi 4: $(-0{,}037771 - (-0{,}017973))^2 = (-0{,}019798)^2 = 0{,}000392$
  - Dimensi 5: $(-0{,}112567 - (-0{,}090102))^2 = (-0{,}022465)^2 = 0{,}000505$
- Total penjumlahan seluruh 384 dimensi (identik dengan hasil FAISS `IndexFlatL2`):

$$d^2(q, d^{(1)}) = \sum_{i=1}^{384} (q_i - d_i^{(1)})^2 = 1{,}410788$$

- Bukti hubungan Cosine Similarity ($\cos\theta_1 = q \cdot d^{(1)} = 0{,}294606$):

$$S_{\text{vektor}}^{(1)} = 1 - \frac{1{,}410788}{2} = 1 - 0{,}705394 = 0{,}294606$$

- Perhitungan Skor Leksikal:
  - Token cocok di isi teks (`tok_isi`): `['durasi', 'minimal', 'ujian', 'sidang', 'kti']` $\rightarrow 5 \times 1{,}0 = 5{,}0$
  - Token cocok di header `BAB I — Ketentuan Umum | H. Ujian/sidang` (`tok_hdr`): `['ujian', 'sidang']` $\rightarrow 2 \times 0{,}6 = 1{,}2$

$$S_{\text{leksikal}}^{(1)} = \frac{5{,}0 + 1{,}2}{5} = \frac{6{,}2}{5} = 1{,}240000$$

- **Skor Gabungan Kandidat 1:**

$$S_{\text{gabungan}}^{(1)} = 0{,}55(0{,}294606) + 0{,}45(1{,}240000) = 0{,}162033 + 0{,}558000 = \mathbf{0{,}720033}$$

---

#### Kandidat 2: `kti_kti_2026_0015` (*BAB I | H. Ujian/sidang | Hal. Buku 4 — Prosedur Ujian/Sidang*)
- 5 komponen pertama $d^{(2)}_{1..5} = [0{,}005794,\; 0{,}033709,\; -0{,}025413,\; -0{,}062866,\; -0{,}096070]$
- Total jarak FAISS 384-D: $d^2(q, d^{(2)}) = 1{,}044836$ ($\cos\theta_2 = 0{,}477582$)

$$S_{\text{vektor}}^{(2)} = 1 - \frac{1{,}044836}{2} = 0{,}477582$$

- Skor Leksikal:
  - `tok_isi`: `['ujian', 'sidang', 'kti']` ($3 \times 1{,}0 = 3{,}0$)
  - `tok_hdr`: `['ujian', 'sidang']` ($2 \times 0{,}6 = 1{,}2$)

$$S_{\text{leksikal}}^{(2)} = \frac{3{,}0 + 1{,}2}{5} = \frac{4{,}2}{5} = 0{,}840000$$

- **Skor Gabungan Kandidat 2:**

$$S_{\text{gabungan}}^{(2)} = 0{,}55(0{,}477582) + 0{,}45(0{,}840000) = 0{,}262670 + 0{,}378000 = \mathbf{0{,}640670}$$

---

#### Kandidat 3: `kti_kti_2026_0017` (*BAB I | I. PENILAIAN | Hal. Buku 5 — Aspek Penilaian Ujian*)
- 5 komponen pertama $d^{(3)}_{1..5} = [-0{,}017640,\; 0{,}044399,\; -0{,}016159,\; -0{,}000043,\; -0{,}060677]$
- Total jarak FAISS 384-D: $d^2(q, d^{(3)}) = 1{,}059541$ ($\cos\theta_3 = 0{,}470229$)

$$S_{\text{vektor}}^{(3)} = 1 - \frac{1{,}059541}{2} = 0{,}470230$$

- Skor Leksikal:
  - `tok_isi`: `['ujian', 'sidang', 'kti']` ($3 \times 1{,}0 = 3{,}0$)
  - `tok_hdr`: tidak ada ($0$)

$$S_{\text{leksikal}}^{(3)} = \frac{3{,}0}{5} = 0{,}600000$$

- **Skor Gabungan Kandidat 3:**

$$S_{\text{gabungan}}^{(3)} = 0{,}55(0{,}470230) + 0{,}45(0{,}600000) = 0{,}258626 + 0{,}270000 = \mathbf{0{,}528626}$$

---

### 2.3 Perbandingan Hasil & Mengapa Metode Hibrida Penting

| Peringkat | ID Chunk | Bab & Hal. | $d^2(q, d)$ | $S_{\text{vektor}}$ | $S_{\text{leksikal}}$ | $S_{\text{gabungan}}$ |
|---:|---|---|---:|---:|---:|---:|
| **1** | `kti_kti_2026_0016` | BAB I, Hal. 4 | $1{,}410788$ | $0{,}294606$ | $1{,}240000$ | **$0{,}720033$** |
| **2** | `kti_kti_2026_0015` | BAB I, Hal. 4 | $1{,}044836$ | $0{,}477582$ | $0{,}840000$ | **$0{,}640670$** |
| **3** | `kti_kti_2026_0017` | BAB I, Hal. 5 | $1{,}059541$ | $0{,}470230$ | $0{,}600000$ | **$0{,}528626$** |

**Penjelasan ke Dosen:**
Jika hanya memakai jarak vektor murni ($L_2^2$) dari model `all-MiniLM-L6-v2` (yang dilatih dominan bahasa Inggris), `kti_kti_2026_0015` ($d^2 = 1{,}0448$) dan `kti_kti_2026_0017` ($d^2 = 1{,}0595$) memiliki jarak vektor lebih kecil daripada `kti_kti_2026_0016` ($d^2 = 1{,}4108$) padahal jawaban tepat *"Durasi minimal ujian adalah 60 menit"* ada di `kti_kti_2026_0016`. Dengan **Hybrid Reranking** ($0{,}55\,S_{\text{vektor}} + 0{,}45\,S_{\text{leksikal}}$), `kti_kti_2026_0016` naik menjadi **peringkat #1** ($0{,}720033$) sehingga LLM langsung menemukan aturan durasi 60 menit secara akurat.

---

## 3. Perhitungan Manual Evaluasi Retrieval (6 Kueri FAQ)

Pengujian dilakukan terhadap **6 pertanyaan FAQ** pada antarmuka chatbot dengan `top_k = 5`. Untuk kueri Q4 (*perbedaan sistematika kualitatif, PTK, dan pengembangan*), target evaluasinya dapat berupa salah satu Bab metodologi terkait (`BAB II`, `BAB IV`, `BAB V`, atau `BAB VI`), dan pada top-5 ditemukan `BAB IV — Penelitian Kualitatif` (peringkat 2) serta `BAB VI — Penelitian Pengembangan` (peringkat 4).

Berikut hasil pengukuran aktual (`cari_panduan_rag(q, top_k=5)`):

| No | Pertanyaan Uji (FAQ) | Bab Target | Rank ($r_i$) | Hit@1 | Hit@3 | Hit@5 | Reciprocal Rank ($1/r_i$) | Latensi (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Syarat & jumlah pertemuan bimbingan KTI | BAB I (Hal. 3–4) | 1 | 1 | 1 | 1 | $1/1 = 1{,}0000$ | $19{,}33$ |
| 2 | Syarat & durasi minimal ujian/sidang KTI | BAB I (Hal. 4) | 1 | 1 | 1 | 1 | $1/1 = 1{,}0000$ | $21{,}08$ |
| 3 | Sistematika proposal penelitian kuantitatif | BAB III (Hal. 15) | 1 | 1 | 1 | 1 | $1/1 = 1{,}0000$ | $18{,}32$ |
| 4 | Perbedaan sistematika kualitatif, PTK, & pengembangan | BAB IV / VI (Hal. 36) | 2 | 0 | 1 | 1 | $1/2 = 0{,}5000$ | $19{,}14$ |
| 5 | Aturan cetak, kertas, margin, & sampul KTI | BAB IX (Hal. 113) | 1 | 1 | 1 | 1 | $1/1 = 1{,}0000$ | $20{,}47$ |
| 6 | Publikasi ilmiah & pengajuan *ethical clearance* | BAB VII / XI (Hal. 96, 118) | 1 | 1 | 1 | 1 | $1/1 = 1{,}0000$ | $18{,}54$ |
| | **Jumlah / Rata-rata** | | | **5 / 6** | **6 / 6** | **6 / 6** | **5,5000 / 6** | **19,48 ms** |

### Perhitungan Metrik Evaluasi Retrieval

1. **Hit@1 (Ketepatan Peringkat Pertama):**

$$\text{Hit@1} = \frac{1 + 1 + 1 + 0 + 1 + 1}{6} = \frac{5}{6} = 0{,}8333 \text{ (atau } 83{,}33\%\text{)}$$

2. **Hit@3 dan Hit@5:**

$$\text{Hit@3} = \frac{6}{6} = 1{,}0000 \text{ (} 100\%\text{)}, \qquad \text{Hit@5} = \frac{6}{6} = 1{,}0000 \text{ (} 100\%\text{)}$$

3. **Mean Reciprocal Rank (MRR):**

$$\text{MRR} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{r_i} = \frac{1{,}0000 + 1{,}0000 + 1{,}0000 + 0{,}5000 + 1{,}0000 + 1{,}0000}{6} = \frac{5{,}5000}{6} = 0{,}9167$$

4. **Rata-rata Latensi Retrieval ($\bar{L}$):**

$$\bar{L} = \frac{19{,}33 + 21{,}08 + 18{,}32 + 19{,}14 + 20{,}47 + 18{,}54}{6} = \frac{116{,}88}{6} = 19{,}48 \text{ ms}$$

---

## 4. Tahap Generasi (*Augmented Prompt* & LLM Ollama `gemma3:4b`)

Setelah `top_k = 5` *chunk* terbaik diperoleh:
1. Kelima *chunk* disusun menjadi blok `KONTEKS PEDOMAN KTI` beserta label `[Sumber i — Bab | Subbab | Hal. Buku X (PDF hal. Y)]`.
2. Sistem menyertakan `system_prompt` terikat konteks (*grounded prompt*) yang mewajibkan LLM:
   - Menjawab hanya berdasarkan teks konteks pedoman yang diambil.
   - Menyertakan sitasi Bab dan Nomor Halaman.
   - Menolak mengarang aturan apabila informasi tidak ada pada konteks.
3. Parameter generasi yang digunakan pada Ollama (`gemma3:4b`):
   - $\text{temperature} = 0{,}2$ (rendah agar jawaban konsisten, faktual, dan minim variasi kreatif/halusinasi).
   - $\text{max\_tokens} = 700$.
   - $\text{riwayat} = 4$ giliran pesan terakhir (2 pasangan tanya-jawab) untuk menjaga konteks percakapan lanjutan.
4. Dari pengujian ujung-ke-ujung (*end-to-end*) pada endpoint `POST /api/chat/` untuk kueri *"Berapa durasi minimal ujian sidang KTI dan aspek apa saja yang dinilai?"*, seluruh proses retrieval + generasi LLM `gemma3:4b` selesai dalam **$26{,}124$ detik** dan menghasilkan jawaban faktual *"60 menit"* dengan rujukan tepat ke **BAB I, Hal. 4–5**.
