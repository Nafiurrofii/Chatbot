"""
=============================================================================
MESIN RAG CHATBOT TANYA-JAWAB PANDUAN KTI (rag_engine.py)
=============================================================================
Modul inti Retrieval-Augmented Generation (RAG) yang bertugas untuk:
1. Membaca dokumen PDF panduan KTI dari folder `data/` (utama: `KTI 2026.pdf`).
2. Membersihkan teks per halaman, mendeteksi Bab/Subbab/Halaman, dan memecah
   dokumen menjadi potongan teks (chunking).
3. Membangun, menyimpan, dan memuat indeks vektor FAISS di `faiss_index/`.
4. Melakukan pencarian hibrida (semantik FAISS + skor leksikal + filter metadata).
5. Menghasilkan jawaban terstruktur melalui LLM lokal (Ollama) atau OpenAI,
   serta menyediakan mode Retrieval Langsung tanpa LLM.
=============================================================================
"""

from datetime import datetime
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import pymupdf  # PyMuPDF untuk ekstraksi teks PDF per halaman
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
import pandas as pd

# ── Muat Variabel Lingkungan (.env) ───────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent
ENV_PATH = ROOT_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

# ── Konfigurasi Provider, Model, Path, & Chunking ─────────────────────────────
AI_PROVIDER = os.getenv("AI_PROVIDER", "ollama").lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)

DATA_DIR = ROOT_DIR / "data"
FAISS_INDEX_DIR = str(ROOT_DIR / "faiss_index")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

# Peta rentang halaman PDF akurat untuk buku "KTI 2026.pdf" (155 halaman)
# Format tuple: (halaman_pdf_awal, halaman_pdf_akhir, nama_bab, kategori)
KTI_2026_PAGE_MAP: List[Tuple[int, int, str, str]] = [
    (1, 6, "Halaman Awal & Daftar Isi", "Informasi Umum"),
    (7, 13, "BAB I — Ketentuan Umum", "Ketentuan Umum"),
    (14, 20, "BAB II — Jenis-Jenis Penelitian", "Jenis Penelitian"),
    (21, 41, "BAB III — Penelitian Kuantitatif", "Penelitian Kuantitatif"),
    (42, 52, "BAB IV — Penelitian Kualitatif", "Penelitian Kualitatif"),
    (53, 79, "BAB V — Penelitian Tindakan Kelas (PTK)", "Penelitian Tindakan Kelas"),
    (80, 97, "BAB VI — Penelitian Pengembangan", "Penelitian Pengembangan"),
    (98, 108, "BAB VII — Publikasi Karya Ilmiah", "Publikasi Ilmiah"),
    (109, 118, "BAB VIII — Kebahasaan", "Kebahasaan"),
    (119, 120, "BAB IX — Pencetakan dan Penjilidan", "Pencetakan & Penjilidan"),
    (121, 122, "BAB X — Etika Penulisan Karya Ilmiah", "Etika & Kelaikan Etik"),
    (123, 127, "BAB XI — Kelaikan Etik", "Etika & Kelaikan Etik"),
    (128, 155, "Lampiran-Lampiran (1–22)", "Lampiran & Template"),
]

# Urutan baku tampilan Bab pada dropdown filter antarmuka
BAB_ORDER: Dict[str, int] = {
    bab: idx for idx, (_, _, bab, _) in enumerate(KTI_2026_PAGE_MAP, start=1)
}

# Stopwords bahasa Indonesia ringan agar skor leksikal fokus ke kata kunci bermakna
STOPWORDS_ID = {
    "yang", "dan", "atau", "di", "ke", "dari", "pada", "untuk", "dengan",
    "dalam", "adalah", "itu", "ini", "apa", "bagaimana", "berapa", "kapan",
    "siapa", "mengapa", "apakah", "sebutkan", "jelaskan", "buat", "bagi",
    "oleh", "serta", "jika", "bila", "agar", "saat", "tentang", "antara",
}

# ── Cache & Sinkronisasi Global ───────────────────────────────────────────────
_ai_client: Optional[OpenAI] = None
_rag_lock = threading.Lock()
_embedding_model = None
_vector_store = None
_cached_df_chunks: Optional[pd.DataFrame] = None
_cached_data_signature: Optional[str] = None
_vector_backend_mode = "belum_dimuat"
_vector_error: Optional[str] = None


def get_ai_client() -> OpenAI:
    """
    Mengembalikan instance OpenAI-compatible client untuk Ollama lokal atau OpenAI cloud.
    Client di-cache pada variabel global `_ai_client` agar koneksi dapat digunakan ulang.
    """
    global _ai_client
    if _ai_client is None:
        if AI_PROVIDER == "ollama":
            _ai_client = OpenAI(
                base_url=OLLAMA_BASE_URL,
                api_key="ollama",
                timeout=120.0,
                max_retries=0,
            )
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY belum diset. Tambahkan ke .env atau gunakan AI_PROVIDER=ollama."
                )
            _ai_client = OpenAI(api_key=api_key, timeout=120.0)
    return _ai_client


def urutkan_bab(list_bab: List[str]) -> List[str]:
    """
    Mengurutkan daftar nama Bab sesuai urutan resmi pada buku Pedoman KTI 2026.
    Bab yang tidak ada dalam peta standar akan ditempatkan di bagian akhir secara alfabetis.
    """
    return sorted(list_bab, key=lambda b: (BAB_ORDER.get(b, 999), b))


def _hitung_signature_data(pdf_files: List[Path]) -> str:
    """
    Menghasilkan string tanda tangan (signature) dari daftar file PDF di folder `data/`
    berdasarkan nama file, ukuran byte, dan waktu modifikasi terakhir (mtime).
    Digunakan untuk mendeteksi perubahan dokumen sumber secara cepat.
    """
    bagian = []
    for path in sorted(pdf_files):
        stat = path.stat()
        bagian.append(f"{path.name}:{stat.st_size}:{stat.st_mtime}")
    return "|".join(bagian)


def _bersihkan_teks_halaman(teks_mentah: str) -> Tuple[str, Optional[str]]:
    """
    Membersihkan teks mentah hasil ekstraksi satu halaman PDF dan mengekstrak nomor
    halaman buku (Romawi atau Arab) jika muncul sebagai baris angka terisolasi di awal halaman.

    Returns:
        Tuple[str, Optional[str]]: (teks_bersih, nomor_halaman_buku_jika_terdeteksi)
    """
    baris_asli = [b.rstrip() for b in teks_mentah.splitlines()]
    halaman_buku: Optional[str] = None

    # Cek 4 baris pertama apakah terdapat nomor halaman buku berdiri sendiri (mis. '15' atau 'iv')
    baris_tersaring: List[str] = []
    nomor_terdeteksi = False
    for idx, baris in enumerate(baris_asli):
        strip_baris = baris.strip()
        if (
            not nomor_terdeteksi
            and idx < 5
            and strip_baris
            and re.match(r"^(\d{1,3}|[ivx]{1,5})$", strip_baris, re.I)
        ):
            halaman_buku = strip_baris
            nomor_terdeteksi = True
            continue
        baris_tersaring.append(strip_baris)

    # Gabungkan baris lalu rapikan spasi ganda dan jeda baris yang berlebihan
    teks = "\n".join(baris_tersaring)
    teks = re.sub(r"[ \t]+", " ", teks)
    teks = re.sub(r"\n{3,}", "\n\n", teks)
    return teks.strip(), halaman_buku


def _deteksi_subbab(teks_bersih: str, subbab_sebelumnya: str) -> str:
    """
    Mendeteksi judul subbab atau judul lampiran terbaru dari teks halaman PDF.
    Jika halaman ini tidak memulai subbab baru, subbab dari halaman sebelumnya dipertahankan.
    """
    for baris in teks_bersih.splitlines():
        kandidat = baris.strip()
        if not kandidat or len(kandidat) > 110:
            continue

        # Pola judul Lampiran, misalnya "Lampiran 22. Rubrik Penilaian Ujian/Sidang"
        if re.match(r"^Lampiran\s+\d+\.", kandidat, re.I):
            return kandidat

        # Pola subbab utama buku pedoman, misalnya "A. Pengertian KTI" atau "I. PENILAIAN"
        if re.match(r"^[A-Z]\.\s+[A-Za-z]", kandidat) and not kandidat.endswith("."):
            return kandidat

        # Pola judul awal bagian penting seperti PRAKATA, DAFTAR ISI, TIM PENYUSUN
        if re.match(r"^(TIM PENYUSUN|PRAKATA|DAFTAR ISI|DAFTAR LAMPIRAN)\b", kandidat, re.I):
            return kandidat

    return subbab_sebelumnya


def _deteksi_metadata_halaman(
    nama_file: str,
    halaman_pdf: int,
    teks_bersih: str,
    state_bab: Dict[str, str],
) -> Tuple[str, str, str]:
    """
    Menentukan metadata `bab`, `kategori`, dan `subbab` untuk sebuah halaman PDF.
    Untuk `KTI 2026.pdf`, digunakan peta rentang halaman resmi agar sub-contoh
    'BAB I PENDAHULUAN' di dalam Bab III–VI tidak tertukar dengan BAB I buku pedoman.
    """
    bab = state_bab.get("bab", "Bagian Umum")
    kategori = state_bab.get("kategori", "Panduan KTI")

    if "kti 2026" in nama_file.lower():
        for h_awal, h_akhir, nama_bab, nama_kat in KTI_2026_PAGE_MAP:
            if h_awal <= halaman_pdf <= h_akhir:
                bab = nama_bab
                kategori = nama_kat
                break
    else:
        # Fallback deteksi otomatis untuk dokumen PDF tambahan selain KTI 2026.pdf
        m_bab = re.search(r"(BAB\s+[IVXLCDM]+[^\n]*)", teks_bersih, re.I)
        if m_bab:
            bab = re.sub(r"\s+", " ", m_bab.group(1)).strip()[:80]
            kategori = "Dokumen Tambahan"

    # Reset subbab saat berpindah ke Bab yang berbeda
    if bab != state_bab.get("bab"):
        state_bab["subbab"] = bab

    subbab = _deteksi_subbab(teks_bersih, state_bab.get("subbab", bab))
    state_bab["bab"] = bab
    state_bab["kategori"] = kategori
    state_bab["subbab"] = subbab
    return bab, kategori, subbab


def _adalah_halaman_daftar_isi(teks_bersih: str) -> bool:
    """
    Mendeteksi apakah suatu halaman didominasi baris daftar isi bertitik-titik
    (misalnya 'A. Pengertian KTI ........ 1') agar tidak mendominasi hasil retrieval.
    """
    baris = [b.strip() for b in teks_bersih.splitlines() if b.strip()]
    if not baris:
        return False
    jumlah_titik = sum(1 for b in baris if "...." in b)
    return jumlah_titik >= max(3, len(baris) // 3)


def _pecah_teks_ke_chunks(
    teks_bersih: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Tuple[str, int]]:
    """
    Memecah teks bersih menjadi potongan (chunks) berukuran terkendali beserta posisi
    indeks karakter awalnya (`start_index`) agar dapat dipetakan ke halaman PDF asal.
    """
    if not teks_bersih:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        add_start_index=True,
    )
    docs = splitter.create_documents([teks_bersih])
    return [
        (d.page_content.strip(), int(d.metadata.get("start_index", 0)))
        for d in docs
        if len(d.page_content.strip()) >= 30
    ]


def _cari_info_halaman_dari_offset(
    offset_karakter: int,
    page_spans: List[Tuple[int, int, int, str, str]],
) -> Tuple[int, str, str]:
    """
    Memetakan offset karakter awal sebuah chunk ke metadata halaman PDF, nomor halaman
    buku, dan subbab dari daftar `page_spans` pada Bab terkait.
    """
    for start, end, hal_pdf, hal_buku, subbab in page_spans:
        if start <= offset_karakter <= end:
            return hal_pdf, hal_buku, subbab
    _, _, hal_pdf, hal_buku, subbab = page_spans[-1]
    return hal_pdf, hal_buku, subbab


def _muat_satu_pdf(
    pdf_path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Mengekstrak seluruh halaman dari satu file PDF, membersihkan teks, mengelompokkan
    halaman berurutan dalam Bab yang sama agar aturan lintas-halaman tidak terputus,
    lalu memecahnya menjadi chunks dengan metadata Bab/Subbab/Halaman yang presisi.
    """
    chunks_keluar: List[Dict[str, Any]] = []
    state_bab = {
        "bab": "Halaman Awal & Daftar Isi",
        "kategori": "Informasi Umum",
        "subbab": "Halaman Awal",
    }

    # Kelompokkan halaman berurutan yang berada pada Bab yang sama
    grup_bab: List[Dict[str, Any]] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for idx_hal, halaman in enumerate(doc, start=1):
            teks_mentah = halaman.get_text("text") or ""
            teks_bersih, halaman_buku = _bersihkan_teks_halaman(teks_mentah)

            bab, kategori, subbab = _deteksi_metadata_halaman(
                pdf_path.name, idx_hal, teks_bersih, state_bab
            )

            # Lewati halaman kosong/sampul atau halaman daftar isi bertitik-titik
            if len(teks_bersih) < 25 or _adalah_halaman_daftar_isi(teks_bersih):
                continue

            if not halaman_buku:
                halaman_buku = str(idx_hal - 6) if idx_hal >= 7 else f"hal-{idx_hal}"

            if not grup_bab or grup_bab[-1]["bab"] != bab:
                grup_bab.append({
                    "bab": bab,
                    "kategori": kategori,
                    "halaman_list": [],
                })
            grup_bab[-1]["halaman_list"].append(
                (idx_hal, str(halaman_buku), subbab, teks_bersih)
            )

    nomor_urut = 0
    for grup in grup_bab:
        bab = grup["bab"]
        kategori = grup["kategori"]
        teks_gabungan = ""
        page_spans: List[Tuple[int, int, int, str, str]] = []

        # Gabungkan teks antar-halaman dalam satu Bab sambil mencatat rentang offset halaman
        for hal_pdf, hal_buku, subbab, teks_hal in grup["halaman_list"]:
            start_off = len(teks_gabungan)
            if teks_gabungan:
                teks_gabungan += "\n\n"
                start_off = len(teks_gabungan)
            teks_gabungan += teks_hal
            end_off = len(teks_gabungan)
            page_spans.append((start_off, end_off, hal_pdf, hal_buku, subbab))

        potongan_list = _pecah_teks_ke_chunks(teks_gabungan, chunk_size, chunk_overlap)
        for idx_potongan, (isi_chunk, start_idx) in enumerate(potongan_list, start=1):
            nomor_urut += 1
            hal_pdf, hal_buku, subbab = _cari_info_halaman_dari_offset(start_idx, page_spans)
            cuplikan_judul = isi_chunk.splitlines()[0].strip()[:90]
            chunks_keluar.append({
                "id": f"kti_{pdf_path.stem.lower().replace(' ', '_')}_{nomor_urut:04d}",
                "no": nomor_urut,
                "sumber_file": pdf_path.name,
                "bab": bab,
                "subbab": subbab,
                "kategori": kategori,
                "halaman_pdf": hal_pdf,
                "halaman_buku": hal_buku,
                "bagian_ke": idx_potongan,
                "judul_ringkas": cuplikan_judul,
                "teks": isi_chunk,
            })

    return chunks_keluar


def muat_dokumen_data(force_reload: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    """
    Memindai seluruh file `.pdf` di folder `data/`, mengekstrak seluruh chunk teks beserta
    metadatanya, dan menyimpan hasilnya di cache memori agar tidak dibaca berulang kali.

    Returns:
        Tuple[pd.DataFrame, List[str]]: (DataFrame berisi seluruh chunk, daftar nama file PDF)
    """
    global _cached_df_chunks, _cached_data_signature

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Folder data tidak ditemukan di: {DATA_DIR}")

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"Tidak ada file PDF di folder: {DATA_DIR}")

    signature_sekarang = _hitung_signature_data(pdf_files)
    if (
        not force_reload
        and _cached_df_chunks is not None
        and _cached_data_signature == signature_sekarang
    ):
        return _cached_df_chunks, [p.name for p in pdf_files]

    semua_chunks: List[Dict[str, Any]] = []
    for pdf_path in pdf_files:
        semua_chunks.extend(_muat_satu_pdf(pdf_path))

    # Beri penomoran ulang secara global jika terdapat lebih dari satu PDF di folder data/
    for i, item in enumerate(semua_chunks, start=1):
        item["no"] = i

    df_chunks = pd.DataFrame(semua_chunks)
    _cached_df_chunks = df_chunks
    _cached_data_signature = signature_sekarang
    return df_chunks, [p.name for p in pdf_files]


def _format_dokumen_teks(meta: Dict[str, Any]) -> str:
    """
    Menyusun teks representasi dokumen yang kaya konteks (Bab, Subbab, Kategori, Halaman,
    dan Isi Pedoman) untuk disimpan dan diindeks ke dalam vector store FAISS.
    """
    return (
        f"Sumber: {meta.get('sumber_file', 'KTI 2026.pdf')} | "
        f"Bab: {meta.get('bab', '-')} | "
        f"Subbab: {meta.get('subbab', '-')} | "
        f"Kategori: {meta.get('kategori', '-')} | "
        f"Halaman Buku: {meta.get('halaman_buku', '-')} (PDF hal. {meta.get('halaman_pdf', '-')})\n"
        f"Isi Pedoman:\n{meta.get('teks', '')}"
    )


def meta_to_referensi_dict(
    meta: Dict[str, Any], skor_jarak: Optional[float] = None
) -> Dict[str, Any]:
    """
    Menormalisasi metadata chunk menjadi dictionary standar `ReferensiPanduan`
    yang siap dikembalikan oleh endpoint FastAPI dan dirender pada UI web.
    """
    teks_lengkap = str(meta.get("teks", ""))
    cuplikan = teks_lengkap[:260].replace("\n", " ").strip()
    if len(teks_lengkap) > 260:
        cuplikan += "..."

    return {
        "id": str(meta.get("id", "-")),
        "no": int(meta.get("no", 0)),
        "sumber_file": str(meta.get("sumber_file", "KTI 2026.pdf")),
        "bab": str(meta.get("bab", "-")),
        "subbab": str(meta.get("subbab", "-")),
        "kategori": str(meta.get("kategori", "-")),
        "halaman_pdf": int(meta.get("halaman_pdf", 0)),
        "halaman_buku": str(meta.get("halaman_buku", "-")),
        "judul_ringkas": str(meta.get("judul_ringkas", "-")),
        "cuplikan": cuplikan,
        "teks": teks_lengkap,
        "skor_jarak": round(float(skor_jarak), 4) if skor_jarak is not None else None,
    }


def pastikan_vector_store(
    force_rebuild: bool = False,
) -> Tuple[Optional[Any], pd.DataFrame, List[str]]:
    """
    Memastikan indeks vektor FAISS pada `faiss_index/` sinkron dengan dokumen PDF di `data/`.
    Jika indeks di disk cocok dengan signature data, model embedding, dan ukuran chunk,
    indeks dimuat langsung dari disk. Jika tidak cocok, indeks dibangun ulang dan disimpan.
    """
    global _embedding_model, _vector_store, _vector_backend_mode, _vector_error

    with _rag_lock:
        prev_sig = _cached_data_signature
        df_chunks, daftar_file = muat_dokumen_data(force_reload=force_rebuild)
        data_berubah = force_rebuild or (_cached_data_signature != prev_sig) or (_vector_store is None)
        all_metas = df_chunks.to_dict(orient="records") if not df_chunks.empty else []

        if data_berubah and all_metas:
            try:
                from langchain_community.vectorstores import FAISS
                from langchain_core.documents import Document

                try:
                    from langchain_huggingface import HuggingFaceEmbeddings
                except ImportError:
                    from langchain_community.embeddings import HuggingFaceEmbeddings

                # Muat model embedding dari cache lokal lebih dulu agar tidak tergantung internet
                if _embedding_model is None:
                    try:
                        _embedding_model = HuggingFaceEmbeddings(
                            model_name=EMBEDDING_MODEL_NAME,
                            model_kwargs={"local_files_only": True},
                        )
                    except Exception:
                        _embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

                manifest_path = Path(FAISS_INDEX_DIR) / "index_meta.json"
                index_file_path = Path(FAISS_INDEX_DIR) / "index.faiss"
                loaded_from_disk = False

                if not force_rebuild and manifest_path.exists() and index_file_path.exists():
                    try:
                        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                        if (
                            manifest.get("data_signature") == _cached_data_signature
                            and manifest.get("embedding_model") == EMBEDDING_MODEL_NAME
                            and manifest.get("total_dokumen") == len(all_metas)
                            and manifest.get("chunk_size") == CHUNK_SIZE
                            and manifest.get("chunk_overlap") == CHUNK_OVERLAP
                        ):
                            _vector_store = FAISS.load_local(
                                FAISS_INDEX_DIR,
                                _embedding_model,
                                allow_dangerous_deserialization=True,
                            )
                            _vector_backend_mode = "faiss_aktif (disk)"
                            _vector_error = None
                            loaded_from_disk = True
                    except Exception:
                        loaded_from_disk = False

                if not loaded_from_disk:
                    docs = [
                        Document(page_content=_format_dokumen_teks(m), metadata=m)
                        for m in all_metas
                    ]
                    _vector_store = FAISS.from_documents(docs, _embedding_model)
                    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
                    _vector_store.save_local(FAISS_INDEX_DIR)
                    manifest_path.write_text(
                        json.dumps(
                            {
                                "dataset_files": daftar_file,
                                "data_signature": _cached_data_signature,
                                "embedding_model": EMBEDDING_MODEL_NAME,
                                "chunk_size": CHUNK_SIZE,
                                "chunk_overlap": CHUNK_OVERLAP,
                                "total_dokumen": len(all_metas),
                                "saved_at": datetime.now().isoformat(),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    _vector_backend_mode = "faiss_aktif (disk)"
                    _vector_error = None
            except Exception as exc:
                _vector_store = None
                _vector_backend_mode = "keyword_fallback"
                _vector_error = str(exc)

        return _vector_store, df_chunks, daftar_file


def lolos_filter(
    meta: Dict[str, Any],
    filter_bab: Optional[str],
    filter_kategori: Optional[str],
) -> bool:
    """
    Memeriksa apakah metadata sebuah chunk memenuhi filter `Bab` dan `Kategori`
    yang dipilih pengguna di antarmuka web maupun request API.
    """
    if filter_bab and filter_bab.strip():
        bab_target = filter_bab.strip().lower()
        bab_val = str(meta.get("bab", "")).lower()
        if bab_target not in bab_val:
            return False

    if filter_kategori and filter_kategori.strip():
        kat_target = filter_kategori.strip().lower()
        kat_val = str(meta.get("kategori", "")).lower()
        if kat_target not in kat_val:
            return False

    return True


def _ekstrak_token_kueri(pertanyaan: str) -> List[str]:
    """
    Mengekstrak kata kunci bermakna dari pertanyaan pengguna (huruf kecil, panjang > 2,
    bebas tanda baca dan stopwords umum) untuk keperluan hybrid reranking & fallback.
    """
    kata_bersih = re.findall(r"[a-z0-9]+", pertanyaan.lower())
    return [k for k in kata_bersih if len(k) > 2 and k not in STOPWORDS_ID]


def _hitung_skor_leksikal(tokens: List[str], meta: Dict[str, Any]) -> float:
    """
    Menghitung skor kecocokan kata kunci antara token pertanyaan dan metadata chunk
    (memberi bobot ekstra jika kata kunci cocok pada nama Bab/Subbab/Kategori).
    Digunakan untuk memperkuat peringkat semantik FAISS pada istilah teknis bahasa Indonesia.
    """
    if not tokens:
        return 0.0

    teks_isi = str(meta.get("teks", "")).lower()
    teks_header = (
        f"{meta.get('bab', '')} {meta.get('subbab', '')} {meta.get('kategori', '')}"
    ).lower()

    skor = 0.0
    for tok in tokens:
        if tok in teks_isi:
            skor += 1.0
        if tok in teks_header:
            skor += 0.6
    return skor / max(len(tokens), 1)


def cari_panduan_rag(
    pertanyaan: str,
    top_k: int = 5,
    filter_bab: Optional[str] = None,
    filter_kategori: Optional[str] = None,
) -> List[Tuple[str, Dict[str, Any], Optional[float]]]:
    """
    Mengambil `top_k` potongan pedoman KTI yang paling relevan terhadap pertanyaan.
    Menggunakan pencarian vektor FAISS (dengan hybrid reranking kata kunci ringan)
    serta fallback pencarian leksikal apabila indeks FAISS tidak tersedia.
    """
    vector_store, df_chunks, _ = pastikan_vector_store()
    total_docs = len(df_chunks)
    if total_docs == 0:
        return []

    tokens = _ekstrak_token_kueri(pertanyaan)
    ada_filter = (
        bool(filter_bab and filter_bab.strip())
        or bool(filter_kategori and filter_kategori.strip())
    )

    if vector_store is not None:
        # Evaluasi seluruh korpus (~440 chunk memakan <5 ms di FAISS) agar hybrid reranking
        # tidak melewatkan padanan istilah bahasa Indonesia di luar top-60 vektor awal
        kandidat_n = total_docs
        hasil_raw = vector_store.similarity_search_with_score(pertanyaan, k=kandidat_n)

        kandidat_skor: List[Tuple[float, str, Dict[str, Any], float]] = []
        for doc, jarak_l2 in hasil_raw:
            if not lolos_filter(doc.metadata, filter_bab, filter_kategori):
                continue
            # Jarak L2 ternormalisasi berada di [0..2]; konversi ke kemiripan [0..1]
            sim_vektor = max(0.0, 1.0 - (float(jarak_l2) / 2.0))
            sim_leksikal = _hitung_skor_leksikal(tokens, doc.metadata)
            skor_gabungan = (0.55 * sim_vektor) + (0.45 * sim_leksikal)
            kandidat_skor.append((skor_gabungan, doc.page_content, doc.metadata, float(jarak_l2)))

        # Urutkan dari skor gabungan tertinggi ke terendah
        kandidat_skor.sort(key=lambda item: item[0], reverse=True)
        return [(teks, meta, jarak) for _, teks, meta, jarak in kandidat_skor[:top_k]]

    # Mode Fallback Leksikal jika FAISS gagal dimuat
    scored_rows: List[Tuple[float, str, Dict[str, Any]]] = []
    for meta in df_chunks.to_dict(orient="records"):
        if not lolos_filter(meta, filter_bab, filter_kategori):
            continue
        skor_leks = _hitung_skor_leksikal(tokens, meta)
        if skor_leks > 0:
            scored_rows.append((skor_leks, _format_dokumen_teks(meta), meta))

    scored_rows.sort(key=lambda x: x[0], reverse=True)
    return [(teks, meta, None) for _, teks, meta in scored_rows[:top_k]]


def ringkas_retrieval_tanpa_llm(
    hasil_rag: List[Tuple[str, Dict[str, Any], Optional[float]]]
) -> str:
    """
    Menyusun jawaban langsung berbasis kutipan chunk terambil dari PDF Panduan KTI
    tanpa memanggil LLM (digunakan saat toggle LLM dimatikan atau Ollama sedang offline).
    """
    if not hasil_rag:
        return (
            "Belum ditemukan bagian pedoman yang cocok dengan filter tersebut pada "
            "dokumen **KTI 2026.pdf**."
        )

    baris_jawaban = [
        "Berikut hasil pencarian langsung dari dokumen **Pedoman KTI 2026 (folder `data/`)**:\n"
    ]
    for idx, (_, meta, skor) in enumerate(hasil_rag, start=1):
        ref = meta_to_referensi_dict(meta, skor)
        info_skor = f" · Jarak L2: {ref['skor_jarak']}" if ref["skor_jarak"] is not None else ""
        baris_jawaban.append(
            f"{idx}. **{ref['bab']}** — *{ref['subbab']}* "
            f"(Hal. Buku {ref['halaman_buku']} / PDF hal. {ref['halaman_pdf']}{info_skor})\n"
            f"   {ref['teks']}"
        )
    return "\n\n".join(baris_jawaban)


def jawab_pertanyaan(
    pertanyaan: str,
    top_k: int = 5,
    filter_bab: Optional[str] = None,
    filter_kategori: Optional[str] = None,
    riwayat: Optional[List[Dict[str, str]]] = None,
    gunakan_ai: bool = True,
) -> Dict[str, Any]:
    """
    Menjalankan pipeline lengkap RAG Panduan KTI:
    1. Mengambil `top_k` chunk pedoman paling relevan (`cari_panduan_rag`).
    2. Jika `gunakan_ai=False`, mengembalikan ringkasan retrieval langsung.
    3. Jika `gunakan_ai=True`, menyusun prompt terikat konteks (grounded prompt)
       dan meminta LLM Ollama/OpenAI menyusun jawaban terstruktur beserta rujukan Bab & Halaman.
    """
    hasil_rag = cari_panduan_rag(
        pertanyaan=pertanyaan,
        top_k=top_k,
        filter_bab=filter_bab,
        filter_kategori=filter_kategori,
    )
    referensi = [meta_to_referensi_dict(meta, skor) for _, meta, skor in hasil_rag]

    if not hasil_rag:
        return {
            "jawaban": (
                "Maaf, tidak ditemukan bagian dalam dokumen Panduan KTI yang cocok dengan "
                "kombinasi filter Bab atau Kategori tersebut. Coba ubah atau reset filter."
            ),
            "referensi": [],
            "sumber": "Filter Dokumen Kosong",
        }

    if not gunakan_ai:
        return {
            "jawaban": ringkas_retrieval_tanpa_llm(hasil_rag),
            "referensi": referensi,
            "sumber": f"Mode Retrieval Langsung ({_vector_backend_mode})",
        }

    konteks_blok = "\n\n".join(
        f"[Sumber {idx} — {meta.get('bab', '-')} | {meta.get('subbab', '-')} | "
        f"Hal. Buku {meta.get('halaman_buku', '-')} (PDF hal. {meta.get('halaman_pdf', '-')})]\n"
        f"{meta.get('teks', '')}"
        for idx, (_, meta, _) in enumerate(hasil_rag, start=1)
    )

    system_prompt = (
        "Kamu adalah Asisten Resmi Chatbot Tanya-Jawab Panduan Karya Tulis Ilmiah (KTI 2026) "
        "Universitas Nusantara PGRI Kediri.\n"
        "Jawablah pertanyaan pengguna dalam bahasa Indonesia yang akademis, jelas, ringkas, dan terstruktur "
        "(gunakan poin-poin bila menjabarkan langkah, syarat, atau sistematika) HANYA berdasarkan KONTEKS PEDOMAN KTI di bawah ini.\n"
        "ATURAN KETAT:\n"
        "1. Jangan mengarang aturan, ukuran margin, jumlah halaman, syarat bimbingan, atau sistematika di luar konteks yang diberikan.\n"
        "2. Selalu sertakan rujukan Bab dan Nomor Halaman (misalnya: BAB III, Hal. 15) sesuai konteks sumber.\n"
        "3. Jika informasi yang ditanyakan tidak tercantum di dalam konteks pedoman yang ditemukan, sampaikan dengan jujur "
        "bahwa bagian tersebut belum ditemukan pada konteks pedoman yang diambil dan sarankan kata kunci atau filter Bab yang lebih spesifik."
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if riwayat:
        for turn in riwayat[-4:]:
            role = turn.get("role", "user")
            content = str(turn.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

    messages.append({
        "role": "user",
        "content": f"KONTEKS PEDOMAN KTI:\n{konteks_blok}\n\nPERTANYAAN PENGGUNA:\n{pertanyaan}",
    })

    model_aktif = OLLAMA_MODEL if AI_PROVIDER == "ollama" else OPENAI_MODEL
    respon = get_ai_client().chat.completions.create(
        model=model_aktif,
        messages=messages,
        temperature=0.2,
        max_tokens=700,
    )
    jawaban = respon.choices[0].message.content.strip()
    return {
        "jawaban": jawaban,
        "referensi": referensi,
        "sumber": f"RAG + {model_aktif} ({AI_PROVIDER.capitalize()})",
    }


def get_vector_status_info() -> Dict[str, Any]:
    """
    Mengembalikan ringkasan status backend vector store FAISS (apakah aktif dari disk,
    nama model embedding, ukuran chunk, serta catatan error bila jatuh ke fallback).
    """
    disk_ada = (Path(FAISS_INDEX_DIR) / "index.faiss").exists()
    return {
        "backend": _vector_backend_mode,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "indeks_siap": _vector_store is not None,
        "disk_tersimpan": disk_ada,
        "lokasi_disk": "faiss_index/" if disk_ada else None,
        "catatan_error": _vector_error,
    }
