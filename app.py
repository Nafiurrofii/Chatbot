"""
=============================================================================
APLIKASI WEB FASTAPI CHATBOT TANYA-JAWAB PANDUAN KTI (app.py)
=============================================================================
Menyediakan server web FastAPI dan REST API untuk Chatbot RAG Panduan KTI 2026
yang sumber dokumennya diambil dari folder `data/` (KTI 2026.pdf).

Jalankan langsung dari root proyek:
    python app.py
atau:
    uvicorn app:app --reload --port 8000
=============================================================================
"""

from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
import json
import os
import socket
import threading
import time
from typing import Any, Dict, List, Optional
import urllib.request

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from rag_engine import (
    AI_PROVIDER,
    DATA_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OPENAI_MODEL,
    get_vector_status_info,
    jawab_pertanyaan,
    lolos_filter,
    meta_to_referensi_dict,
    muat_dokumen_data,
    pastikan_vector_store,
    urutkan_bab,
)
from ui import render_chatbot_ui

# Menyimpan maksimal 15 riwayat tanya-jawab terbaru di memori selama server berjalan
RIWAYAT_CHAT_LOG: deque = deque(maxlen=15)


# ── Skema Request & Response API (Pydantic) ───────────────────────────────────
class ChatHistoryTurn(BaseModel):
    """Representasi satu giliran percakapan (user atau assistant) untuk konteks multi-turn."""

    role: str
    content: str


class ChatRequest(BaseModel):
    """Payload permintaan tanya-jawab yang dikirim dari UI web atau klien API."""

    pertanyaan: str = Field(..., min_length=1)
    filter_bab: Optional[str] = None
    filter_kategori: Optional[str] = None
    top_k: int = Field(5, ge=1, le=12)
    gunakan_ai: bool = True
    riwayat: List[ChatHistoryTurn] = Field(default_factory=list)


class ReferensiPanduan(BaseModel):
    """Metadata satu potongan (chunk) panduan KTI yang dijadikan referensi jawaban RAG."""

    id: str
    no: int = 0
    sumber_file: str = "KTI 2026.pdf"
    bab: str
    subbab: str
    kategori: str
    halaman_pdf: int
    halaman_buku: str
    judul_ringkas: str
    cuplikan: str
    teks: str
    skor_jarak: Optional[float] = None


class ChatResponse(BaseModel):
    """Payload jawaban lengkap dari pipeline RAG-LLM beserta daftar referensi Bab/Halaman."""

    status: str = "success"
    jawaban: str
    sumber: str
    provider: str
    model: str
    waktu_eksekusi_detik: float
    jumlah_kata: int
    referensi_rag: List[ReferensiPanduan] = Field(default_factory=list)
    filter_aktif: Dict[str, Any] = Field(default_factory=dict)


class PanduanListResponse(BaseModel):
    """Daftar chunk panduan KTI hasil filter untuk penjelajahan korpus pada UI."""

    total: int
    items: List[ReferensiPanduan]
    bab_tersedia: List[str] = Field(default_factory=list)
    kategori_tersedia: List[str] = Field(default_factory=list)
    ringkasan_bab: Dict[str, int] = Field(default_factory=dict)
    total_halaman_pdf: int = 0
    daftar_file: List[str] = Field(default_factory=list)


class ServerStatusResponse(BaseModel):
    """Status kesehatan menyeluruh: AI engine, knowledge base PDF, FAISS, dan riwayat chat."""

    status: str = "online"
    versi: str = "3.0.0"
    waktu_server: datetime
    ai_engine: Dict[str, Any]
    knowledge_base: Dict[str, Any]
    vector_store: Dict[str, Any]
    riwayat_chat: List[Dict[str, Any]] = Field(default_factory=list)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """
    Hook siklus hidup FastAPI yang berjalan saat server dinyalakan.
    Memuat atau membangun indeks vektor FAISS di thread latar belakang agar
    antarmuka web langsung siap diakses dan permintaan chat pertama lebih cepat.
    """
    threading.Thread(target=pastikan_vector_store, daemon=True).start()
    yield


# ── Inisialisasi Aplikasi FastAPI & Middleware CORS ───────────────────────────
app = FastAPI(
    title="Chatbot Tanya-Jawab Panduan KTI Berbasis RAG-LLM",
    description="API & Web UI Chatbot RAG berbasis dokumen Pedoman KTI 2026 di folder data/.",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/monitor", response_class=HTMLResponse, tags=["Antarmuka"])
async def halaman_utama():
    """
    Menyajikan halaman utama antarmuka web Chatbot Tanya-Jawab Panduan KTI
    beserta panel filter Bab/Kategori, monitor status RAG, dan penjelajah korpus.
    """
    return HTMLResponse(content=render_chatbot_ui())


@app.get("/health", tags=["Kesehatan"])
async def health_check():
    """
    Endpoint ringan untuk memeriksa apakah server FastAPI aktif dan merespons.
    """
    return {"status": "ok", "service": "chatbot-panduan-kti", "version": "3.0.0"}


@app.get("/api/panduan/", response_model=PanduanListResponse, tags=["Korpus Panduan"])
def list_panduan_kti(
    q: Optional[str] = Query(None, description="Kata kunci isi pedoman, bab, atau subbab"),
    bab: Optional[str] = Query(None, description="Filter Bab pada buku pedoman"),
    kategori: Optional[str] = Query(None, description="Filter kategori/topik KTI"),
):
    """
    Mengambil daftar potongan (chunks) dari dokumen PDF Panduan KTI di folder `data/`,
    lalu menyaringnya berdasarkan kata kunci pencarian, Bab, dan Kategori.
    Digunakan oleh tab 'Riwayat & Korpus Panduan' di antarmuka web.
    """
    try:
        df_chunks, daftar_file = muat_dokumen_data()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    bab_tersedia = urutkan_bab(df_chunks["bab"].dropna().unique().tolist())
    kategori_tersedia = sorted(df_chunks["kategori"].dropna().unique().tolist())
    ringkasan_bab = {str(k): int(v) for k, v in df_chunks["bab"].value_counts().items()}
    total_halaman_pdf = int(df_chunks["halaman_pdf"].max()) if not df_chunks.empty else 0

    items: List[ReferensiPanduan] = []
    q_lower = q.strip().lower() if q and q.strip() else None

    for meta in df_chunks.to_dict(orient="records"):
        if not lolos_filter(meta, bab, kategori):
            continue
        if q_lower:
            gabungan = " ".join(
                str(meta.get(col, ""))
                for col in ("bab", "subbab", "kategori", "teks", "halaman_buku")
            ).lower()
            if q_lower not in gabungan:
                continue
        items.append(ReferensiPanduan(**meta_to_referensi_dict(meta)))

    return PanduanListResponse(
        total=len(items),
        items=items,
        bab_tersedia=bab_tersedia,
        kategori_tersedia=kategori_tersedia,
        ringkasan_bab=ringkasan_bab,
        total_halaman_pdf=total_halaman_pdf,
        daftar_file=daftar_file,
    )


@app.post("/api/chat/", response_model=ChatResponse, tags=["Chatbot RAG"])
def chat_panduan_kti(req: ChatRequest):
    """
    Memproses pertanyaan pengguna tentang Pedoman KTI menggunakan mesin RAG:
    mengambil chunk relevan dari FAISS (opsional terfilter Bab/Kategori), lalu
    mengirimkan konteks ke LLM Ollama/OpenAI atau mengembalikan hasil retrieval langsung.
    """
    t_mulai = time.time()
    model_nama = OLLAMA_MODEL if AI_PROVIDER == "ollama" else OPENAI_MODEL
    riwayat_list = [{"role": t.role, "content": t.content} for t in req.riwayat]

    try:
        hasil = jawab_pertanyaan(
            pertanyaan=req.pertanyaan,
            top_k=req.top_k,
            filter_bab=req.filter_bab,
            filter_kategori=req.filter_kategori,
            riwayat=riwayat_list,
            gunakan_ai=req.gunakan_ai,
        )
    except Exception as exc:
        durasi_gagal = round(time.time() - t_mulai, 3)
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model '{model_nama}' gagal merespons setelah {durasi_gagal} detik: {str(exc)}. "
                "Pastikan Ollama aktif atau matikan toggle LLM untuk memakai Mode Retrieval Langsung."
            ),
        )

    durasi = round(time.time() - t_mulai, 3)
    jawaban = hasil["jawaban"]
    referensi = [ReferensiPanduan(**r) for r in hasil["referensi"]]

    # Catat ringkasan interaksi ke log riwayat sesi server
    RIWAYAT_CHAT_LOG.appendleft({
        "waktu": datetime.now().strftime("%d %b %Y, %H:%M:%S"),
        "pertanyaan": req.pertanyaan,
        "cuplikan_jawaban": (jawaban[:160] + "...") if len(jawaban) > 160 else jawaban,
        "jawaban_lengkap": jawaban,
        "sumber": hasil["sumber"],
        "durasi_detik": durasi,
        "jumlah_referensi": len(referensi),
    })

    return ChatResponse(
        status="success",
        jawaban=jawaban,
        sumber=hasil["sumber"],
        provider=AI_PROVIDER if req.gunakan_ai else "local-retrieval",
        model=model_nama if req.gunakan_ai else "FAISS / Lexical",
        waktu_eksekusi_detik=durasi,
        jumlah_kata=len(jawaban.split()),
        referensi_rag=referensi,
        filter_aktif={
            "bab": req.filter_bab,
            "kategori": req.filter_kategori,
            "top_k": req.top_k,
            "gunakan_ai": req.gunakan_ai,
        },
    )


@app.post("/api/dataset/reload/", tags=["Korpus Panduan"])
def reload_dokumen():
    """
    Membaca ulang seluruh dokumen PDF di folder `data/` secara paksa dan
    membangun ulang indeks vektor FAISS di disk (`faiss_index/`).
    """
    t_awal = time.time()
    try:
        _, df_chunks, daftar_file = pastikan_vector_store(force_rebuild=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal memuat ulang dokumen PDF: {str(exc)}")

    total_halaman = int(df_chunks["halaman_pdf"].max()) if not df_chunks.empty else 0
    return {
        "status": "success",
        "daftar_file": daftar_file,
        "total_halaman_pdf": total_halaman,
        "total_dokumen_rag": len(df_chunks),
        "durasi_detik": round(time.time() - t_awal, 3),
        "vector_store": get_vector_status_info(),
    }


@app.get("/api/server/status/", response_model=ServerStatusResponse, tags=["Monitor"])
def get_server_status():
    """
    Mengembalikan status kesehatan lengkap sistem: kesiapan Ollama/OpenAI,
    informasi korpus PDF Panduan KTI (jumlah file, halaman, chunk, Bab, Kategori),
    status vector store FAISS, serta 15 riwayat tanya-jawab terbaru.
    """
    ai_status = "standby"
    ai_pesan = "Layanan AI siap menerima pertanyaan."
    model_aktif = OLLAMA_MODEL if AI_PROVIDER == "ollama" else OPENAI_MODEL
    endpoint_ai = OLLAMA_BASE_URL if AI_PROVIDER == "ollama" else "https://api.openai.com/v1"
    models_tersedia: List[str] = []

    if AI_PROVIDER == "ollama":
        tags_url = OLLAMA_BASE_URL.replace("/v1", "").rstrip("/") + "/api/tags"
        try:
            req_ollama = urllib.request.urlopen(tags_url, timeout=1.5)
            data_tags = json.loads(req_ollama.read().decode())
            models_tersedia = [m.get("name", "") for m in data_tags.get("models", [])]
            if any(OLLAMA_MODEL in m for m in models_tersedia):
                ai_status = "online"
                ai_pesan = f"Ollama aktif. Model '{OLLAMA_MODEL}' siap digunakan."
            else:
                ai_status = "warning"
                ai_pesan = (
                    f"Ollama aktif, tetapi model '{OLLAMA_MODEL}' belum ditemukan: "
                    f"{models_tersedia}."
                )
        except Exception as exc:
            ai_status = "offline"
            ai_pesan = (
                f"Ollama belum aktif ({str(exc)}). Gunakan Mode Retrieval Langsung "
                "atau jalankan 'ollama serve'."
            )
    else:
        ai_status = "online" if os.getenv("OPENAI_API_KEY") else "offline"
        ai_pesan = (
            "Menggunakan OpenAI API."
            if ai_status == "online"
            else "OPENAI_API_KEY belum dikonfigurasi."
        )

    ada_data = DATA_DIR.exists() and any(DATA_DIR.glob("*.pdf"))
    daftar_file: List[str] = []
    total_chunks = 0
    total_halaman = 0
    bab_kb: List[str] = []
    kategori_kb: List[str] = []

    if ada_data:
        try:
            df_chunks, daftar_file = muat_dokumen_data()
            total_chunks = len(df_chunks)
            total_halaman = int(df_chunks["halaman_pdf"].max()) if not df_chunks.empty else 0
            bab_kb = urutkan_bab(df_chunks["bab"].dropna().unique().tolist())
            kategori_kb = sorted(df_chunks["kategori"].dropna().unique().tolist())
        except Exception:
            pass

    return ServerStatusResponse(
        status="online",
        versi="3.0.0",
        waktu_server=datetime.now(),
        ai_engine={
            "provider": AI_PROVIDER.upper(),
            "model": model_aktif,
            "endpoint": endpoint_ai,
            "status": ai_status,
            "pesan": ai_pesan,
            "model_terdeteksi": models_tersedia,
        },
        knowledge_base={
            "status": "siap" if ada_data else "tidak_ditemukan",
            "folder_data": "data/",
            "daftar_file": daftar_file,
            "total_halaman_pdf": total_halaman,
            "total_chunks": total_chunks,
            "total_bab": len(bab_kb),
            "bab_tersedia": bab_kb,
            "kategori_tersedia": kategori_kb,
        },
        vector_store=get_vector_status_info(),
        riwayat_chat=list(RIWAYAT_CHAT_LOG),
    )


def jalankan_server() -> None:
    """
    Memeriksa ketersediaan port 8000 pada localhost lalu menjalankan server Uvicorn.
    Dipanggil saat file dieksekusi langsung melalui `python app.py`.
    """
    import sys
    import uvicorn

    host, port = "127.0.0.1", 8000
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex((host, port)) == 0:
            print(
                f"[ERROR] Port {port} sudah dipakai oleh proses lain. "
                "Hentikan proses lama terlebih dahulu atau gunakan port berbeda."
            )
            sys.exit(1)

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    jalankan_server()
