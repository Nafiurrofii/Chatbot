"""
=============================================================================
ANTARMUKA WEB CHATBOT & MONITOR RAG PANDUAN KTI (ui.py)
=============================================================================
Menyajikan halaman web HTML mandiri (offline-ready, tanpa CDN/Node.js) untuk:
1. Antarmuka Chat Interaktif Chatbot Tanya-Jawab Panduan KTI 2026 (RAG-LLM).
2. Filter Cepat berbasis metadata PDF (pencarian kata kunci, Bab, Kategori).
3. Panel Status Server, Ollama LLM, Korpus PDF (`data/KTI 2026.pdf`), & FAISS.
4. Eksplorasi langsung potongan teks (chunks) pedoman & riwayat percakapan.
=============================================================================
"""


def render_chatbot_ui() -> str:
    """
    Menghasilkan string dokumen HTML lengkap (CSS + HTML + JavaScript) untuk
    antarmuka web Chatbot Tanya-Jawab Panduan KTI Berbasis RAG-LLM.
    Setiap fungsi JavaScript di dalam template ini dilengkapi komentar penjelasan
    agar logika antarmuka mudah dipahami dan dipelihara.
    """
    return r"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Chatbot Tanya-Jawab Panduan KTI 2026 — RAG-LLM</title>
  <style>
    :root {
      /* Palet OKLCH Restrained — Akademik Cobalt (245deg) + Pure White Canvas */
      --bg: oklch(1.000 0.000 0);
      --surface: oklch(0.976 0.003 245);
      --border: oklch(0.905 0.008 245);
      --border-strong: oklch(0.825 0.012 245);

      --ink: oklch(0.200 0.018 245);
      --muted: oklch(0.460 0.016 245);

      --primary: oklch(0.470 0.145 250.0);
      --primary-hover: oklch(0.410 0.150 250.0);
      --primary-tint: oklch(0.950 0.025 250.0);
      --primary-ink: oklch(0.340 0.120 250.0);

      --accent: oklch(0.470 0.110 165.0);
      --accent-tint: oklch(0.945 0.030 165.0);
      --accent-ink: oklch(0.310 0.085 165.0);

      --warn-tint: oklch(0.955 0.045 85.0);
      --warn-ink: oklch(0.390 0.095 72.0);

      --err-tint: oklch(0.950 0.035 25.0);
      --err-ink: oklch(0.410 0.135 25.0);

      --radius-md: 10px;
      --radius-sm: 8px;
      --font-sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: var(--font-sans);
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }

    button, input, select, textarea {
      font-family: inherit;
    }

    :focus-visible {
      outline: 2px solid var(--primary);
      outline-offset: 2px;
    }

    /* ── Topbar ── */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      background: var(--bg);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
    }

    .topbar-inner {
      max-width: 1340px;
      margin: 0 auto;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      flex-wrap: wrap;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand-mark {
      width: 36px;
      height: 36px;
      border-radius: var(--radius-sm);
      background: var(--primary);
      color: oklch(1 0 0);
      display: grid;
      place-items: center;
      font-weight: 700;
      font-size: 13px;
      letter-spacing: -0.02em;
      flex-shrink: 0;
    }

    .brand h1 {
      font-size: 16px;
      font-weight: 700;
      letter-spacing: -0.015em;
      line-height: 1.25;
      text-wrap: balance;
    }

    .brand p {
      font-size: 12px;
      color: var(--muted);
    }

    .topbar-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    /* ── Badges & Pills ── */
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }

    .pill-ok { background: var(--accent-tint); color: var(--accent-ink); }
    .pill-warn { background: var(--warn-tint); color: var(--warn-ink); }
    .pill-err { background: var(--err-tint); color: var(--err-ink); }
    .pill-neutral { background: var(--surface); color: var(--ink); border: 1px solid var(--border); }
    .pill-primary { background: var(--primary-tint); color: var(--primary-ink); }

    .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: currentColor;
      flex-shrink: 0;
    }

    /* ── Buttons ── */
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 7px 13px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--ink);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      transition: background-color 160ms ease, border-color 160ms ease, color 160ms ease;
    }

    .btn:hover:not(:disabled) {
      background: var(--surface);
      border-color: var(--border-strong);
    }

    .btn-primary {
      background: var(--primary);
      border-color: var(--primary);
      color: oklch(1 0 0);
    }

    .btn-primary:hover:not(:disabled) {
      background: var(--primary-hover);
      border-color: var(--primary-hover);
    }

    .btn-sm {
      padding: 5px 10px;
      font-size: 12px;
    }

    .btn:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }

    /* ── Main App Shell ── */
    .shell {
      max-width: 1340px;
      margin: 0 auto;
      padding: 18px 20px 28px;
      display: grid;
      grid-template-columns: 340px minmax(0, 1fr);
      gap: 20px;
      align-items: start;
    }

    @media (max-width: 960px) {
      .shell {
        grid-template-columns: 1fr;
      }
    }

    /* ── Sidebar Rail ── */
    .sidebar {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 16px;
    }

    .panel-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 12px;
    }

    .panel-title {
      font-size: 14px;
      font-weight: 700;
      color: var(--ink);
    }

    .kv-list {
      display: flex;
      flex-direction: column;
      gap: 7px;
      font-size: 12.5px;
    }

    .kv-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 10px;
    }

    .kv-label {
      color: var(--muted);
    }

    .kv-val {
      font-family: var(--font-mono);
      font-size: 12px;
      font-weight: 600;
      color: var(--ink);
      text-align: right;
      font-variant-numeric: tabular-nums;
      word-break: break-word;
    }

    .status-note {
      margin-top: 10px;
      padding: 8px 10px;
      border-radius: var(--radius-sm);
      background: var(--bg);
      border: 1px solid var(--border);
      font-size: 12px;
      color: var(--muted);
      line-height: 1.45;
    }

    /* ── Filter Controls ── */
    .field {
      display: flex;
      flex-direction: column;
      gap: 5px;
      margin-bottom: 11px;
    }

    .field:last-child {
      margin-bottom: 0;
    }

    .field label {
      font-size: 12px;
      font-weight: 600;
      color: var(--ink);
    }

    select, input[type="text"], textarea {
      width: 100%;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      background: var(--bg);
      color: var(--ink);
      font-size: 13px;
      padding: 8px 10px;
      transition: border-color 150ms ease;
    }

    select:focus, input[type="text"]:focus, textarea:focus {
      outline: none;
      border-color: var(--primary);
    }

    .faq-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .faq-btn {
      width: 100%;
      text-align: left;
      padding: 9px 11px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--ink);
      font-size: 12.5px;
      font-weight: 500;
      line-height: 1.4;
      cursor: pointer;
      transition: border-color 150ms ease, background-color 150ms ease, color 150ms ease;
    }

    .faq-btn:hover {
      border-color: var(--primary);
      background: var(--primary-tint);
      color: var(--primary-ink);
    }

    .toggle-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 9px 10px;
      border-radius: var(--radius-sm);
      background: var(--bg);
      border: 1px solid var(--border);
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
    }

    .toggle-row input {
      accent-color: var(--primary);
      width: 15px;
      height: 15px;
      cursor: pointer;
    }

    /* ── Main Workspace ── */
    .workspace {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      display: flex;
      flex-direction: column;
      min-height: 670px;
      overflow: hidden;
    }

    .tabs-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 16px;
      border-bottom: 1px solid var(--border);
      background: var(--surface);
      flex-wrap: wrap;
    }

    .tab-group {
      display: flex;
      gap: 6px;
    }

    .tab-btn {
      padding: 6px 12px;
      border-radius: var(--radius-sm);
      border: 1px solid transparent;
      background: transparent;
      color: var(--muted);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }

    .tab-btn.active {
      background: var(--bg);
      color: var(--ink);
      border-color: var(--border);
    }

    .tab-panel {
      display: none;
      flex: 1;
      flex-direction: column;
    }

    .tab-panel.active {
      display: flex;
    }

    /* ── Chat Area ── */
    .chat-stream {
      flex: 1;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      overflow-y: auto;
      max-height: 560px;
    }

    .empty-state {
      margin: auto 0;
      padding: 24px 12px;
      max-width: 680px;
    }

    .empty-state h2 {
      font-size: 18px;
      font-weight: 700;
      margin-bottom: 6px;
      text-wrap: balance;
    }

    .empty-state p {
      font-size: 13.5px;
      color: var(--muted);
      margin-bottom: 16px;
      max-width: 64ch;
    }

    .preset-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .preset-chip {
      text-align: left;
      padding: 8px 12px;
      border-radius: var(--radius-sm);
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--ink);
      font-size: 12.5px;
      font-weight: 500;
      cursor: pointer;
      transition: border-color 150ms ease, background-color 150ms ease;
    }

    .preset-chip:hover {
      border-color: var(--primary);
      background: var(--primary-tint);
    }

    .msg {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-width: 74ch;
    }

    .msg-user {
      align-self: flex-end;
      align-items: flex-end;
    }

    .msg-bot {
      align-self: flex-start;
      align-items: flex-start;
      width: 100%;
    }

    .msg-label {
      font-size: 11.5px;
      font-weight: 600;
      color: var(--muted);
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }

    .bubble {
      padding: 12px 15px;
      border-radius: var(--radius-md);
      font-size: 14px;
      line-height: 1.6;
      text-wrap: pretty;
    }

    .msg-user .bubble {
      background: var(--primary);
      color: oklch(1 0 0);
    }

    .msg-bot .bubble {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--ink);
      width: 100%;
    }

    .msg-bot .bubble.is-error {
      background: var(--err-tint);
      border-color: oklch(0.84 0.06 25);
      color: var(--err-ink);
    }

    .bubble p + p {
      margin-top: 8px;
    }

    .bubble ul {
      margin: 6px 0 6px 18px;
    }

    .bubble li + li {
      margin-top: 4px;
    }

    .ref-wrap {
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .ref-heading {
      font-size: 11.5px;
      font-weight: 700;
      color: var(--muted);
    }

    .ref-card {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
      padding: 9px 11px;
      font-size: 12px;
    }

    .ref-card-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 4px;
    }

    .ref-card-details {
      color: var(--muted);
      line-height: 1.45;
    }

    /* Skeleton loading */
    .skeleton-box {
      width: 100%;
      max-width: 68ch;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius-md);
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .skel-line {
      height: 11px;
      border-radius: 6px;
      background: var(--border);
      animation: pulse 1.3s ease-in-out infinite;
    }

    @keyframes pulse {
      0%, 100% { opacity: 0.45; }
      50% { opacity: 0.9; }
    }

    @media (prefers-reduced-motion: reduce) {
      .skel-line { animation: none; opacity: 0.7; }
      * { transition: none !important; }
    }

    /* ── Composer ── */
    .composer {
      border-top: 1px solid var(--border);
      padding: 14px 16px;
      background: var(--bg);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .active-filters-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      color: var(--muted);
    }

    .composer-row {
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }

    .composer-row textarea {
      resize: none;
      min-height: 44px;
      max-height: 120px;
      line-height: 1.45;
    }

    /* ── Table Views (Tab 2) ── */
    .tab-scroll {
      padding: 18px 20px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      overflow-y: auto;
      max-height: 620px;
    }

    .table-wrap {
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: var(--radius-sm);
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
      text-align: left;
    }

    th {
      background: var(--surface);
      color: var(--muted);
      font-weight: 600;
      padding: 9px 12px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }

    td {
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }

    tr:last-child td {
      border-bottom: none;
    }

    .mono {
      font-family: var(--font-mono);
      font-size: 11.5px;
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <div class="brand-mark" aria-hidden="true">KTI</div>
        <div>
          <h1>Chatbot Tanya-Jawab Panduan KTI 2026</h1>
          <p>Asisten RAG-LLM berbasis Pedoman Karya Tulis Ilmiah (`data/KTI 2026.pdf`)</p>
        </div>
      </div>

      <div class="topbar-actions">
        <span class="pill pill-warn" id="top-ai-pill"><span class="dot"></span> Memeriksa AI...</span>
        <span class="pill pill-neutral" id="top-kb-pill">0 chunk</span>
        <button type="button" class="btn btn-sm" id="btn-reload-kb" onclick="muatUlangDokumen()">Muat Ulang Indeks</button>
        <button type="button" class="btn btn-sm" id="btn-refresh" onclick="muatStatusServer()">Segarkan</button>
        <a class="btn btn-sm" href="/docs" target="_blank" rel="noopener">API Docs</a>
      </div>
    </div>
  </header>

  <main class="shell">
    <!-- SIDEBAR KIRI: PERTANYAAN YANG SERING DITANYAKAN & STATUS SISTEM RAG -->
    <aside class="sidebar">
      <section class="panel" aria-label="Pertanyaan yang Sering Ditanyakan">
        <div class="panel-header">
          <h2 class="panel-title">Pertanyaan yang Sering Ditanyakan</h2>
        </div>
        <div class="faq-list">
          <button type="button" class="faq-btn" onclick="pakaiPreset(this.textContent)">Apa saja syarat bimbingan KTI dan minimal berapa kali pertemuan bimbingan?</button>
          <button type="button" class="faq-btn" onclick="pakaiPreset(this.textContent)">Apa saja persyaratan ujian/sidang KTI dan berapa lama durasi minimal ujiannya?</button>
          <button type="button" class="faq-btn" onclick="pakaiPreset(this.textContent)">Bagaimana sistematika penulisan proposal penelitian kuantitatif?</button>
          <button type="button" class="faq-btn" onclick="pakaiPreset(this.textContent)">Bagaimana perbedaan sistematika penelitian kualitatif, PTK, dan pengembangan?</button>
          <button type="button" class="faq-btn" onclick="pakaiPreset(this.textContent)">Bagaimana aturan pencetakan, ukuran kertas, margin, dan warna sampul penjilidan KTI?</button>
          <button type="button" class="faq-btn" onclick="pakaiPreset(this.textContent)">Bagaimana ketentuan publikasi artikel ilmiah dan pengajuan ethical clearance?</button>
        </div>
      </section>

      <section class="panel" aria-label="Status Mesin RAG">
        <div class="panel-header">
          <h2 class="panel-title">Status Sistem &amp; RAG</h2>
          <span class="pill pill-warn" id="ai-badge"><span class="dot"></span> CEK</span>
        </div>
        <div class="kv-list">
          <div class="kv-row">
            <span class="kv-label">Provider / Model</span>
            <span class="kv-val" id="ai-model">-</span>
          </div>
          <div class="kv-row">
            <span class="kv-label">Dokumen PDF</span>
            <span class="kv-val" id="kb-info">-</span>
          </div>
          <div class="kv-row">
            <span class="kv-label">Total Chunk</span>
            <span class="kv-val" id="kb-chunks">-</span>
          </div>
          <div class="kv-row">
            <span class="kv-label">Vector Store</span>
            <span class="kv-val" id="vs-info">-</span>
          </div>
        </div>
        <div class="status-note" id="ai-msg">Memeriksa kesiapan Ollama dan korpus PDF KTI...</div>
        <div class="field" style="margin-top: 10px;">
          <label class="toggle-row" for="toggle-llm">
            <span>Gunakan LLM Ollama</span>
            <input type="checkbox" id="toggle-llm" checked onchange="perbaruiBarFilter()" />
          </label>
        </div>
      </section>
    </aside>

    <!-- AREA UTAMA: CHATBOT INTERAKTIF & MONITOR KORPUS PANDUAN -->
    <section class="workspace" aria-label="Ruang Kerja Chatbot">
      <div class="tabs-bar">
        <div class="tab-group" role="tablist">
          <button type="button" class="tab-btn active" id="tab-btn-chat" role="tab" aria-selected="true" onclick="bukaTab('chat', this)">
            Percakapan Chatbot
          </button>
          <button type="button" class="tab-btn" id="tab-btn-monitor" role="tab" aria-selected="false" onclick="bukaTab('monitor', this)">
            Riwayat &amp; Korpus Panduan
          </button>
        </div>
        <div style="display: flex; align-items: center; gap: 8px;">
          <span style="font-size: 12px; color: var(--muted);" id="last-updated">Memuat...</span>
          <button type="button" class="btn btn-sm" onclick="bersihkanChat()">Bersihkan Chat</button>
        </div>
      </div>

      <!-- TAB 1: CHATBOT INTERAKTIF -->
      <div class="tab-panel active" id="tab-chat">
        <div class="chat-stream" id="chat-stream">
          <div class="empty-state" id="empty-state">
            <h2>Tanyakan aturan, sistematika, format, atau prosedur KTI 2026</h2>
            <p>
              Jawaban disusun oleh pipeline RAG-LLM langsung dari dokumen resmi
              <strong>data/KTI 2026.pdf</strong> lengkap dengan referensi Bab, Subbab, nomor halaman,
              serta skor kemiripan FAISS.
            </p>
            <div class="preset-grid">
              <button type="button" class="preset-chip" onclick="pakaiPreset(this.textContent)">Apa saja persyaratan ujian/sidang KTI dan berapa lama durasi minimal ujiannya?</button>
              <button type="button" class="preset-chip" onclick="pakaiPreset(this.textContent)">Bagaimana sistematika penulisan proposal penelitian kuantitatif dari awal hingga daftar pustaka?</button>
              <button type="button" class="preset-chip" onclick="pakaiPreset(this.textContent)">Bagaimana aturan pencetakan, ukuran kertas, margin, dan warna sampul penjilidan KTI?</button>
              <button type="button" class="preset-chip" onclick="pakaiPreset(this.textContent)">Bagaimana panduan pengajuan ethical clearance atau kelaikan etik penelitian?</button>
            </div>
          </div>
        </div>

        <form class="composer" id="chat-form" onsubmit="kirimPertanyaan(event)">
          <div class="active-filters-bar" id="active-filters-bar"></div>
          <div class="composer-row">
            <textarea
              id="input-pertanyaan"
              rows="1"
              placeholder="Tulis pertanyaan seputar Panduan KTI (sistematika bab, bimbingan, kebahasaan, margin, publikasi, etik)... (Enter untuk kirim)"
              required
              onkeydown="tanganiEnter(event)"
            ></textarea>
            <button type="submit" class="btn btn-primary" id="btn-kirim">Kirim</button>
          </div>
        </form>
      </div>

      <!-- TAB 2: RIWAYAT LOG & PENJELAJAH CHUNK PANDUAN -->
      <div class="tab-panel" id="tab-monitor">
        <div class="tab-scroll">
          <div>
            <h2 class="panel-title" style="margin-bottom: 4px;">Riwayat Pengujian &amp; Percakapan Terbaru</h2>
            <p style="font-size: 12.5px; color: var(--muted); margin-bottom: 10px;">
              Menampilkan hingga 15 kueri terakhir beserta waktu respon dan jumlah referensi RAG yang terambil.
            </p>
            <div class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Waktu</th>
                    <th>Pertanyaan</th>
                    <th>Cuplikan Jawaban</th>
                    <th>Sumber</th>
                    <th>Durasi</th>
                    <th>Ref</th>
                  </tr>
                </thead>
                <tbody id="tbody-riwayat">
                  <tr>
                    <td colspan="6" style="text-align: center; color: var(--muted); padding: 18px;">
                      Belum ada riwayat percakapan pada sesi server ini.
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <h2 class="panel-title" style="margin-bottom: 4px;">Isi Korpus Panduan KTI (data/KTI 2026.pdf)</h2>
            <p style="font-size: 12.5px; color: var(--muted); margin-bottom: 10px;">
              Menampilkan daftar potongan teks pedoman KTI 2026 (<span id="tbl-count">0</span> chunk terindeks).
            </p>
            <div class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>No</th>
                    <th>Bab &amp; Subbab</th>
                    <th>Kategori</th>
                    <th>Halaman</th>
                    <th>Cuplikan Isi Pedoman</th>
                  </tr>
                </thead>
                <tbody id="tbody-korpus">
                  <tr>
                    <td colspan="5" style="text-align: center; color: var(--muted); padding: 18px;">
                      Memuat korpus panduan...
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <script>
    const state = {
      riwayatChat: [],
      sedangMengirim: false
    };

    let loadingTimerId = null;

    /**
     * Mengamankan teks dari karakter HTML berbahaya sebelum dirender ke DOM
     * untuk mencegah XSS pada isi chat maupun data PDF.
     */
    function escapeHtml(str) {
      return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }

    /**
     * Mengubah teks markdown ringan dari LLM (**tebal**, `kode`, dan daftar berpoin)
     * menjadi HTML yang rapi dan aman dibaca pada gelembung jawaban chatbot.
     */
    function formatMarkdownRingan(teks) {
      const aman = escapeHtml(teks || '');
      const formatInline = aman
        .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
        .replace(/`([^`]+)`/g, '<code class="mono">$1</code>');

      const blokList = formatInline.split(/\n{2,}/).filter(b => b.trim());
      if (blokList.length === 0) return '<p>-</p>';

      return blokList.map(blok => {
        const baris = blok.split('\n');
        const semuaBullet = baris.every(b => /^\s*[-*•]\s+/.test(b));
        if (semuaBullet) {
          const items = baris.map(b => '<li>' + b.replace(/^\s*[-*•]\s+/, '') + '</li>').join('');
          return '<ul>' + items + '</ul>';
        }
        return '<p>' + baris.join('<br>') + '</p>';
      }).join('');
    }

    /**
     * Mengatur perpindahan tab antara panel "Percakapan Chatbot" dan "Riwayat & Korpus Panduan".
     */
    function bukaTab(nama, btn) {
      document.querySelectorAll('.tab-btn').forEach(b => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
      });
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      document.getElementById('tab-' + nama).classList.add('active');
    }

    /**
     * Memperbarui badge ringkasan mode AI aktif (RAG + LLM atau Retrieval Langsung)
     * tepat di atas kolom input pertanyaan.
     */
    function perbaruiBarFilter() {
      const bar = document.getElementById('active-filters-bar');
      const pakaiLlm = document.getElementById('toggle-llm').checked;
      const chipMode = pakaiLlm
        ? '<span class="pill pill-neutral">Mode: RAG + LLM</span>'
        : '<span class="pill pill-neutral">Mode: Retrieval Langsung</span>';

      bar.innerHTML = '<span>Mode aktif:</span>' + chipMode;
    }

    /**
     * Mengambil status server, kesiapan Ollama/OpenAI, statistik dokumen PDF & FAISS,
     * serta riwayat percakapan terbaru dari endpoint `/api/server/status/`.
     */
    async function muatStatusServer() {
      const btn = document.getElementById('btn-refresh');
      btn.disabled = true;
      try {
        const res = await fetch('/api/server/status/');
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const data = await res.json();

        const ai = data.ai_engine || {};
        const kb = data.knowledge_base || {};
        const vs = data.vector_store || {};
        const files = kb.daftar_file || [];

        document.getElementById('ai-model').textContent = (ai.provider || 'OLLAMA') + ' · ' + (ai.model || '-');
        document.getElementById('kb-info').textContent =
          (files.length ? files.join(', ') : '-') + ' (' + (kb.total_halaman_pdf ?? 0) + ' hal)';
        document.getElementById('kb-chunks').textContent =
          (kb.total_chunks ?? 0) + ' chunk (' + (kb.total_bab ?? 0) + ' bab)';
        document.getElementById('vs-info').textContent =
          (vs.backend || '-') + (vs.disk_tersimpan ? ' · ' + vs.lokasi_disk : '');
        document.getElementById('ai-msg').textContent = ai.pesan || '-';

        document.getElementById('top-kb-pill').textContent =
          (kb.total_chunks ?? 0) + ' chunk · ' + (kb.total_halaman_pdf ?? 0) + ' hal';

        const aiBadge = document.getElementById('ai-badge');
        const topAiPill = document.getElementById('top-ai-pill');

        if (ai.status === 'online') {
          aiBadge.className = 'pill pill-ok';
          aiBadge.innerHTML = '<span class="dot"></span> ONLINE';
          topAiPill.className = 'pill pill-ok';
          topAiPill.innerHTML = '<span class="dot"></span> ' + escapeHtml(ai.model || 'AI') + ' Online';
        } else if (ai.status === 'warning') {
          aiBadge.className = 'pill pill-warn';
          aiBadge.innerHTML = '<span class="dot"></span> PERINGATAN';
          topAiPill.className = 'pill pill-warn';
          topAiPill.innerHTML = '<span class="dot"></span> Model Belum Siap';
        } else {
          aiBadge.className = 'pill pill-err';
          aiBadge.innerHTML = '<span class="dot"></span> OFFLINE';
          topAiPill.className = 'pill pill-err';
          topAiPill.innerHTML = '<span class="dot"></span> AI Offline';
        }

        renderTabelRiwayat(data.riwayat_chat || []);

        document.getElementById('last-updated').textContent =
          'Diperbarui ' + new Date().toLocaleTimeString('id-ID');
      } catch (err) {
        document.getElementById('ai-msg').textContent = 'Gagal terhubung ke API status: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    /**
     * Mengambil daftar chunk Panduan KTI dari endpoint `/api/panduan/`
     * untuk ditampilkan pada tabel korpus panduan di tab kedua.
     */
    async function muatDaftarPanduan() {
      try {
        const res = await fetch('/api/panduan/');
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const data = await res.json();
        const items = data.items || [];

        document.getElementById('tbl-count').textContent = String(items.length);
        renderTabelKorpus(items);
      } catch (err) {
        document.getElementById('tbody-korpus').innerHTML =
          '<tr><td colspan="5" style="text-align:center;color:var(--err-ink);padding:18px;">Gagal memuat korpus panduan: ' + escapeHtml(err.message) + '</td></tr>';
      }
    }

    /**
     * Merender baris tabel korpus Panduan KTI pada Tab 2 (dibatasi maksimal 150 baris
     * agar rendering browser tetap ringan saat tidak ada filter).
     */
    function renderTabelKorpus(items) {
      const tbody = document.getElementById('tbody-korpus');
      if (!items.length) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--muted);padding:18px;">Belum ada potongan pedoman yang dimuat.</td></tr>';
        return;
      }

      const tampil = items.slice(0, 150);
      let html = tampil.map(item => `
        <tr>
          <td class="mono">${escapeHtml(item.no)}</td>
          <td>
            <strong>${escapeHtml(item.bab)}</strong>
            <div style="font-size:11.5px;color:var(--muted);margin-top:2px;">${escapeHtml(item.subbab)}</div>
          </td>
          <td><span class="pill pill-neutral" style="padding:2px 8px;font-size:11px;">${escapeHtml(item.kategori)}</span></td>
          <td class="mono" style="white-space:nowrap;">
            Hal. ${escapeHtml(item.halaman_buku)}
            <div style="font-size:11px;color:var(--muted);">PDF #${escapeHtml(item.halaman_pdf)}</div>
          </td>
          <td style="max-width:440px;line-height:1.45;">${escapeHtml(item.cuplikan)}</td>
        </tr>
      `).join('');

      if (items.length > 150) {
        html += `<tr><td colspan="5" style="text-align:center;color:var(--muted);padding:12px;">Menampilkan 150 chunk pertama dari total ${items.length} chunk terindeks.</td></tr>`;
      }
      tbody.innerHTML = html;
    }

    /**
     * Merender tabel riwayat pengujian dan tanya-jawab terbaru dari log server.
     */
    function renderTabelRiwayat(list) {
      const tbody = document.getElementById('tbody-riwayat');
      if (!list.length) {
        tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--muted);padding:18px;">Belum ada riwayat percakapan pada sesi server ini.</td></tr>';
        return;
      }

      tbody.innerHTML = list.map(item => `
        <tr>
          <td class="mono" style="white-space:nowrap;">${escapeHtml(item.waktu)}</td>
          <td><strong>${escapeHtml(item.pertanyaan)}</strong></td>
          <td>${escapeHtml(item.cuplikan_jawaban)}</td>
          <td><span class="pill pill-neutral">${escapeHtml(item.sumber)}</span></td>
          <td class="mono" style="white-space:nowrap;">${escapeHtml(item.durasi_detik)}s</td>
          <td class="mono">${escapeHtml(item.jumlah_referensi)}</td>
        </tr>
      `).join('');
    }

    /**
     * Memasukkan teks contoh pertanyaan (FAQ / preset chip) ke input chat,
     * memastikan tab Percakapan aktif, lalu langsung mengirimkan pertanyaan tersebut.
     */
    function pakaiPreset(teks) {
      const chatTabBtn = document.getElementById('tab-btn-chat');
      if (chatTabBtn && !chatTabBtn.classList.contains('active')) {
        bukaTab('chat', chatTabBtn);
      }
      document.getElementById('input-pertanyaan').value = teks.trim();
      document.getElementById('chat-form').requestSubmit();
    }

    /**
     * Mengirim pertanyaan saat pengguna menekan Enter (tanpa Shift) di textarea chat.
     */
    function tanganiEnter(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        document.getElementById('chat-form').requestSubmit();
      }
    }

    /**
     * Mengosongkan riwayat percakapan aktif di layar dan mengembalikan tampilan awal (empty state).
     */
    function bersihkanChat() {
      state.riwayatChat = [];
      const stream = document.getElementById('chat-stream');
      stream.innerHTML = `
        <div class="empty-state" id="empty-state">
          <h2>Tanyakan aturan, sistematika, format, atau prosedur KTI 2026</h2>
          <p>
            Jawaban disusun oleh pipeline RAG-LLM langsung dari dokumen resmi
            <strong>data/KTI 2026.pdf</strong> lengkap dengan referensi Bab, Subbab, nomor halaman,
            serta skor kemiripan FAISS.
          </p>
          <div class="preset-grid">
            <button type="button" class="preset-chip" onclick="pakaiPreset(this.textContent)">Apa saja persyaratan ujian/sidang KTI dan berapa lama durasi minimal ujiannya?</button>
            <button type="button" class="preset-chip" onclick="pakaiPreset(this.textContent)">Bagaimana sistematika penulisan proposal penelitian kuantitatif dari awal hingga daftar pustaka?</button>
            <button type="button" class="preset-chip" onclick="pakaiPreset(this.textContent)">Bagaimana aturan pencetakan, ukuran kertas, margin, dan warna sampul penjilidan KTI?</button>
            <button type="button" class="preset-chip" onclick="pakaiPreset(this.textContent)">Bagaimana panduan pengajuan ethical clearance atau kelaikan etik penelitian?</button>
          </div>
        </div>
      `;
    }

    /**
     * Menghapus blok sambutan awal saat pesan pertama mulai dikirim.
     */
    function sembunyikanEmptyState() {
      const empty = document.getElementById('empty-state');
      if (empty) empty.remove();
    }

    /**
     * Menambahkan gelembung pesan pengguna ke aliran chat dan menggulir ke bawah.
     */
    function tambahPesanUser(teks) {
      sembunyikanEmptyState();
      const stream = document.getElementById('chat-stream');
      const div = document.createElement('div');
      div.className = 'msg msg-user';
      div.innerHTML = `
        <div class="msg-label">Anda</div>
        <div class="bubble">${escapeHtml(teks)}</div>
      `;
      stream.appendChild(div);
      stream.scrollTop = stream.scrollHeight;
    }

    /**
     * Menampilkan indikator loading skeleton beserta penghitung waktu detik berjalan
     * selama menunggu proses retrieval FAISS dan generasi jawaban LLM.
     */
    function tambahSkeletonLoading() {
      const stream = document.getElementById('chat-stream');
      const skel = document.createElement('div');
      skel.id = 'chat-loading';
      skel.className = 'skeleton-box';
      skel.innerHTML = `
        <div style="font-size:12px;color:var(--muted);font-weight:600;" id="loading-status-txt">
          Mencari bagian pedoman di FAISS &amp; menunggu respon AI... (0 dtk)
        </div>
        <div class="skel-line" style="width: 38%;"></div>
        <div class="skel-line" style="width: 92%;"></div>
        <div class="skel-line" style="width: 78%;"></div>
      `;
      stream.appendChild(skel);
      stream.scrollTop = stream.scrollHeight;

      const t0 = Date.now();
      clearInterval(loadingTimerId);
      loadingTimerId = setInterval(() => {
        const label = document.getElementById('loading-status-txt');
        if (label) {
          const detik = Math.floor((Date.now() - t0) / 1000);
          label.textContent = 'Mencari bagian pedoman di FAISS & menunggu respon AI... (' + detik + ' dtk)';
        }
      }, 1000);
    }

    /**
     * Menghentikan timer loading dan menghapus kotak skeleton dari aliran chat.
     */
    function hapusSkeletonLoading() {
      clearInterval(loadingTimerId);
      loadingTimerId = null;
      const el = document.getElementById('chat-loading');
      if (el) el.remove();
    }

    /**
     * Merender gelembung jawaban asisten RAG-LLM (atau pesan galat) lengkap dengan
     * kartu referensi Bab, Subbab, Nomor Halaman, cuplikan teks, dan skor jarak L2 FAISS.
     */
    function tambahPesanBot(data, isError = false) {
      const stream = document.getElementById('chat-stream');
      const div = document.createElement('div');
      div.className = 'msg msg-bot';

      if (isError) {
        div.innerHTML = `
          <div class="msg-label">Asisten RAG · <span style="color:var(--err-ink);">Gagal Merespons</span></div>
          <div class="bubble is-error">${formatMarkdownRingan(data.detail || 'Terjadi kesalahan saat memanggil model AI.')}</div>
        `;
        stream.appendChild(div);
        stream.scrollTop = stream.scrollHeight;
        return;
      }

      const refs = data.referensi_rag || [];
      const refHtml = refs.length
        ? `<div class="ref-wrap">
            <div class="ref-heading">Rujukan Sumber Pedoman KTI (${refs.length} bagian)</div>
            ${refs.map(r => `
              <div class="ref-card">
                <div class="ref-card-top">
                  <strong>${escapeHtml(r.bab)} — ${escapeHtml(r.subbab)}</strong>
                  <div style="display:flex;gap:5px;flex-wrap:wrap;">
                    <span class="pill pill-primary" style="padding:2px 7px;font-size:11px;">Hal. Buku ${escapeHtml(r.halaman_buku)} (PDF #${escapeHtml(r.halaman_pdf)})</span>
                    <span class="pill pill-neutral" style="padding:2px 7px;font-size:11px;">${escapeHtml(r.kategori)}</span>
                    ${r.skor_jarak !== null && r.skor_jarak !== undefined ? `<span class="pill pill-neutral mono" style="padding:2px 7px;font-size:11px;">L2: ${r.skor_jarak}</span>` : ''}
                  </div>
                </div>
                <div class="ref-card-details">${escapeHtml(r.cuplikan)}</div>
              </div>
            `).join('')}
          </div>`
        : '';

      div.innerHTML = `
        <div class="msg-label">
          <span>Asisten Panduan KTI</span>
          <span class="pill pill-neutral" style="padding:2px 8px;font-size:11px;">${escapeHtml(data.sumber)}</span>
          <span class="mono">${escapeHtml(data.waktu_eksekusi_detik)} dtk · ${escapeHtml(data.jumlah_kata)} kata</span>
        </div>
        <div class="bubble">
          ${formatMarkdownRingan(data.jawaban)}
          ${refHtml}
        </div>
      `;
      stream.appendChild(div);
      stream.scrollTop = stream.scrollHeight;
    }

    /**
     * Mengirim pertanyaan pengguna ke endpoint `POST /api/chat/`, memperbarui riwayat
     * percakapan di state lokal, dan menyegarkan status/log server.
     */
    async function kirimPertanyaan(event) {
      event.preventDefault();
      if (state.sedangMengirim) return;

      const input = document.getElementById('input-pertanyaan');
      const pertanyaan = input.value.trim();
      if (!pertanyaan) return;

      const btnKirim = document.getElementById('btn-kirim');
      state.sedangMengirim = true;
      btnKirim.disabled = true;
      btnKirim.textContent = 'Memproses...';

      tambahPesanUser(pertanyaan);
      input.value = '';
      tambahSkeletonLoading();

      const payload = {
        pertanyaan,
        top_k: 5,
        gunakan_ai: document.getElementById('toggle-llm').checked,
        riwayat: state.riwayatChat.slice(-4)
      };

      try {
        const res = await fetch('/api/chat/', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        hapusSkeletonLoading();

        if (!res.ok) {
          tambahPesanBot(data, true);
          return;
        }

        tambahPesanBot(data, false);
        state.riwayatChat.push({ role: 'user', content: pertanyaan });
        state.riwayatChat.push({ role: 'assistant', content: data.jawaban });
        muatStatusServer();
      } catch (err) {
        hapusSkeletonLoading();
        tambahPesanBot({ detail: 'Gagal terhubung ke backend: ' + err.message }, true);
      } finally {
        state.sedangMengirim = false;
        btnKirim.disabled = false;
        btnKirim.textContent = 'Kirim';
        input.focus();
      }
    }

    /**
     * Memicu pembangunan ulang indeks FAISS dari dokumen PDF terbaru di folder `data/`
     * melalui endpoint `POST /api/dataset/reload/`.
     */
    async function muatUlangDokumen() {
      const btn = document.getElementById('btn-reload-kb');
      btn.disabled = true;
      btn.textContent = 'Memuat ulang...';
      try {
        const res = await fetch('/api/dataset/reload/', { method: 'POST' });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'HTTP ' + res.status);
        await Promise.all([muatStatusServer(), muatDaftarPanduan()]);
      } catch (err) {
        alert('Gagal memuat ulang indeks PDF: ' + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = 'Muat Ulang Indeks';
      }
    }

    /**
     * Inisialisasi halaman saat DOM selesai dimuat: menampilkan bar konteks aktif,
     * mengambil status server, dan memuat daftar korpus panduan KTI.
     */
    window.addEventListener('DOMContentLoaded', () => {
      perbaruiBarFilter();
      muatStatusServer();
      muatDaftarPanduan();
    });
  </script>
</body>
</html>
"""
