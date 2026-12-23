# IF-Support AI

**IF-Support AI** adalah aplikasi *Hybrid NLP & AI Agent* untuk klasifikasi otomatis, pengelolaan tiket, dan pelacakan keluhan mahasiswa Teknik Informatika UIN Sunan Gunung Djati Bandung. Aplikasi ini dirancang sebagai prototipe layanan dukungan dan advokasi mahasiswa yang juga berpotensi diintegrasikan ke platform **SISAKTI** untuk mempercepat serta merapikan alur laporan masuk.

## Demo Online
- **Live App (Streamlit Community Cloud):** https://ifsupportt.streamlit.app

## Kategori Layanan
1. Akademik & Kurikulum
2. Fasilitas & Sarana Prasarana
3. Laboratorium & Praktikum
4. Organisasi & Kemahasiswaan

## Arsitektur Hybrid AI Agent (Planner → Safe Executor)
IF-Support AI menggabungkan **1× panggilan Gemini (`gemini-3.5-flash-lite`)** dengan format *Structured JSON Output* sebagai **Planner**, serta eksekusi deterministik di Python lokal sebagai **Safe Executor**.

- **Allowlist Tool (`ALLOWED_TOOLS`):** Python hanya menjalankan tool yang diizinkan secara eksplisit (`classify_complaint`, `create_ticket`, `check_ticket_status`, `search_similar_cases`).
- **Multi-Turn State Machine:** Menyimpan `agent_state` (`idle`, `waiting_for_clarification`, `ticket_created`) agar agen dapat mengingat keluhan yang belum memiliki lokasi lalu menggabungkannya dengan jawaban lanjutan pengguna.
- **Location Gate & Greeting Filter:** Sapaan ringan dijawab langsung tanpa kartu klasifikasi, dan pembuatan tiket otomatis hanya berjalan jika entitas lokasi sudah terdeteksi.
- **Idempotency (Anti-Duplikat Tiket):** Menggunakan *hash* keluhan untuk mencegah pembuatan tiket ganda dari laporan yang sama.
- **Observability:** Detail proses internal (`intent`, `model_used`, `latency_ms`, `planned_actions`, `tool_results`, `agent_state_after`, dan `fallback_reason`) dicatat di expander **Reasoning & Tool Calls Agent**.
- **Fallback Lokal & Model ML:** Jika API gagal atau *timeout*, sistem otomatis beralih ke router lokal dengan model klasifikasi `.joblib` agar demo tetap berjalan.

## Fitur Utama
- **Chat Agent:** Penanganan sapaan, klarifikasi multi-turn, pembuatan tiket otomatis, dan pengecekan status tiket (`IF-YYYY-NNN`).
- **Ticket Tracker:** Pemantauan daftar tiket beserta tombol **Reset / Hapus Semua Tiket** untuk keperluan demo.
- **Batch Klasifikasi:** Klasifikasi keluhan secara massal menggunakan pipeline lokal `.joblib`.

## Dataset & Model
- **Dataset:** `dataset_if_support_update.xlsx` (400 baris pada sheet `Dataset`, kolom `id`, `text`, `category`).
- **Model Lokal:** `if_support_model.joblib` menggunakan pipeline `scikit-learn` (`TfidfVectorizer` + `LogisticRegression`).

## Contoh Skenario Uji / Demo
1. **Sapaan ringan:** `yow bro` → dibalas ramah tanpa tiket dan tanpa kartu klasifikasi.
2. **Multi-turn state machine:** `AC mati` → agen menanyakan lokasi → lanjut `di lab 3 lantai 2` → digabung menjadi 1 tiket prioritas Tinggi.
3. **Idempotency:** kirim `kamar mandi lantai 4 saintek hancur` dua kali → tetap mengembalikan nomor tiket yang sama.
4. **Cek status:** `cek status IF-2026-001` → menampilkan detail tiket tanpa kartu probabilitas.

## Menjalankan Secara Lokal
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py