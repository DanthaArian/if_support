# IF-Support AI

IF-Support AI adalah aplikasi klasifikasi otomatis pertanyaan dan keluhan mahasiswa Teknik Informatika UIN Sunan Gunung Djati Bandung. Aplikasi menyediakan prediksi kategori layanan, confidence score, distribusi probabilitas, dan arahan tindak lanjut.

## Kategori layanan

1. Akademik & Kurikulum
2. Fasilitas & Sarana Prasarana
3. Laboratorium & Praktikum
4. Organisasi & Kemahasiswaan

## Arsitektur Hybrid Tool-Calling Agent

IF-Support AI menggabungkan Gemini API sebagai orchestrator percakapan dengan model lokal TF-IDF + Logistic Regression. Agent dapat memanggil empat tool nyata: `classify_complaint`, `create_ticket`, `check_ticket_status`, dan `search_similar_cases`. Jika API key kosong atau API gagal, aplikasi otomatis memakai fallback lokal agar demo tetap berjalan.

## Dataset dan model

Dataset `dataset_if_support_update.xlsx` memiliki 400 baris pada sheet `Dataset` dengan kolom `id`, `text`, dan `category`. Model disimpan sebagai `if_support_model.joblib` dan menggunakan pipeline scikit-learn: `TfidfVectorizer` untuk ekstraksi fitur teks dan `LogisticRegression` untuk klasifikasi.

## Menjalankan secara lokal

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit, biasanya `http://localhost:8501`.

Salin `.env.example` menjadi `.env`, lalu isi `GEMINI_API_KEY`. Untuk Streamlit Community Cloud, tambahkan `GEMINI_API_KEY = "..."` pada Settings → Secrets.

## Demo online

Link demo Streamlit Community Cloud: **tambahkan URL deployment di sini**.

## Deploy ke Streamlit Community Cloud

Push repository ini ke GitHub, buka [share.streamlit.io](https://share.streamlit.io), pilih repository dan branch, lalu atur file utama menjadi `app.py`. Streamlit Cloud akan menginstal dependency dari `requirements.txt`.
