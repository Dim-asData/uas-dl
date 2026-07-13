# Chatbot QA Berita Indonesia

Proyek UAS Deep Learning: fine-tuning **IndoBERT** (`indobenchmark/indobert-base-p1`)
untuk Question Answering pada artikel berita Kompas, dengan retriever **TF-IDF**
dan UI **Streamlit**.

Dokumen perencanaan: [PROJECT.md](PROJECT.md), [ARCHITECTURE.md](ARCHITECTURE.md),
[CLAUDE.md](CLAUDE.md).

## Setup

```bash
uv sync
uv run playwright install chromium
```

## Menjalankan Aplikasi

```bash
uv run streamlit run app/streamlit_app.py
```

## Alur Kerja

1. **Tab Dataset** — tempel URL artikel Kompas (bisa banyak, satu per baris).
   HTML mentah disimpan ke `data/raw/html/`, hasil bersih ke
   `data/processed/articles.csv`. Target: 30–50 artikel dari ≥ 3 kategori.
2. **Tab Anotasi** — pilih artikel, ketik pertanyaan, salin jawaban **persis**
   dari isi artikel. `answer_start` dihitung otomatis dan divalidasi sebelum
   masuk `data/processed/qa.csv`. Target: ≥ 3 pertanyaan per artikel
   (100–150 QA pairs total).
3. **Training** (proses terpisah, di luar Streamlit):

   ```bash
   uv run python -m training.train
   ```

   Checkpoint per epoch di `models/checkpoints/epoch_XX/`, model terbaik
   (validation loss terendah, early stopping) di `models/best_model/`.
4. **Evaluasi**:

   ```bash
   uv run python -m evaluation.evaluate_model
   ```

   Menghasilkan EM/F1 + tabel prediksi + kurva per epoch, otomatis tampil
   di **tab Evaluasi** Streamlit.
5. **Tab Chatbot** — pertanyaan dijawab via TF-IDF retriever (top-3 artikel)
   → IndoBERT QA (sliding window 384/128) → jawaban dengan confidence
   tertinggi; di bawah threshold 0.3 chatbot menolak menjawab.

## Struktur Modul

| Folder | Tanggung jawab |
|---|---|
| `config/` | Semua path, hyperparameter, dan konstanta |
| `scraper/` | Download HTML mentah (Playwright) |
| `preprocessing/` | Parsing, cleaning, articles.csv, qa.csv |
| `retriever/` | TF-IDF top-k similarity search |
| `training/` | Fine-tuning IndoBERT QA (HF Trainer) |
| `evaluation/` | EM, F1, kurva loss, laporan |
| `inference/` | Load best model, prediksi + confidence |
| `app/` | UI Streamlit (tanpa logika ML) |
| `tests/` | Unit test (pytest) |

## Test

```bash
uv run pytest tests -q
```
