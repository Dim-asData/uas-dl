"""Training package: fine-tuning IndoBERT QA dari articles.csv + qa.csv.

Layer ini tidak melakukan inference dan tidak boleh dipanggil dari
Streamlit (Dependency Rule ARCHITECTURE.md §8). Jalankan sebagai proses
terpisah: ``uv run python -m training.train``.
"""
