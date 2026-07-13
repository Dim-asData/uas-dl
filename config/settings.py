"""Pengaturan runtime umum: retrieval, threshold, scraping, logging, target dataset."""

import logging

# --- Retrieval & jawaban final (CLAUDE.md §3) ---
TOP_K_RETRIEVAL: int = 3
MIN_CONFIDENCE_THRESHOLD: float = 0.3

# --- Scraper ---
SCRAPER_TIMEOUT_MS: int = 30_000
SCRAPER_HEADLESS: bool = True
SCRAPER_USER_AGENT: str = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# --- Target skala dataset (CLAUDE.md §4) ---
TARGET_MIN_ARTICLES: int = 30
TARGET_MAX_ARTICLES: int = 50
TARGET_MIN_QA_PAIRS: int = 100
TARGET_MAX_QA_PAIRS: int = 150

# --- Logging ---
LOG_LEVEL: int = logging.INFO
LOG_FORMAT: str = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging() -> None:
    """Inisialisasi konfigurasi logging global (idempotent).

    Dipanggil sekali di setiap entrypoint (CLI training/evaluasi dan
    aplikasi Streamlit). Modul lain cukup memakai
    ``logging.getLogger(__name__)``.
    """
    logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
