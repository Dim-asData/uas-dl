"""Definisi seluruh path proyek.

Semua modul lain wajib mengimpor path dari file ini — tidak boleh ada
hardcode path di luar folder ``config/``.
"""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# --- Data ---
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_HTML_DIR: Path = DATA_DIR / "raw" / "html"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"
ARTICLES_CSV: Path = PROCESSED_DIR / "articles.csv"
QA_CSV: Path = PROCESSED_DIR / "qa.csv"

# --- Model artefacts ---
MODELS_DIR: Path = PROJECT_ROOT / "models"
CHECKPOINTS_DIR: Path = MODELS_DIR / "checkpoints"
BEST_MODEL_DIR: Path = MODELS_DIR / "best_model"

# --- Training / evaluation reports ---
TRAINING_LOG_JSON: Path = MODELS_DIR / "training_log.json"
EVAL_RESULTS_JSON: Path = MODELS_DIR / "eval_results.json"
EVAL_PREDICTIONS_CSV: Path = MODELS_DIR / "eval_predictions.csv"
METRICS_HISTORY_JSON: Path = MODELS_DIR / "metrics_history.json"


def ensure_directories() -> None:
    """Buat seluruh direktori data dan model jika belum ada."""
    for directory in (
        RAW_HTML_DIR,
        INTERIM_DIR,
        PROCESSED_DIR,
        CHECKPOINTS_DIR,
        MODELS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
