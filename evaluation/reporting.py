"""Loader hasil training/evaluasi untuk ditampilkan di tab Evaluasi Streamlit.

Layer UI hanya memanggil fungsi-fungsi baca di sini — tidak ada logika ML
di Streamlit (ARCHITECTURE.md §3).
"""

import json
import logging

import pandas as pd

from config.path import (
    EVAL_PREDICTIONS_CSV,
    EVAL_RESULTS_JSON,
    METRICS_HISTORY_JSON,
    TRAINING_LOG_JSON,
)

logger = logging.getLogger(__name__)


def load_training_history() -> pd.DataFrame:
    """Muat kurva loss per epoch dari log training.

    Returns:
        DataFrame berkolom ``epoch``, ``training_loss``, ``validation_loss``
        (kosong jika log belum ada).
    """
    if not TRAINING_LOG_JSON.exists():
        return pd.DataFrame(columns=["epoch", "training_loss", "validation_loss"])

    log_history = json.loads(TRAINING_LOG_JSON.read_text(encoding="utf-8"))
    train_loss: dict[int, float] = {}
    val_loss: dict[int, float] = {}
    for entry in log_history:
        epoch = entry.get("epoch")
        if epoch is None:
            continue
        epoch_int = int(round(epoch))
        if "loss" in entry:
            train_loss[epoch_int] = float(entry["loss"])
        if "eval_loss" in entry:
            val_loss[epoch_int] = float(entry["eval_loss"])

    epochs = sorted(set(train_loss) | set(val_loss))
    return pd.DataFrame(
        {
            "epoch": epochs,
            "training_loss": [train_loss.get(e) for e in epochs],
            "validation_loss": [val_loss.get(e) for e in epochs],
        }
    )


def load_eval_results() -> dict | None:
    """Muat ringkasan EM/F1 best model.

    Returns:
        Dict hasil evaluasi, atau ``None`` jika evaluasi belum dijalankan.
    """
    if not EVAL_RESULTS_JSON.exists():
        return None
    return json.loads(EVAL_RESULTS_JSON.read_text(encoding="utf-8"))


def load_eval_predictions() -> pd.DataFrame:
    """Muat tabel prediksi vs gold answer per contoh validasi.

    Returns:
        DataFrame prediksi (kosong jika file belum ada).
    """
    if not EVAL_PREDICTIONS_CSV.exists():
        return pd.DataFrame()
    return pd.read_csv(EVAL_PREDICTIONS_CSV)


def load_metrics_history() -> pd.DataFrame:
    """Muat kurva EM/F1 per epoch.

    Returns:
        DataFrame berkolom ``epoch``, ``exact_match``, ``f1``
        (kosong jika belum ada).
    """
    if not METRICS_HISTORY_JSON.exists():
        return pd.DataFrame(columns=["epoch", "exact_match", "f1"])
    history = json.loads(METRICS_HISTORY_JSON.read_text(encoding="utf-8"))
    return pd.DataFrame(history)
