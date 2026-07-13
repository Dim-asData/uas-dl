"""Entrypoint CLI evaluasi model QA terhadap validation set.

Jalankan dari root proyek SETELAH training:

    uv run python -m evaluation.evaluate_model

Menghasilkan:
- ``models/eval_results.json``      : EM/F1 best model
- ``models/eval_predictions.csv``   : prediksi vs gold per contoh
- ``models/metrics_history.json``   : EM/F1 per checkpoint epoch (kurva)

Catatan: split validation direkonstruksi dengan seed yang sama dengan
training — qa.csv tidak boleh berubah di antara training dan evaluasi.
"""

import json
import logging
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from config.model import MODEL_NAME
from config.path import (
    BEST_MODEL_DIR,
    EVAL_PREDICTIONS_CSV,
    EVAL_RESULTS_JSON,
    METRICS_HISTORY_JSON,
)
from config.settings import configure_logging
from config.training import EVAL_BATCH_SIZE
from evaluation.metrics import compute_em_f1, postprocess_qa_predictions
from training.data import load_examples, split_examples, to_squad_dict
from training.tokenization import prepare_validation_features
from training.trainer import checkpoint_dirs

logger = logging.getLogger(__name__)


def predict_logits(
    model: AutoModelForQuestionAnswering,
    features: Dataset,
    batch_size: int = EVAL_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Jalankan forward pass batch untuk seluruh feature validasi.

    Args:
        model: Model QA yang sudah dimuat.
        features: Dataset feature dari :func:`prepare_validation_features`.
        batch_size: Ukuran batch inference.

    Returns:
        Tuple ``(start_logits, end_logits)`` shape ``(n_features, seq_len)``.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    input_keys = [
        key
        for key in ("input_ids", "attention_mask", "token_type_ids")
        if key in features.column_names
    ]
    start_chunks: list[np.ndarray] = []
    end_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for begin in range(0, len(features), batch_size):
            batch = features[begin : begin + batch_size]
            inputs = {
                key: torch.tensor(batch[key], device=device) for key in input_keys
            }
            outputs = model(**inputs)
            start_chunks.append(outputs.start_logits.cpu().numpy())
            end_chunks.append(outputs.end_logits.cpu().numpy())
    return np.concatenate(start_chunks), np.concatenate(end_chunks)


def evaluate_model_dir(
    model_dir: Path, examples_df: pd.DataFrame
) -> tuple[dict[str, float], dict[str, str]]:
    """Evaluasi satu direktori model terhadap contoh validasi.

    Args:
        model_dir: Folder model (best_model atau checkpoint epoch).
        examples_df: DataFrame contoh validasi.

    Returns:
        Tuple ``(metrics, predictions)`` — EM/F1 dan teks prediksi per id.
    """
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForQuestionAnswering.from_pretrained(str(model_dir))

    dataset = Dataset.from_dict(to_squad_dict(examples_df))
    features = dataset.map(
        partial(prepare_validation_features, tokenizer=tokenizer),
        batched=True,
        remove_columns=dataset.column_names,
    )
    start_logits, end_logits = predict_logits(model, features)

    examples = [
        {"id": row["id"], "context": row["context"]}
        for _, row in examples_df.iterrows()
    ]
    feature_dicts = [
        {"example_id": ex_id, "offset_mapping": offsets}
        for ex_id, offsets in zip(features["example_id"], features["offset_mapping"])
    ]
    predictions = postprocess_qa_predictions(
        examples, feature_dicts, start_logits, end_logits
    )
    references = {row["id"]: row["answer_text"] for _, row in examples_df.iterrows()}
    metrics = compute_em_f1(predictions, references)
    return metrics, predictions


def main() -> None:
    """Evaluasi best model + seluruh checkpoint epoch, simpan laporan."""
    configure_logging()

    if not BEST_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"{BEST_MODEL_DIR} tidak ditemukan — jalankan training dulu: "
            "uv run python -m training.train"
        )

    examples = load_examples()
    _train_df, val_df = split_examples(examples)
    logger.info("Evaluasi pada %d contoh validasi.", len(val_df))

    # --- Best model ---
    metrics, predictions = evaluate_model_dir(BEST_MODEL_DIR, val_df)
    logger.info(
        "Best model: EM=%.2f F1=%.2f", metrics["exact_match"], metrics["f1"]
    )
    EVAL_RESULTS_JSON.write_text(
        json.dumps(
            {
                "model_dir": str(BEST_MODEL_DIR),
                "base_checkpoint": MODEL_NAME,
                "n_validation_examples": len(val_df),
                **metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    predictions_df = pd.DataFrame(
        {
            "id": val_df["id"],
            "article_id": val_df["article_id"],
            "question": val_df["question"],
            "gold_answer": val_df["answer_text"],
            "predicted_answer": [predictions.get(i, "") for i in val_df["id"]],
        }
    )
    predictions_df["exact_match"] = (
        predictions_df["gold_answer"].str.strip()
        == predictions_df["predicted_answer"].str.strip()
    )
    predictions_df.to_csv(EVAL_PREDICTIONS_CSV, index=False)
    logger.info("Prediksi tersimpan di %s", EVAL_PREDICTIONS_CSV)

    # --- Kurva EM/F1 per epoch ---
    history: list[dict[str, float]] = []
    for checkpoint in checkpoint_dirs():
        epoch = int(checkpoint.name.split("_")[-1])
        epoch_metrics, _ = evaluate_model_dir(checkpoint, val_df)
        history.append({"epoch": epoch, **epoch_metrics})
        logger.info(
            "Epoch %02d: EM=%.2f F1=%.2f",
            epoch,
            epoch_metrics["exact_match"],
            epoch_metrics["f1"],
        )
    if history:
        METRICS_HISTORY_JSON.write_text(json.dumps(history, indent=2), encoding="utf-8")
        logger.info("Kurva EM/F1 tersimpan di %s", METRICS_HISTORY_JSON)
    else:
        logger.warning("Tidak ada checkpoint epoch_* — kurva EM/F1 dilewati.")


if __name__ == "__main__":
    main()
