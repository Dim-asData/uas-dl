"""Entrypoint CLI fine-tuning IndoBERT QA.

Jalankan dari root proyek:

    uv run python -m training.train

Proses ini terpisah dari Streamlit (Dependency Rule ARCHITECTURE.md §8).
"""

import logging
from functools import partial

from datasets import Dataset
from transformers import set_seed

from config.path import ensure_directories
from config.settings import TARGET_MIN_QA_PAIRS, configure_logging
from config.training import RANDOM_SEED
from training.data import load_examples, split_examples, to_squad_dict
from training.exceptions import TrainingError
from training.tokenization import prepare_train_features
from training.trainer import QATrainer

logger = logging.getLogger(__name__)

def main() -> None:
    """Jalankan pipeline training lengkap: load → split → tokenize → train."""
    configure_logging()
    ensure_directories()
    set_seed(RANDOM_SEED)

    examples = load_examples()
    if len(examples) < TARGET_MIN_QA_PAIRS:
        raise TrainingError(
            f"Hanya ada {len(examples)} contoh QA — target minimal "
            f"{TARGET_MIN_QA_PAIRS} untuk fine-tuning yang layak. Tambah anotasi "
            "manual dulu di tab Anotasi."
        )
    train_df, val_df = split_examples(examples)
    if val_df.empty:
        raise TrainingError(
            "Validation set kosong — tambah artikel dengan >= 2 pasangan QA."
        )

    qa_trainer = QATrainer()
    tokenize = partial(prepare_train_features, tokenizer=qa_trainer.tokenizer)

    train_dataset = Dataset.from_dict(to_squad_dict(train_df))
    val_dataset = Dataset.from_dict(to_squad_dict(val_df))
    train_features = train_dataset.map(
        tokenize, batched=True, remove_columns=train_dataset.column_names
    )
    val_features = val_dataset.map(
        tokenize, batched=True, remove_columns=val_dataset.column_names
    )
    logger.info(
        "Sliding window: %d contoh train → %d features; %d contoh val → %d features.",
        len(train_df),
        len(train_features),
        len(val_df),
        len(val_features),
    )

    qa_trainer.train(train_features, val_features)
    logger.info(
        "Training selesai. Lanjutkan dengan: uv run python -m evaluation.evaluate_model"
    )


if __name__ == "__main__":
    main()
