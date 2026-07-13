"""Pemuatan dan pemisahan dataset QA untuk training.

Menggabungkan ``qa.csv`` + ``articles.csv`` menjadi contoh SQuAD-style,
memvalidasi posisi jawaban, lalu split 80/20 dengan stratifikasi per artikel
(CLAUDE.md §4).
"""

import logging

import numpy as np
import pandas as pd

from config.training import RANDOM_SEED, VALIDATION_SPLIT
from preprocessing.dataset_builder import DatasetBuilder
from preprocessing.qa_store import QAStore
from training.exceptions import TrainingError

logger = logging.getLogger(__name__)

EXAMPLE_COLUMNS: list[str] = [
    "id",
    "article_id",
    "question",
    "context",
    "answer_text",
    "answer_start",
]


def load_examples(
    builder: DatasetBuilder | None = None, qa_store: QAStore | None = None
) -> pd.DataFrame:
    """Gabungkan qa.csv dengan articles.csv menjadi contoh QA tervalidasi.

    Baris yang jawabannya tidak cocok dengan context pada ``answer_start``
    dicoba diperbaiki via ``context.find(answer)``; jika tetap tidak
    ditemukan, baris di-drop dengan warning.

    Args:
        builder: Sumber artikel (default membaca ``articles.csv``).
        qa_store: Sumber pasangan QA (default membaca ``qa.csv``).

    Returns:
        DataFrame dengan kolom :data:`EXAMPLE_COLUMNS`.

    Raises:
        TrainingError: Jika articles.csv atau qa.csv kosong.
    """
    articles = (builder or DatasetBuilder()).load_articles()
    qa = (qa_store or QAStore()).load()
    if articles.empty:
        raise TrainingError("articles.csv kosong — buat dataset artikel dulu.")
    if qa.empty:
        raise TrainingError("qa.csv kosong — lakukan anotasi QA dulu (tab Anotasi).")

    content_by_id = dict(zip(articles["article_id"], articles["content"]))
    rows: list[dict[str, object]] = []
    dropped = 0
    for i, row in qa.iterrows():
        article_id = str(row["article_id"])
        context = content_by_id.get(article_id)
        if context is None:
            logger.warning("QA baris %d: article_id %s tidak ada — di-drop.", i, article_id)
            dropped += 1
            continue
        answer = str(row["answer"])
        start = int(row["answer_start"])
        if context[start : start + len(answer)] != answer:
            repaired = context.find(answer)
            if repaired == -1:
                logger.warning(
                    "QA baris %d: jawaban tidak ditemukan di context — di-drop.", i
                )
                dropped += 1
                continue
            logger.warning(
                "QA baris %d: answer_start diperbaiki %d → %d.", i, start, repaired
            )
            start = repaired
        rows.append(
            {
                "id": f"{article_id}-{i}",
                "article_id": article_id,
                "question": str(row["question"]),
                "context": context,
                "answer_text": answer,
                "answer_start": start,
            }
        )

    if dropped:
        logger.warning("%d pasangan QA di-drop karena tidak valid.", dropped)
    if not rows:
        raise TrainingError("Tidak ada pasangan QA valid setelah validasi.")
    logger.info("%d contoh QA valid dimuat.", len(rows))
    return pd.DataFrame(rows, columns=EXAMPLE_COLUMNS)


def split_examples(
    examples: pd.DataFrame,
    val_fraction: float = VALIDATION_SPLIT,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split train/validation dengan stratifikasi per artikel.

    Setiap artikel dengan >= 2 contoh mendapat minimal satu wakil di train
    dan satu di validation; artikel dengan satu contoh masuk train
    (CLAUDE.md §4 — bukan random murni).

    Args:
        examples: DataFrame contoh QA dari :func:`load_examples`.
        val_fraction: Porsi validation per artikel (default 0.2).
        seed: Seed RNG agar split deterministik dan reprodusibel.

    Returns:
        Tuple ``(train_df, val_df)``.
    """
    rng = np.random.RandomState(seed)
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []

    for _article_id, group in examples.groupby("article_id", sort=True):
        indices = rng.permutation(len(group))
        shuffled = group.iloc[indices]
        n = len(shuffled)
        if n < 2:
            train_parts.append(shuffled)
            continue
        n_val = int(round(n * val_fraction))
        n_val = min(max(n_val, 1), n - 1)
        val_parts.append(shuffled.iloc[:n_val])
        train_parts.append(shuffled.iloc[n_val:])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = (
        pd.concat(val_parts, ignore_index=True)
        if val_parts
        else pd.DataFrame(columns=EXAMPLE_COLUMNS)
    )
    logger.info(
        "Split dataset: %d train / %d validation (target val %.0f%%).",
        len(train_df),
        len(val_df),
        val_fraction * 100,
    )
    return train_df, val_df


def to_squad_dict(examples: pd.DataFrame) -> dict[str, list]:
    """Konversi DataFrame contoh ke format kolom SQuAD-style.

    Args:
        examples: DataFrame dengan kolom :data:`EXAMPLE_COLUMNS`.

    Returns:
        Dict kolom ``id``, ``question``, ``context``, ``answers`` yang siap
        dibungkus menjadi ``datasets.Dataset``.
    """
    return {
        "id": examples["id"].tolist(),
        "question": examples["question"].tolist(),
        "context": examples["context"].tolist(),
        "answers": [
            {"text": [answer], "answer_start": [int(start)]}
            for answer, start in zip(examples["answer_text"], examples["answer_start"])
        ],
    }
