"""Postprocessing prediksi span QA dan perhitungan EM/F1.

Postprocessing mengikuti pola resmi HuggingFace SQuAD: kandidat span diambil
dari ``n_best`` kombinasi start/end logit setiap window, lalu dipilih skor
tertinggi antar seluruh window milik satu contoh.

Perhitungan metrik memakai HuggingFace Evaluate (``squad``); jika metrik hub
tidak dapat dimuat (mis. offline), tersedia fallback lokal SQuAD-style.
"""

import collections
import logging
import re
import string

import numpy as np

from config.model import MAX_ANSWER_LENGTH_TOKENS, N_BEST_SIZE

logger = logging.getLogger(__name__)


def postprocess_qa_predictions(
    examples: list[dict],
    features: list[dict],
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    n_best_size: int = N_BEST_SIZE,
    max_answer_length: int = MAX_ANSWER_LENGTH_TOKENS,
) -> dict[str, str]:
    """Petakan logits per-feature kembali menjadi teks jawaban per-contoh.

    Args:
        examples: List contoh dengan key ``id`` dan ``context``.
        features: List feature validasi dengan ``example_id`` dan
            ``offset_mapping`` (offset non-context bernilai None).
        start_logits: Array logits posisi start, shape ``(n_features, seq_len)``.
        end_logits: Array logits posisi end, shape ``(n_features, seq_len)``.
        n_best_size: Jumlah kandidat indeks start/end per window.
        max_answer_length: Panjang maksimum span jawaban (dalam token).

    Returns:
        Dict ``example_id → teks jawaban prediksi`` (string kosong jika tidak
        ada span valid).
    """
    features_per_example: dict[str, list[int]] = collections.defaultdict(list)
    for i, feature in enumerate(features):
        features_per_example[feature["example_id"]].append(i)

    predictions: dict[str, str] = {}
    for example in examples:
        example_id = example["id"]
        context = example["context"]
        best_score = -np.inf
        best_text = ""

        for feature_index in features_per_example[example_id]:
            offsets = features[feature_index]["offset_mapping"]
            start_logit = start_logits[feature_index]
            end_logit = end_logits[feature_index]
            start_indexes = np.argsort(start_logit)[-n_best_size:][::-1]
            end_indexes = np.argsort(end_logit)[-n_best_size:][::-1]

            for start_index in start_indexes:
                for end_index in end_indexes:
                    if (
                        start_index >= len(offsets)
                        or end_index >= len(offsets)
                        or offsets[start_index] is None
                        or offsets[end_index] is None
                    ):
                        continue
                    if (
                        end_index < start_index
                        or end_index - start_index + 1 > max_answer_length
                    ):
                        continue
                    score = float(start_logit[start_index] + end_logit[end_index])
                    if score > best_score:
                        best_score = score
                        best_text = context[
                            offsets[start_index][0] : offsets[end_index][1]
                        ]

        predictions[example_id] = best_text
    return predictions


def compute_em_f1(
    predictions: dict[str, str], references: dict[str, str]
) -> dict[str, float]:
    """Hitung Exact Match dan F1 (skala 0–100).

    Args:
        predictions: Dict ``example_id → jawaban prediksi``.
        references: Dict ``example_id → jawaban gold``.

    Returns:
        Dict ``{"exact_match": float, "f1": float}``.
    """
    try:
        return _compute_with_evaluate(predictions, references)
    except Exception as exc:  # noqa: BLE001 - fallback offline
        logger.warning(
            "Metrik HuggingFace Evaluate gagal dimuat (%s) — memakai "
            "implementasi lokal SQuAD-style.",
            exc,
        )
        return _compute_local(predictions, references)


def _compute_with_evaluate(
    predictions: dict[str, str], references: dict[str, str]
) -> dict[str, float]:
    """Hitung EM/F1 via ``evaluate.load('squad')``."""
    import evaluate

    metric = evaluate.load("squad")
    formatted_predictions = [
        {"id": example_id, "prediction_text": text}
        for example_id, text in predictions.items()
    ]
    formatted_references = [
        {"id": example_id, "answers": {"text": [text], "answer_start": [0]}}
        for example_id, text in references.items()
    ]
    result = metric.compute(
        predictions=formatted_predictions, references=formatted_references
    )
    return {"exact_match": float(result["exact_match"]), "f1": float(result["f1"])}


def _normalize_text(text: str) -> str:
    """Normalisasi SQuAD-style: lowercase, buang tanda baca, rapikan spasi."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    return re.sub(r"\s+", " ", text).strip()


def _compute_local(
    predictions: dict[str, str], references: dict[str, str]
) -> dict[str, float]:
    """Implementasi lokal EM/F1 SQuAD-style (fallback offline)."""
    em_scores: list[float] = []
    f1_scores: list[float] = []
    for example_id, gold in references.items():
        pred = _normalize_text(predictions.get(example_id, ""))
        gold_norm = _normalize_text(gold)
        em_scores.append(float(pred == gold_norm))

        pred_tokens = pred.split()
        gold_tokens = gold_norm.split()
        common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
        n_common = sum(common.values())
        if n_common == 0:
            f1_scores.append(0.0)
            continue
        precision = n_common / len(pred_tokens)
        recall = n_common / len(gold_tokens)
        f1_scores.append(2 * precision * recall / (precision + recall))

    n = max(len(references), 1)
    return {
        "exact_match": 100.0 * sum(em_scores) / n,
        "f1": 100.0 * sum(f1_scores) / n,
    }
