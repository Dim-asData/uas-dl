"""Model QA IndoBERT untuk inference dengan sliding window.

Pemilihan jawaban final (CLAUDE.md §3): untuk SETIAP context dan SETIAP
window hasil sliding, kandidat span dinilai dengan ``start_logit +
end_logit``; jawaban final adalah kandidat skor tertinggi di antara seluruh
context/window, dan confidence adalah softmax skor kandidat (0–1).
"""

import logging
from dataclasses import dataclass

import numpy as np
import torch

from config.model import (
    DOC_STRIDE,
    MAX_ANSWER_LENGTH_TOKENS,
    MAX_LENGTH,
    MODEL_NAME,
    N_BEST_SIZE,
    NUM_QA_LABELS,
)
from config.path import BEST_MODEL_DIR
from inference.exceptions import InferenceError
from retriever.tfidf_retriever import Context

logger = logging.getLogger(__name__)


@dataclass
class SpanPrediction:
    """Jawaban terpilih beserta skor dan context asalnya."""

    answer: str
    confidence: float
    raw_score: float
    context: Context


class QuestionAnsweringModel:
    """Load model QA dan prediksi span jawaban dari daftar context.

    Responsibility (ARCHITECTURE.md §10): ``load()`` dan ``predict()``.
    """

    def __init__(self) -> None:
        """Inisialisasi model dalam keadaan belum termuat."""
        self.tokenizer = None
        self.model = None
        self.is_finetuned: bool = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(self) -> None:
        """Muat model terbaik hasil fine-tuning.

        Jika ``models/best_model/`` belum ada, fallback ke checkpoint dasar
        IndoBERT dengan WARNING — head QA belum terlatih sehingga jawaban
        belum bermakna sampai training dijalankan.

        Raises:
            InferenceError: Jika model gagal dimuat sama sekali.
        """
        from transformers import AutoConfig, AutoModelForQuestionAnswering, AutoTokenizer

        if BEST_MODEL_DIR.exists():
            source = str(BEST_MODEL_DIR)
            self.is_finetuned = True
        else:
            source = MODEL_NAME
            self.is_finetuned = False
            logger.warning(
                "models/best_model/ belum ada — memakai checkpoint dasar %s. "
                "Head QA belum terlatih; jalankan training dulu.",
                MODEL_NAME,
            )
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(source)
            # num_labels di-set via config agar id2label bawaan hub (5 kelas
            # warisan IndoNLU) ikut tergantikan oleh 2 label start/end.
            config = AutoConfig.from_pretrained(source)
            config.num_labels = NUM_QA_LABELS
            self.model = AutoModelForQuestionAnswering.from_pretrained(
                source, config=config
            )
        except Exception as exc:  # noqa: BLE001 - dibungkus jadi InferenceError
            raise InferenceError(f"Gagal memuat model dari {source}: {exc}") from exc
        self.model.to(self.device)
        self.model.eval()
        logger.info("Model QA termuat dari %s (device=%s).", source, self.device)

    def predict(self, question: str, contexts: list[Context]) -> SpanPrediction | None:
        """Prediksi jawaban terbaik dari seluruh context dan window.

        Args:
            question: Pertanyaan user.
            contexts: Top-k context dari retriever.

        Returns:
            :class:`SpanPrediction` terbaik, atau ``None`` jika tidak ada
            span valid sama sekali.

        Raises:
            InferenceError: Jika model belum dimuat.
        """
        if self.model is None or self.tokenizer is None:
            raise InferenceError("Model belum dimuat — panggil load() dulu.")

        window_candidates: list[tuple[float, str, Context]] = []
        for context in contexts:
            window_candidates.extend(self._candidates_for_context(question, context))
        if not window_candidates:
            logger.info("Tidak ada kandidat span valid untuk: %s", question)
            return None

        scores = np.array([score for score, _, _ in window_candidates])
        probabilities = _softmax(scores)
        best_index = int(scores.argmax())
        best_score, best_text, best_context = window_candidates[best_index]
        prediction = SpanPrediction(
            answer=best_text,
            confidence=float(probabilities[best_index]),
            raw_score=float(best_score),
            context=best_context,
        )
        logger.info(
            "Prediksi: '%s' (confidence=%.3f, artikel=%s, window=%d)",
            prediction.answer,
            prediction.confidence,
            best_context.article_id,
            len(window_candidates),
        )
        return prediction

    def _candidates_for_context(
        self, question: str, context: Context
    ) -> list[tuple[float, str, Context]]:
        """Kumpulkan tepat satu span terbaik dari setiap window satu context.

        Args:
            question: Pertanyaan user.
            context: Satu context hasil retrieval.

        Returns:
            List tuple ``(raw_score, answer_text, context)``. Setiap window
            menyumbang maksimal satu kandidat agar confidence tidak terdilusi
            oleh kombinasi start/end dari window yang sama.
        """
        encoded = self.tokenizer(
            question.lstrip(),
            context.content,
            max_length=MAX_LENGTH,
            stride=DOC_STRIDE,
            truncation="only_second",
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_tensors="pt",
        )
        offset_mapping = encoded.pop("offset_mapping")
        encoded.pop("overflow_to_sample_mapping", None)
        attention_masks = encoded["attention_mask"].cpu().numpy()
        inputs = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
        all_start_logits = outputs.start_logits.cpu().numpy()
        all_end_logits = outputs.end_logits.cpu().numpy()

        window_candidates: list[tuple[float, str, Context]] = []
        n_windows = all_start_logits.shape[0]
        for window in range(n_windows):
            sequence_ids = encoded.sequence_ids(window)
            offsets = offset_mapping[window].tolist()
            start_logits = all_start_logits[window]
            end_logits = all_end_logits[window]
            valid_context_mask = np.array(
                [
                    attention_masks[window][token_index] == 1
                    and sequence_id == 1
                    for token_index, sequence_id in enumerate(sequence_ids)
                ],
                dtype=bool,
            )
            masked_start_logits = np.where(valid_context_mask, start_logits, -np.inf)
            masked_end_logits = np.where(valid_context_mask, end_logits, -np.inf)
            start_indexes = np.argsort(masked_start_logits)[-N_BEST_SIZE:][::-1]
            end_indexes = np.argsort(masked_end_logits)[-N_BEST_SIZE:][::-1]

            span_candidates: list[tuple[float, str, Context]] = []
            for start_index in start_indexes:
                if not valid_context_mask[start_index]:
                    continue
                for end_index in end_indexes:
                    if not valid_context_mask[end_index]:
                        continue
                    if (
                        end_index < start_index
                        or end_index - start_index + 1 > MAX_ANSWER_LENGTH_TOKENS
                    ):
                        continue
                    text = context.content[
                        offsets[start_index][0] : offsets[end_index][1]
                    ].strip()
                    if not text:
                        continue
                    score = float(start_logits[start_index] + end_logits[end_index])
                    span_candidates.append((score, text, context))
            if span_candidates:
                window_candidates.append(max(span_candidates, key=lambda item: item[0]))
        return window_candidates


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Softmax numerik stabil untuk normalisasi confidence 0–1."""
    shifted = scores - scores.max()
    exponents = np.exp(shifted)
    return exponents / exponents.sum()
