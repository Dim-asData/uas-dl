"""Unit test pemilihan span dan confidence model QA."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from inference.qa_model import QuestionAnsweringModel
from retriever.tfidf_retriever import Context


class _FakeEncoded(dict):
    """BatchEncoding minimal untuk menguji sliding window tanpa model asli."""

    def __init__(self) -> None:
        """Inisialisasi dua window dengan tiga token context per window."""
        super().__init__(
            {
                "input_ids": torch.ones((2, 4), dtype=torch.long),
                "attention_mask": torch.ones((2, 4), dtype=torch.long),
                "offset_mapping": torch.tensor(
                    [
                        [[0, 0], [0, 2], [3, 5], [6, 8]],
                        [[0, 0], [12, 14], [15, 17], [18, 20]],
                    ]
                ),
                "overflow_to_sample_mapping": torch.tensor([0, 0]),
            }
        )

    def sequence_ids(self, _window: int) -> list[int | None]:
        """Tandai token indeks 1â€“3 sebagai token context."""
        return [None, 1, 1, 1]


class _FakeTokenizer:
    """Tokenizer deterministik yang selalu menghasilkan dua window."""

    def __call__(self, *_args: object, **_kwargs: object) -> _FakeEncoded:
        """Kembalikan encoding minimal untuk unit test."""
        return _FakeEncoded()


class _FakeModel:
    """Model logit deterministik untuk memilih satu span per window."""

    def __call__(self, **_inputs: torch.Tensor) -> SimpleNamespace:
        """Kembalikan logit dengan span terbaik ``ab`` dan ``ij``."""
        return SimpleNamespace(
            start_logits=torch.tensor(
                [[-10.0, 8.0, 7.0, 6.0], [-10.0, 9.0, 8.0, 7.0]]
            ),
            end_logits=torch.tensor(
                [[-10.0, 8.0, 7.0, 6.0], [-10.0, 9.0, 8.0, 7.0]]
            ),
        )


def _context() -> Context:
    """Buat context pendek dengan offset yang mudah diverifikasi."""
    return Context(
        article_id="article-1",
        title="Judul",
        content="ab cd ef gh ij kl mn op",
        url="https://example.com/article-1",
        score=1.0,
    )


def test_candidates_for_context_returns_one_span_per_window() -> None:
    """Kombinasi token dalam satu window tidak menjadi kandidat confidence."""
    model = QuestionAnsweringModel()
    model.tokenizer = _FakeTokenizer()
    model.model = _FakeModel()

    candidates = model._candidates_for_context("Pertanyaan", _context())

    assert len(candidates) == 2
    assert [candidate[1] for candidate in candidates] == ["ab", "ij"]


def test_predict_softmaxes_only_best_span_from_each_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confidence kandidat terbaik tidak terdilusi span non-pemenang."""
    model = QuestionAnsweringModel()
    model.tokenizer = object()
    model.model = object()
    contexts = [_context(), _context(), _context()]
    scores = iter([8.5, 7.0, 6.0])

    def fake_candidates(
        _question: str, context: Context
    ) -> list[tuple[float, str, Context]]:
        """Kembalikan satu kandidat terbaik untuk setiap context pada test."""
        return [(next(scores), "jawaban", context)]

    monkeypatch.setattr(model, "_candidates_for_context", fake_candidates)

    prediction = model.predict("Pertanyaan", contexts)

    assert prediction is not None
    assert prediction.answer == "jawaban"
    assert np.isclose(prediction.confidence, 0.7662, atol=0.0001)
    assert prediction.confidence > 0.3
