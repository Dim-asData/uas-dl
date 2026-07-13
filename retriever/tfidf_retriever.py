"""TF-IDF retriever di level artikel utuh (CLAUDE.md §5).

Sliding window pada tokenisasi QA sudah menangani artikel panjang, sehingga
retrieval tidak perlu granularitas per-paragraf.
"""

import logging
from dataclasses import dataclass

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from config.settings import TOP_K_RETRIEVAL
from retriever.exceptions import RetrieverError

logger = logging.getLogger(__name__)


@dataclass
class Context:
    """Satu kandidat context hasil retrieval."""

    article_id: str
    title: str
    content: str
    url: str
    score: float


class Retriever:
    """TF-IDF similarity search terhadap kumpulan artikel.

    Responsibility (ARCHITECTURE.md §10): ``fit()`` dan ``search()``.
    """

    def __init__(self) -> None:
        """Inisialisasi retriever dalam keadaan belum ter-fit."""
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._articles: pd.DataFrame | None = None

    def fit(self, articles: pd.DataFrame) -> None:
        """Bangun index TF-IDF dari DataFrame artikel.

        Dokumen yang di-index adalah gabungan ``title`` + ``content`` agar
        pertanyaan yang menyebut judul tetap tertangkap.

        Args:
            articles: DataFrame dengan kolom ``article_id``, ``title``,
                ``content``, ``url``.

        Raises:
            RetrieverError: Jika DataFrame kosong.
        """
        if articles.empty:
            raise RetrieverError(
                "Dataset artikel kosong — buat dataset dulu sebelum fit retriever."
            )
        documents = (
            articles["title"].fillna("") + "\n" + articles["content"].fillna("")
        ).tolist()
        self._vectorizer = TfidfVectorizer(lowercase=True)
        self._matrix = self._vectorizer.fit_transform(documents)
        self._articles = articles.reset_index(drop=True)
        logger.info("Retriever ter-fit pada %d artikel.", len(articles))

    def search(self, question: str, top_k: int = TOP_K_RETRIEVAL) -> list[Context]:
        """Cari top-k artikel paling relevan terhadap pertanyaan.

        Args:
            question: Pertanyaan user.
            top_k: Jumlah context yang dikembalikan (default dari config).

        Returns:
            Daftar :class:`Context` terurut skor cosine similarity menurun.

        Raises:
            RetrieverError: Jika retriever belum di-fit.
        """
        if self._vectorizer is None or self._articles is None:
            raise RetrieverError("Retriever belum di-fit — panggil fit() dulu.")

        query_vector = self._vectorizer.transform([question])
        scores = linear_kernel(query_vector, self._matrix).ravel()
        k = min(top_k, len(self._articles))
        top_indices = scores.argsort()[::-1][:k]

        contexts = [
            Context(
                article_id=str(self._articles.at[i, "article_id"]),
                title=str(self._articles.at[i, "title"]),
                content=str(self._articles.at[i, "content"]),
                url=str(self._articles.at[i, "url"]),
                score=float(scores[i]),
            )
            for i in top_indices
        ]
        logger.info(
            "Retrieval '%s' → %s",
            question,
            [(c.article_id, round(c.score, 3)) for c in contexts],
        )
        return contexts
