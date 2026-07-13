"""Pipeline chatbot end-to-end: pertanyaan → retriever → QA → jawaban.

Satu-satunya entry point yang boleh dipanggil layer Streamlit
(Dependency Rule ARCHITECTURE.md §8).
"""

import logging
from dataclasses import dataclass

from config.settings import MIN_CONFIDENCE_THRESHOLD, TOP_K_RETRIEVAL
from inference.qa_model import QuestionAnsweringModel
from preprocessing.dataset_builder import DatasetBuilder
from retriever.tfidf_retriever import Retriever

logger = logging.getLogger(__name__)

FALLBACK_ANSWER: str = (
    "Tidak menemukan jawaban yang cukup yakin untuk pertanyaan tersebut. "
    "Coba ajukan pertanyaan lain yang lebih dekat dengan isi artikel di dataset."
)


@dataclass
class ChatResponse:
    """Jawaban chatbot beserta metadata untuk ditampilkan di UI."""

    question: str
    answer: str
    confidence: float
    found: bool
    source_article_id: str
    source_title: str
    source_url: str
    retrieval_score: float
    is_finetuned: bool


class ChatbotPipeline:
    """Orkestrasi retriever TF-IDF + model QA + threshold confidence."""

    def __init__(self, retriever: Retriever, model: QuestionAnsweringModel) -> None:
        """Inisialisasi pipeline dari komponen yang sudah siap pakai.

        Args:
            retriever: Retriever yang sudah di-fit pada articles.csv.
            model: Model QA yang sudah di-load.
        """
        self.retriever = retriever
        self.model = model

    @classmethod
    def build(cls, builder: DatasetBuilder | None = None) -> "ChatbotPipeline":
        """Bangun pipeline lengkap: load artikel, fit retriever, load model.

        Args:
            builder: Sumber artikel (default membaca ``articles.csv``).

        Returns:
            Pipeline siap menjawab pertanyaan.

        Raises:
            RetrieverError: Jika dataset artikel kosong.
            InferenceError: Jika model gagal dimuat.
        """
        articles = (builder or DatasetBuilder()).load_articles()
        retriever = Retriever()
        retriever.fit(articles)
        model = QuestionAnsweringModel()
        model.load()
        return cls(retriever, model)

    def ask(
        self,
        question: str,
        top_k: int = TOP_K_RETRIEVAL,
        min_confidence: float = MIN_CONFIDENCE_THRESHOLD,
    ) -> ChatResponse:
        """Jawab satu pertanyaan user.

        Args:
            question: Pertanyaan dalam bahasa Indonesia.
            top_k: Jumlah context yang diambil retriever.
            min_confidence: Ambang confidence; di bawah ini chatbot menolak
                menjawab (CLAUDE.md §3).

        Returns:
            :class:`ChatResponse` — ``found=False`` berarti jawaban fallback.
        """
        contexts = self.retriever.search(question, top_k=top_k)
        prediction = self.model.predict(question, contexts)

        if prediction is None or prediction.confidence < min_confidence:
            confidence = prediction.confidence if prediction else 0.0
            logger.info(
                "Confidence %.3f di bawah threshold %.2f — jawaban fallback.",
                confidence,
                min_confidence,
            )
            return ChatResponse(
                question=question,
                answer=FALLBACK_ANSWER,
                confidence=confidence,
                found=False,
                source_article_id="",
                source_title="",
                source_url="",
                retrieval_score=0.0,
                is_finetuned=self.model.is_finetuned,
            )

        return ChatResponse(
            question=question,
            answer=prediction.answer,
            confidence=prediction.confidence,
            found=True,
            source_article_id=prediction.context.article_id,
            source_title=prediction.context.title,
            source_url=prediction.context.url,
            retrieval_score=prediction.context.score,
            is_finetuned=self.model.is_finetuned,
        )
