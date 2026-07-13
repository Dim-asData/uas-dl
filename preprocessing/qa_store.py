"""Manajemen ``qa.csv`` untuk anotasi manual QA (CLAUDE.md §1).

``answer_start`` SELALU dihitung otomatis dari ``content.find(answer)``.
Baris dengan ``answer_start == -1`` tidak boleh pernah masuk CSV.
"""

import logging
from pathlib import Path

import pandas as pd

from config.path import QA_CSV

logger = logging.getLogger(__name__)

QA_COLUMNS: list[str] = ["article_id", "question", "answer", "answer_start"]


def compute_answer_start(content: str, answer: str) -> int:
    """Hitung posisi awal jawaban di dalam content artikel.

    Args:
        content: Isi artikel (hasil cleaning, persis seperti di articles.csv).
        answer: Teks jawaban yang harus merupakan substring persis dari content.

    Returns:
        Indeks karakter awal jawaban, atau ``-1`` jika tidak ditemukan persis.
    """
    return content.find(answer.strip())


class QAStore:
    """Append-only store untuk pasangan QA hasil anotasi manual."""

    def __init__(self, csv_path: Path = QA_CSV) -> None:
        """Inisialisasi store.

        Args:
            csv_path: Lokasi file ``qa.csv``.
        """
        self.csv_path = csv_path

    def append(self, article_id: str, question: str, answer: str, content: str) -> int:
        """Validasi lalu append satu pasangan QA ke CSV.

        Args:
            article_id: ID artikel sumber jawaban.
            question: Pertanyaan yang diketik anotator.
            answer: Teks jawaban (substring persis dari content).
            content: Isi artikel untuk menghitung ``answer_start``.

        Returns:
            Nilai ``answer_start`` yang tersimpan.

        Raises:
            ValueError: Jika question/answer kosong, atau jawaban tidak
                ditemukan persis di content (``answer_start == -1``).
        """
        question = question.strip()
        answer = answer.strip()
        if not question:
            raise ValueError("Pertanyaan tidak boleh kosong.")
        if not answer:
            raise ValueError("Teks jawaban tidak boleh kosong.")

        answer_start = compute_answer_start(content, answer)
        if answer_start == -1:
            raise ValueError(
                "Teks jawaban tidak ditemukan persis di dalam artikel. "
                "Salin jawaban langsung dari isi artikel (perhatikan spasi "
                "dan tanda baca) lalu coba lagi."
            )

        row = pd.DataFrame(
            [
                {
                    "article_id": article_id,
                    "question": question,
                    "answer": answer,
                    "answer_start": answer_start,
                }
            ],
            columns=QA_COLUMNS,
        )
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        header = not self.csv_path.exists()
        row.to_csv(self.csv_path, mode="a", header=header, index=False)
        logger.info(
            "QA pair tersimpan: article_id=%s answer_start=%d", article_id, answer_start
        )
        return answer_start

    def load(self) -> pd.DataFrame:
        """Muat seluruh pasangan QA.

        Returns:
            DataFrame dengan kolom ``QA_COLUMNS`` (``answer_start`` bertipe int);
            DataFrame kosong jika file belum ada.
        """
        if not self.csv_path.exists():
            return pd.DataFrame(columns=QA_COLUMNS)
        df = pd.read_csv(self.csv_path, dtype={"article_id": str}).fillna("")
        df["answer_start"] = df["answer_start"].astype(int)
        return df

    def stats(self) -> tuple[int, int]:
        """Hitung progres anotasi.

        Returns:
            Tuple ``(jumlah_qa_pairs, jumlah_artikel_teranotasi)``.
        """
        df = self.load()
        return len(df), df["article_id"].nunique() if len(df) else 0
