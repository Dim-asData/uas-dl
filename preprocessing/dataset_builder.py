"""Manajemen ``articles.csv``: simpan (append + dedupe) dan load.

Data hanya mengalir satu arah (ARCHITECTURE.md §7) — artikel baru
di-append, artikel lama tidak pernah dimodifikasi.
"""

import logging
from pathlib import Path

import pandas as pd

from config.path import ARTICLES_CSV
from preprocessing.article import Article

logger = logging.getLogger(__name__)


class DatasetBuilder:
    """Simpan dan muat dataset artikel.

    Responsibility (ARCHITECTURE.md §10): ``save_articles()`` dan
    ``load_articles()``.
    """

    def __init__(self, csv_path: Path = ARTICLES_CSV) -> None:
        """Inisialisasi builder.

        Args:
            csv_path: Lokasi file ``articles.csv``.
        """
        self.csv_path = csv_path

    def save_articles(self, articles: list[Article]) -> int:
        """Append artikel baru ke CSV, lewati article_id yang sudah ada.

        Args:
            articles: Daftar artikel hasil preprocessing.

        Returns:
            Jumlah artikel baru yang benar-benar tersimpan.
        """
        existing = self.load_articles()
        known_ids = set(existing["article_id"].astype(str))
        new_rows = [a.to_dict() for a in articles if a.article_id not in known_ids]
        skipped = len(articles) - len(new_rows)
        if skipped:
            logger.info("%d artikel dilewati karena sudah ada di dataset.", skipped)
        if not new_rows:
            return 0

        combined = pd.concat(
            [existing, pd.DataFrame(new_rows, columns=Article.columns())],
            ignore_index=True,
        )
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(self.csv_path, index=False)
        logger.info(
            "%d artikel baru tersimpan (total %d) di %s",
            len(new_rows),
            len(combined),
            self.csv_path,
        )
        return len(new_rows)

    def load_articles(self) -> pd.DataFrame:
        """Muat seluruh artikel dari CSV.

        Returns:
            DataFrame dengan kolom sesuai skema ``articles.csv``;
            DataFrame kosong (dengan kolom lengkap) jika file belum ada.
        """
        if not self.csv_path.exists():
            return pd.DataFrame(columns=Article.columns())
        df = pd.read_csv(self.csv_path, dtype=str).fillna("")
        return df
