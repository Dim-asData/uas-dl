"""Orkestrasi dataset pipeline: URL → HTML → parse → clean → articles.csv.

Mengikuti alur ARCHITECTURE.md §4. Layer UI (Streamlit) cukup memanggil
:meth:`DatasetPipeline.run` dan menampilkan progres via callback.
"""

import logging
from collections.abc import Callable

from preprocessing.article import Article
from preprocessing.cleaner import TextCleaner
from preprocessing.dataset_builder import DatasetBuilder
from preprocessing.parser import ArticleParser
from scraper.news_scraper import NewsScraper, article_id_from_url, normalize_kompas_url

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str], None]


class DatasetPipeline:
    """Jalankan pipeline lengkap dari URL sampai record artikel tersimpan."""

    def __init__(
        self,
        scraper: NewsScraper | None = None,
        cleaner: TextCleaner | None = None,
        builder: DatasetBuilder | None = None,
    ) -> None:
        """Inisialisasi pipeline dengan komponen default bila tidak diberikan.

        Args:
            scraper: Downloader HTML (default :class:`NewsScraper`).
            cleaner: Pembersih teks (default :class:`TextCleaner`).
            builder: Penyimpan dataset (default :class:`DatasetBuilder`).
        """
        self.scraper = scraper or NewsScraper()
        self.cleaner = cleaner or TextCleaner()
        self.builder = builder or DatasetBuilder()

    def run(self, url: str, on_step: ProgressCallback | None = None) -> Article:
        """Proses satu URL menjadi record artikel dan simpan ke dataset.

        Args:
            url: URL artikel berita Kompas.
            on_step: Callback opsional untuk menampilkan progres per tahap.

        Returns:
            :class:`Article` yang sudah bersih dan tersimpan di articles.csv.

        Raises:
            ScraperError: Jika download HTML gagal.
            ParserError: Jika ekstraksi artikel gagal.
        """
        notify = on_step or (lambda _msg: None)
        normalized_url = normalize_kompas_url(url)

        notify("Mengunduh HTML halaman berita...")
        html = self.scraper.download(url)

        notify("Menyimpan HTML mentah ke data/raw/html/...")
        self.scraper.save_html(url, html)

        notify("Mengekstrak judul, metadata, dan isi artikel...")
        parser = ArticleParser(html, url=normalized_url)
        raw_content = parser.extract_content()

        notify("Membersihkan dan menormalisasi teks...")
        content = self.cleaner.clean(raw_content)

        article = Article(
            article_id=article_id_from_url(normalized_url),
            title=self.cleaner.normalize(parser.extract_title()),
            source=parser.extract_source(),
            author=parser.extract_author(),
            category=parser.extract_category(),
            publish_date=parser.extract_publish_date(),
            url=normalized_url,
            content=content,
        )

        notify("Menyimpan record artikel ke articles.csv...")
        self.builder.save_articles([article])
        logger.info("Artikel %s ('%s') selesai diproses.", article.article_id, article.title)
        return article
