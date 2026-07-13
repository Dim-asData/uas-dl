"""Downloader HTML berbasis Playwright.

Class :class:`NewsScraper` hanya bertanggung jawab mengunduh HTML mentah dan
menyimpannya ke ``data/raw/html/{article_id}.html``. Parsing dilakukan oleh
package ``preprocessing``.
"""

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlparse, urlunparse

from config.path import RAW_HTML_DIR
from config.settings import SCRAPER_HEADLESS, SCRAPER_TIMEOUT_MS, SCRAPER_USER_AGENT
from scraper.exceptions import ScraperError

logger = logging.getLogger(__name__)

_ARTICLE_ID_LENGTH = 10


def article_id_from_url(url: str) -> str:
    """Buat article_id deterministik dari URL (md5, 10 karakter hex).

    Args:
        url: URL artikel (sudah dinormalisasi).

    Returns:
        String id unik yang stabil untuk URL yang sama.
    """
    return hashlib.md5(url.encode("utf-8")).hexdigest()[:_ARTICLE_ID_LENGTH]


def normalize_kompas_url(url: str) -> str:
    """Normalisasi URL Kompas agar seluruh isi artikel termuat satu halaman.

    Artikel Kompas multi-halaman menyediakan parameter ``?page=all``.
    URL non-Kompas dikembalikan apa adanya.

    Args:
        url: URL artikel mentah dari user.

    Returns:
        URL dengan ``page=all`` untuk domain kompas.com.
    """
    parsed = urlparse(url.strip())
    if "kompas.com" not in parsed.netloc:
        return url.strip()
    query = parse_qs(parsed.query)
    if "page" in query:
        return url.strip()
    new_query = (parsed.query + "&" if parsed.query else "") + "page=all"
    return urlunparse(parsed._replace(query=new_query))


class NewsScraper:
    """Download dan simpan HTML mentah artikel berita.

    Responsibility (ARCHITECTURE.md §10): ``download()`` dan ``save_html()``.
    """

    def __init__(self, output_dir: Path = RAW_HTML_DIR) -> None:
        """Inisialisasi scraper.

        Args:
            output_dir: Direktori penyimpanan HTML mentah.
        """
        self.output_dir = output_dir

    def download(self, url: str) -> str:
        """Unduh HTML dari URL menggunakan Playwright (Chromium headless).

        Playwright Sync API tidak boleh berjalan di thread yang memiliki
        asyncio event loop aktif (kasus umum di lingkungan Streamlit),
        sehingga pengunduhan selalu dijalankan pada worker thread terpisah.

        Args:
            url: URL artikel berita.

        Returns:
            String HTML mentah halaman.

        Raises:
            ScraperError: Jika halaman gagal diunduh atau browser belum
                terpasang (``playwright install chromium``).
        """
        normalized = normalize_kompas_url(url)
        logger.info("Mengunduh HTML dari %s", normalized)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self._fetch_html, normalized)
            try:
                return future.result()
            except ScraperError:
                raise
            except Exception as exc:  # noqa: BLE001 - dibungkus jadi ScraperError
                raise ScraperError(f"Gagal mengunduh {normalized}: {exc}") from exc

    def save_html(self, url: str, html: str) -> Path:
        """Simpan HTML mentah ke ``output_dir/{article_id}.html``.

        Args:
            url: URL artikel (dipakai untuk menghitung article_id).
            html: Konten HTML mentah.

        Returns:
            Path file HTML yang tersimpan.

        Raises:
            ScraperError: Jika file gagal ditulis.
        """
        article_id = article_id_from_url(normalize_kompas_url(url))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / f"{article_id}.html"
        try:
            target.write_text(html, encoding="utf-8")
        except OSError as exc:
            raise ScraperError(f"Gagal menyimpan HTML ke {target}: {exc}") from exc
        logger.info("HTML tersimpan: %s", target)
        return target

    @staticmethod
    def _fetch_html(url: str) -> str:
        """Ambil HTML halaman dengan Chromium headless (dijalankan di worker thread).

        Args:
            url: URL yang sudah dinormalisasi.

        Returns:
            HTML halaman setelah DOM selesai dimuat.

        Raises:
            ScraperError: Jika Playwright/browser gagal memuat halaman.
        """
        try:
            from playwright.sync_api import Error as PlaywrightError
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise ScraperError(
                "Playwright belum terpasang. Jalankan: uv sync"
            ) from exc

        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=SCRAPER_HEADLESS)
                try:
                    page = browser.new_page(user_agent=SCRAPER_USER_AGENT)
                    page.goto(url, timeout=SCRAPER_TIMEOUT_MS, wait_until="domcontentloaded")
                    html: str = page.content()
                finally:
                    browser.close()
        except PlaywrightError as exc:
            message = str(exc)
            if "Executable doesn't exist" in message:
                raise ScraperError(
                    "Browser Chromium belum terpasang. Jalankan: "
                    "uv run playwright install chromium"
                ) from exc
            raise ScraperError(f"Playwright gagal memuat {url}: {message}") from exc

        if not html.strip():
            raise ScraperError(f"Halaman {url} mengembalikan HTML kosong.")
        return html
