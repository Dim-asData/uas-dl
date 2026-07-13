"""Parser HTML artikel Kompas menjadi field terstruktur.

Selector utama mengikuti markup Kompas (``read__title``, ``read__content``,
dst.) dengan fallback meta tag standar agar tahan variasi template.
"""

import logging
import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag

from preprocessing.exceptions import ParserError

logger = logging.getLogger(__name__)

# Class elemen di dalam read__content yang bukan isi artikel.
_CONTENT_NOISE_CLASSES = (
    "ads-on-body",
    "inner-link-baca-juga",
    "kompasidRec",
    "trackingRelatedPos",
    "read__also",
    "video-jixie",
    "inject-baca-juga",
)


class ArticleParser:
    """Ekstraksi title, author, category, publish_date, dan content dari HTML.

    Responsibility (ARCHITECTURE.md §10): ``extract_title()``,
    ``extract_author()``, ``extract_content()`` — plus metadata tambahan
    sesuai skema ``articles.csv``.
    """

    def __init__(self, html: str, url: str = "") -> None:
        """Parse dokumen HTML.

        Args:
            html: HTML mentah halaman artikel.
            url: URL asal (dipakai sebagai fallback kategori/sumber).

        Raises:
            ParserError: Jika HTML kosong.
        """
        if not html or not html.strip():
            raise ParserError("HTML kosong — tidak ada yang bisa diparse.")
        self.soup = BeautifulSoup(html, "lxml")
        self.url = url

    def extract_title(self) -> str:
        """Ambil judul artikel.

        Returns:
            Judul artikel.

        Raises:
            ParserError: Jika judul tidak ditemukan.
        """
        node = self.soup.select_one("h1.read__title") or self.soup.find("h1")
        if node and node.get_text(strip=True):
            return node.get_text(" ", strip=True)
        og_title = self.soup.select_one('meta[property="og:title"]')
        if isinstance(og_title, Tag) and og_title.get("content"):
            return str(og_title["content"]).strip()
        raise ParserError("Judul artikel tidak ditemukan pada HTML.")

    def extract_author(self) -> str:
        """Ambil nama penulis (fallback: 'Kompas.com')."""
        meta = self.soup.select_one('meta[name="content_author"]')
        if isinstance(meta, Tag) and meta.get("content"):
            return str(meta["content"]).strip()
        credit = self.soup.select_one(".read__credit__item a, .read__credit__item")
        if credit and credit.get_text(strip=True):
            text = credit.get_text(" ", strip=True)
            return re.sub(r"^(penulis|editor)\s*:?\s*", "", text, flags=re.IGNORECASE)
        return "Kompas.com"

    def extract_category(self) -> str:
        """Ambil kategori artikel (meta tag → breadcrumb → URL)."""
        meta = self.soup.select_one('meta[name="content_category"]')
        if isinstance(meta, Tag) and meta.get("content"):
            return str(meta["content"]).strip().lower()
        crumb = self.soup.select_one(".breadcrumb__item a, .breadcrumb__wrap a")
        if crumb and crumb.get_text(strip=True):
            return crumb.get_text(strip=True).lower()
        return self._category_from_url()

    def extract_publish_date(self) -> str:
        """Ambil tanggal terbit sebagai string apa adanya (tanpa parsing locale)."""
        for selector in (
            'meta[property="article:published_time"]',
            'meta[name="content_date"]',
            'meta[name="content_PublishedDate"]',
        ):
            meta = self.soup.select_one(selector)
            if isinstance(meta, Tag) and meta.get("content"):
                return str(meta["content"]).strip()
        node = self.soup.select_one(".read__time")
        if node and node.get_text(strip=True):
            text = node.get_text(" ", strip=True)
            return re.sub(r"^kompas\.com\s*[-–]\s*", "", text, flags=re.IGNORECASE)
        return ""

    def extract_content(self) -> str:
        """Ambil isi artikel sebagai paragraf-paragraf dipisah baris kosong.

        Returns:
            Teks isi artikel (belum melalui :class:`TextCleaner`).

        Raises:
            ParserError: Jika tidak ada paragraf isi yang ditemukan.
        """
        container = self.soup.select_one("div.read__content") or self.soup.find(
            "article"
        )
        if container is None:
            raise ParserError(
                "Kontainer isi artikel tidak ditemukan (bukan halaman artikel Kompas?)."
            )

        for tag in container.find_all(["script", "style", "iframe", "aside"]):
            tag.decompose()
        for noise_class in _CONTENT_NOISE_CLASSES:
            for tag in container.find_all(class_=noise_class):
                tag.decompose()

        paragraphs: list[str] = []
        for node in container.find_all("p"):
            text = node.get_text(" ", strip=True)
            if not text:
                continue
            if self._is_link_only_paragraph(node):
                continue
            paragraphs.append(text)

        if not paragraphs:
            raise ParserError("Isi artikel kosong setelah parsing.")
        return "\n\n".join(paragraphs)

    def extract_source(self) -> str:
        """Ambil nama sumber dari host URL (default: kompas.com)."""
        host = urlparse(self.url).netloc.replace("www.", "")
        return host or "kompas.com"

    def _category_from_url(self) -> str:
        """Tebak kategori dari subdomain atau segmen path URL."""
        parsed = urlparse(self.url)
        subdomain = parsed.netloc.split(".")[0] if parsed.netloc else ""
        if subdomain and subdomain not in ("www", "kompas"):
            return subdomain.lower()
        segments = [s for s in parsed.path.split("/") if s]
        if segments and segments[0] != "read":
            return segments[0].lower()
        return "umum"

    @staticmethod
    def _is_link_only_paragraph(node: Tag) -> bool:
        """True jika paragraf hanya berisi link (biasanya sisipan 'baca juga')."""
        links_text = " ".join(
            a.get_text(" ", strip=True) for a in node.find_all("a")
        ).strip()
        full_text = node.get_text(" ", strip=True)
        return bool(links_text) and links_text == full_text
