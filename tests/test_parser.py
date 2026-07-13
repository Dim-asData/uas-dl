"""Unit test ArticleParser dengan HTML sintetis ala Kompas."""

import pytest

from preprocessing.exceptions import ParserError
from preprocessing.parser import ArticleParser

_KOMPAS_HTML = """
<html>
<head>
  <meta name="content_author" content="Budi Santoso"/>
  <meta name="content_category" content="Nasional"/>
  <meta property="article:published_time" content="2026-07-10T08:30:00+07:00"/>
</head>
<body>
  <h1 class="read__title">Judul Artikel Uji Coba</h1>
  <div class="read__content">
    <p>Paragraf pertama berisi informasi utama.</p>
    <p class="inner-link-baca-juga"><a href="#">Baca juga: artikel lain</a></p>
    <p><a href="#">Paragraf yang hanya berisi link</a></p>
    <p>Paragraf kedua dengan detail tambahan.</p>
    <script>var tracker = 1;</script>
  </div>
</body>
</html>
"""

_URL = "https://nasional.kompas.com/read/2026/07/10/12000000/judul?page=all"


def test_extract_title() -> None:
    parser = ArticleParser(_KOMPAS_HTML, url=_URL)
    assert parser.extract_title() == "Judul Artikel Uji Coba"


def test_extract_author_from_meta() -> None:
    parser = ArticleParser(_KOMPAS_HTML, url=_URL)
    assert parser.extract_author() == "Budi Santoso"


def test_extract_category_from_meta() -> None:
    parser = ArticleParser(_KOMPAS_HTML, url=_URL)
    assert parser.extract_category() == "nasional"


def test_extract_publish_date_from_meta() -> None:
    parser = ArticleParser(_KOMPAS_HTML, url=_URL)
    assert parser.extract_publish_date() == "2026-07-10T08:30:00+07:00"


def test_extract_content_keeps_paragraphs_drops_noise() -> None:
    parser = ArticleParser(_KOMPAS_HTML, url=_URL)
    content = parser.extract_content()
    assert "Paragraf pertama berisi informasi utama." in content
    assert "Paragraf kedua dengan detail tambahan." in content
    assert "Baca juga" not in content
    assert "hanya berisi link" not in content
    assert "tracker" not in content


def test_empty_html_raises() -> None:
    with pytest.raises(ParserError):
        ArticleParser("   ")


def test_html_without_content_raises() -> None:
    parser = ArticleParser("<html><body><h1>Judul</h1></body></html>")
    with pytest.raises(ParserError):
        parser.extract_content()


def test_category_fallback_from_url_subdomain() -> None:
    html = """
    <html><body>
      <h1 class="read__title">Judul</h1>
      <div class="read__content"><p>Isi.</p></div>
    </body></html>
    """
    parser = ArticleParser(html, url="https://otomotif.kompas.com/read/2026/07/10/x")
    assert parser.extract_category() == "otomotif"
