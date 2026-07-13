"""Unit test util scraper (tanpa network)."""

from scraper.news_scraper import article_id_from_url, normalize_kompas_url


def test_article_id_deterministic() -> None:
    url = "https://nasional.kompas.com/read/2026/07/10/artikel"
    assert article_id_from_url(url) == article_id_from_url(url)
    assert len(article_id_from_url(url)) == 10


def test_normalize_kompas_url_adds_page_all() -> None:
    url = "https://nasional.kompas.com/read/2026/07/10/artikel"
    assert normalize_kompas_url(url).endswith("?page=all")


def test_normalize_kompas_url_keeps_existing_page_param() -> None:
    url = "https://nasional.kompas.com/read/2026/07/10/artikel?page=2"
    assert normalize_kompas_url(url) == url


def test_normalize_non_kompas_url_unchanged() -> None:
    url = "https://contoh.com/berita/1"
    assert normalize_kompas_url(url) == url
