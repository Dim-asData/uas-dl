"""Scraper package: download HTML mentah dari URL berita.

Tanggung jawab terbatas pada download dan penyimpanan HTML —
tidak ada parsing di layer ini (ARCHITECTURE.md §3).
"""

from scraper.exceptions import ScraperError
from scraper.news_scraper import NewsScraper, article_id_from_url

__all__ = ["NewsScraper", "ScraperError", "article_id_from_url"]
