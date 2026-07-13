"""Preprocessing package: parsing HTML, cleaning, dan manajemen dataset CSV.

Input : HTML mentah dari ``scraper``.
Output: ``data/processed/articles.csv`` dan ``data/processed/qa.csv``.
"""

from preprocessing.article import Article
from preprocessing.cleaner import TextCleaner
from preprocessing.dataset_builder import DatasetBuilder
from preprocessing.exceptions import ParserError
from preprocessing.parser import ArticleParser
from preprocessing.pipeline import DatasetPipeline
from preprocessing.qa_store import QAStore

__all__ = [
    "Article",
    "ArticleParser",
    "DatasetBuilder",
    "DatasetPipeline",
    "ParserError",
    "QAStore",
    "TextCleaner",
]
