"""Unit test DatasetBuilder (pakai CSV sementara)."""

from pathlib import Path

from preprocessing.article import Article
from preprocessing.dataset_builder import DatasetBuilder


def _make_article(article_id: str) -> Article:
    return Article(
        article_id=article_id,
        title=f"Judul {article_id}",
        source="kompas.com",
        author="Redaksi",
        category="nasional",
        publish_date="2026-07-10",
        url=f"https://kompas.com/{article_id}",
        content=f"Isi artikel {article_id}.",
    )


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    builder = DatasetBuilder(csv_path=tmp_path / "articles.csv")
    saved = builder.save_articles([_make_article("a1"), _make_article("a2")])
    assert saved == 2

    df = builder.load_articles()
    assert len(df) == 2
    assert list(df.columns) == Article.columns()
    assert set(df["article_id"]) == {"a1", "a2"}


def test_save_skips_duplicate_ids(tmp_path: Path) -> None:
    builder = DatasetBuilder(csv_path=tmp_path / "articles.csv")
    builder.save_articles([_make_article("a1")])
    saved = builder.save_articles([_make_article("a1"), _make_article("a2")])
    assert saved == 1
    assert len(builder.load_articles()) == 2


def test_load_missing_file_returns_empty_with_columns(tmp_path: Path) -> None:
    builder = DatasetBuilder(csv_path=tmp_path / "tidak_ada.csv")
    df = builder.load_articles()
    assert df.empty
    assert list(df.columns) == Article.columns()
