"""Unit test Retriever TF-IDF."""

import pandas as pd
import pytest

from retriever.exceptions import RetrieverError
from retriever.tfidf_retriever import Retriever


@pytest.fixture
def articles() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "article_id": "a1",
                "title": "Program Literasi Digital Pelajar",
                "content": "Pemerintah menyiapkan program literasi digital untuk pelajar.",
                "url": "https://kompas.com/a1",
            },
            {
                "article_id": "a2",
                "title": "Harga Beras Naik",
                "content": "Harga beras di pasar tradisional mengalami kenaikan.",
                "url": "https://kompas.com/a2",
            },
            {
                "article_id": "a3",
                "title": "Timnas Menang",
                "content": "Tim nasional sepak bola menang dalam laga persahabatan.",
                "url": "https://kompas.com/a3",
            },
        ]
    )


def test_search_returns_most_relevant_first(articles: pd.DataFrame) -> None:
    retriever = Retriever()
    retriever.fit(articles)
    results = retriever.search("Apa program literasi digital untuk pelajar?", top_k=3)
    assert results[0].article_id == "a1"
    assert results[0].score >= results[1].score >= results[2].score


def test_search_respects_top_k(articles: pd.DataFrame) -> None:
    retriever = Retriever()
    retriever.fit(articles)
    assert len(retriever.search("harga beras", top_k=2)) == 2


def test_top_k_clamped_to_corpus_size(articles: pd.DataFrame) -> None:
    retriever = Retriever()
    retriever.fit(articles)
    assert len(retriever.search("berita", top_k=10)) == 3


def test_fit_empty_dataframe_raises() -> None:
    retriever = Retriever()
    with pytest.raises(RetrieverError):
        retriever.fit(pd.DataFrame(columns=["article_id", "title", "content", "url"]))


def test_search_before_fit_raises() -> None:
    retriever = Retriever()
    with pytest.raises(RetrieverError):
        retriever.search("apa saja?")
