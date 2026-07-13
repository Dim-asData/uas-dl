"""Skema record artikel sesuai kolom ``articles.csv`` (PROJECT.md §6)."""

from dataclasses import asdict, dataclass, fields


@dataclass
class Article:
    """Satu record artikel berita hasil scraping + preprocessing."""

    article_id: str
    title: str
    source: str
    author: str
    category: str
    publish_date: str
    url: str
    content: str

    def to_dict(self) -> dict[str, str]:
        """Konversi ke dict dengan urutan kolom sesuai skema CSV."""
        return asdict(self)

    @classmethod
    def columns(cls) -> list[str]:
        """Daftar nama kolom CSV sesuai urutan field dataclass."""
        return [field.name for field in fields(cls)]
