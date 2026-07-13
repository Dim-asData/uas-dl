"""Unit test TextCleaner."""

from preprocessing.cleaner import TextCleaner


def test_normalize_collapses_whitespace() -> None:
    cleaner = TextCleaner()
    assert cleaner.normalize("halo  dunia\t ini") == "halo dunia ini"


def test_normalize_preserves_paragraph_breaks() -> None:
    cleaner = TextCleaner()
    result = cleaner.normalize("paragraf satu\n\n\nparagraf dua")
    assert result == "paragraf satu\n\nparagraf dua"


def test_remove_noise_drops_baca_juga_paragraph() -> None:
    cleaner = TextCleaner()
    text = "Isi berita penting.\n\nBaca juga: Artikel lain yang terkait"
    assert cleaner.remove_noise(text) == "Isi berita penting."


def test_remove_noise_drops_promo_lines() -> None:
    cleaner = TextCleaner()
    text = (
        "Isi berita.\n\n"
        "Dapatkan update berita pilihan setiap hari.\n\n"
        "Simak breaking news langsung di ponselmu."
    )
    assert cleaner.remove_noise(text) == "Isi berita."


def test_remove_noise_strips_inline_baca_juga() -> None:
    cleaner = TextCleaner()
    text = "Awal kalimat. Baca juga: Tautan sisipan. Akhir kalimat."
    result = cleaner.remove_noise(text)
    assert "Baca juga" not in result
    assert "Awal kalimat." in result
    assert "Akhir kalimat." in result


def test_clean_is_idempotent() -> None:
    cleaner = TextCleaner()
    text = "Paragraf  satu.\n\nBaca juga: X\n\nParagraf dua."
    once = cleaner.clean(text)
    assert cleaner.clean(once) == once
