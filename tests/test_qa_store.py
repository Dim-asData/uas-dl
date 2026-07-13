"""Unit test QAStore dan perhitungan answer_start otomatis."""

from pathlib import Path

import pytest

from preprocessing.qa_store import QAStore, compute_answer_start

_CONTENT = "Pemerintah menyiapkan program literasi digital untuk pelajar sekolah."


def test_compute_answer_start_exact_match() -> None:
    start = compute_answer_start(_CONTENT, "program literasi digital")
    assert _CONTENT[start : start + len("program literasi digital")] == (
        "program literasi digital"
    )


def test_compute_answer_start_not_found_returns_minus_one() -> None:
    assert compute_answer_start(_CONTENT, "teks yang tidak ada") == -1


def test_append_valid_pair(tmp_path: Path) -> None:
    store = QAStore(csv_path=tmp_path / "qa.csv")
    start = store.append("a1", "Apa yang disiapkan pemerintah?", "program literasi digital", _CONTENT)
    df = store.load()
    assert len(df) == 1
    assert df.iloc[0]["answer_start"] == start
    assert df.iloc[0]["answer"] == "program literasi digital"


def test_append_rejects_answer_not_in_content(tmp_path: Path) -> None:
    store = QAStore(csv_path=tmp_path / "qa.csv")
    with pytest.raises(ValueError):
        store.append("a1", "Apa?", "jawaban ngawur", _CONTENT)
    assert store.load().empty


def test_append_rejects_empty_fields(tmp_path: Path) -> None:
    store = QAStore(csv_path=tmp_path / "qa.csv")
    with pytest.raises(ValueError):
        store.append("a1", "  ", "program", _CONTENT)
    with pytest.raises(ValueError):
        store.append("a1", "Apa?", "  ", _CONTENT)


def test_append_is_append_only(tmp_path: Path) -> None:
    store = QAStore(csv_path=tmp_path / "qa.csv")
    store.append("a1", "Pertanyaan 1?", "program literasi digital", _CONTENT)
    store.append("a2", "Pertanyaan 2?", "pelajar sekolah", _CONTENT)
    df = store.load()
    assert len(df) == 2
    assert store.stats() == (2, 2)
