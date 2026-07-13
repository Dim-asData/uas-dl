"""Unit test split stratified per artikel (training/data.py)."""

import pandas as pd

from training.data import split_examples


def _examples(counts: dict[str, int]) -> pd.DataFrame:
    rows = []
    for article_id, n in counts.items():
        for i in range(n):
            rows.append(
                {
                    "id": f"{article_id}-{i}",
                    "article_id": article_id,
                    "question": f"Pertanyaan {i}?",
                    "context": f"Context artikel {article_id}.",
                    "answer_text": "Context",
                    "answer_start": 0,
                }
            )
    return pd.DataFrame(rows)


def test_every_multi_example_article_in_both_splits() -> None:
    df = _examples({"a1": 5, "a2": 3, "a3": 4})
    train, val = split_examples(df, val_fraction=0.2, seed=42)
    for article_id in ("a1", "a2", "a3"):
        assert (train["article_id"] == article_id).any()
        assert (val["article_id"] == article_id).any()
    assert len(train) + len(val) == len(df)


def test_single_example_article_goes_to_train() -> None:
    df = _examples({"a1": 1, "a2": 3})
    train, val = split_examples(df, val_fraction=0.2, seed=42)
    assert (train["article_id"] == "a1").any()
    assert not (val["article_id"] == "a1").any()


def test_split_is_deterministic() -> None:
    df = _examples({"a1": 5, "a2": 4})
    _, val_a = split_examples(df, val_fraction=0.2, seed=42)
    _, val_b = split_examples(df, val_fraction=0.2, seed=42)
    assert sorted(val_a["id"]) == sorted(val_b["id"])


def test_no_overlap_between_train_and_val() -> None:
    df = _examples({"a1": 6, "a2": 5, "a3": 3})
    train, val = split_examples(df, val_fraction=0.2, seed=7)
    assert set(train["id"]).isdisjoint(set(val["id"]))
