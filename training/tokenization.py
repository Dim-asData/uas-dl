"""Tokenisasi sliding window untuk QA (CLAUDE.md §2).

Pola standar SQuAD preprocessing HuggingFace: ``max_length=384``,
``stride=128``, ``truncation="only_second"``, ``return_overflowing_tokens``,
``return_offsets_mapping``. Satu artikel panjang bisa menghasilkan lebih dari
satu feature; window tanpa jawaban diberi label ``(cls_index, cls_index)``
dan TIDAK di-drop dari dataset.
"""

import logging
from typing import Any

from transformers import PreTrainedTokenizerFast

from config.model import DOC_STRIDE, MAX_LENGTH

logger = logging.getLogger(__name__)


def prepare_train_features(
    examples: dict[str, list], tokenizer: PreTrainedTokenizerFast
) -> dict[str, list]:
    """Tokenisasi contoh training + mapping answer_start ke posisi token.

    Args:
        examples: Batch kolom SQuAD-style (``question``, ``context``,
            ``answers``) dari ``datasets.Dataset.map(batched=True)``.
        tokenizer: Fast tokenizer IndoBERT (wajib fast untuk offset mapping).

    Returns:
        Dict feature dengan ``input_ids``, ``attention_mask``,
        ``token_type_ids``, ``start_positions``, ``end_positions``.
    """
    questions = [q.lstrip() for q in examples["question"]]
    tokenized: Any = tokenizer(
        questions,
        examples["context"],
        max_length=MAX_LENGTH,
        stride=DOC_STRIDE,
        truncation="only_second",
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")

    start_positions: list[int] = []
    end_positions: list[int] = []

    for feature_index, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][feature_index]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sequence_ids = tokenized.sequence_ids(feature_index)

        sample_index = sample_mapping[feature_index]
        answer = examples["answers"][sample_index]
        answer_start_char = answer["answer_start"][0]
        answer_end_char = answer_start_char + len(answer["text"][0])

        # Batas token milik context (sequence id == 1).
        token_start = 0
        while sequence_ids[token_start] != 1:
            token_start += 1
        token_end = len(input_ids) - 1
        while sequence_ids[token_end] != 1:
            token_end -= 1

        if not (
            offsets[token_start][0] <= answer_start_char
            and offsets[token_end][1] >= answer_end_char
        ):
            # Jawaban di luar window ini → label CLS (jangan drop feature).
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        while token_start < len(offsets) and offsets[token_start][0] <= answer_start_char:
            token_start += 1
        start_positions.append(token_start - 1)
        while offsets[token_end][1] >= answer_end_char:
            token_end -= 1
        end_positions.append(token_end + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return dict(tokenized)


def prepare_validation_features(
    examples: dict[str, list], tokenizer: PreTrainedTokenizerFast
) -> dict[str, list]:
    """Tokenisasi contoh validasi dengan offset mapping untuk postprocessing.

    Offset token yang bukan milik context di-set ``None`` agar postprocessing
    EM/F1 hanya memetakan span dari context.

    Args:
        examples: Batch kolom SQuAD-style dari ``datasets.Dataset.map``.
        tokenizer: Fast tokenizer IndoBERT.

    Returns:
        Dict feature dengan tambahan ``example_id`` dan ``offset_mapping``.
    """
    questions = [q.lstrip() for q in examples["question"]]
    tokenized: Any = tokenizer(
        questions,
        examples["context"],
        max_length=MAX_LENGTH,
        stride=DOC_STRIDE,
        truncation="only_second",
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    example_ids: list[str] = []

    for feature_index in range(len(tokenized["input_ids"])):
        sequence_ids = tokenized.sequence_ids(feature_index)
        sample_index = sample_mapping[feature_index]
        example_ids.append(examples["id"][sample_index])
        tokenized["offset_mapping"][feature_index] = [
            offset if sequence_ids[k] == 1 else None
            for k, offset in enumerate(tokenized["offset_mapping"][feature_index])
        ]

    tokenized["example_id"] = example_ids
    return dict(tokenized)
