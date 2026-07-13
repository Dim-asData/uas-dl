"""Konfigurasi model Question Answering.

PERHATIAN: ``MODEL_NAME`` dikunci manual sesuai CLAUDE.md §0 — jangan diganti
checkpoint lain tanpa izin eksplisit dari pemilik proyek.
"""

# Checkpoint IndoBERT — DIKUNCI, jangan diubah (CLAUDE.md §0).
MODEL_NAME: str = "indobenchmark/indobert-base-p1"

# Sliding window (CLAUDE.md §2): pola standar SQuAD preprocessing HuggingFace.
# max_length 384 (bukan 512) agar question + special tokens tetap muat.
MAX_LENGTH: int = 384
DOC_STRIDE: int = 128

# Pemilihan span jawaban saat inference/evaluasi.
N_BEST_SIZE: int = 20
MAX_ANSWER_LENGTH_TOKENS: int = 50

# Head QA butuh tepat 2 label (start/end). Config hub indobert-base-p1
# membawa num_labels=5 warisan IndoNLU — wajib dioverride saat load.
NUM_QA_LABELS: int = 2
