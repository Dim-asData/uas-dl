"""Hyperparameter training fine-tuning IndoBERT QA."""

TRAIN_BATCH_SIZE: int = 8
EVAL_BATCH_SIZE: int = 8
NUM_EPOCHS: int = 10
LEARNING_RATE: float = 3e-5
WEIGHT_DECAY: float = 0.01
WARMUP_RATIO: float = 0.1

# Early stopping: berhenti jika validation loss tidak membaik selama N epoch.
EARLY_STOPPING_PATIENCE: int = 2

# Split 80/20 train/validation, stratify per artikel (CLAUDE.md §4).
VALIDATION_SPLIT: float = 0.2
RANDOM_SEED: int = 42
