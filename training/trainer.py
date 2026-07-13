"""Wrapper HuggingFace Trainer untuk fine-tuning IndoBERT QA.

Responsibility (ARCHITECTURE.md §10): ``train()``, ``validate()``,
``save_checkpoint()`` — checkpoint per epoch, early stopping, dan
penyimpanan model dengan F1 terbaik ke ``models/best_model/``.

Pemilihan model terbaik menggunakan F1 (bukan eval_loss) sesuai
diagnosis: eval_loss dan EM/F1 tidak berkorelasi monoton pada dataset kecil.
"""

import json
import logging
import math
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    EarlyStoppingCallback,
    EvalPrediction,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)

from config.model import MODEL_NAME, NUM_QA_LABELS
from config.path import BEST_MODEL_DIR, CHECKPOINTS_DIR, TRAINING_LOG_JSON
from evaluation.metrics import compute_em_f1, postprocess_qa_predictions
from config.training import (
    EARLY_STOPPING_PATIENCE,
    EVAL_BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    RANDOM_SEED,
    TRAIN_BATCH_SIZE,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from training.exceptions import TrainingError

logger = logging.getLogger(__name__)


class QATrainer:
    """Fine-tune model IndoBERT QA dengan checkpoint per epoch + early stopping."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Muat tokenizer dan model dasar.

        Args:
            model_name: Checkpoint HuggingFace (DIKUNCI di config/model.py).
        """
        self.model_name = model_name
        self.tokenizer: PreTrainedTokenizerFast = AutoTokenizer.from_pretrained(
            model_name
        )
        # Config hub indobert-base-p1 membawa id2label 5 kelas warisan
        # IndoNLU; head QA butuh tepat 2 label (start/end).
        config = AutoConfig.from_pretrained(model_name)
        config.num_labels = NUM_QA_LABELS
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            model_name, config=config
        )

    def train(
        self,
        train_features: Dataset,
        val_features: Dataset,
        val_features_with_offset: Dataset,
        val_examples: list[dict],
    ) -> Trainer:
        """Jalankan fine-tuning lengkap.

        Args:
            train_features: Dataset hasil :func:`prepare_train_features`.
            val_features: Dataset validasi dengan label (untuk eval_loss).
            val_features_with_offset: Dataset validasi dari
                :func:`prepare_validation_features` — menyimpan
                ``example_id`` dan ``offset_mapping`` untuk postprocessing
                EM/F1 saat ``compute_metrics`` dipanggil tiap epoch.
            val_examples: List dict raw validation examples dengan key
                ``id`` dan ``context`` untuk decode span prediksi.

        Returns:
            Objek ``Trainer`` setelah training selesai (berisi log history).

        Raises:
            TrainingError: Jika proses training gagal.
        """
        self._reset_checkpoints_dir()
        compute_metrics = _make_compute_metrics(
            val_features_with_offset=val_features_with_offset,
            val_examples=val_examples,
        )
        # warmup_ratio deprecated di transformers v5 — hitung warmup_steps
        # eksplisit dari estimasi total step.
        steps_per_epoch = math.ceil(len(train_features) / TRAIN_BATCH_SIZE)
        warmup_steps = int(steps_per_epoch * NUM_EPOCHS * WARMUP_RATIO)
        args = TrainingArguments(
            output_dir=str(CHECKPOINTS_DIR),
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_strategy="epoch",
            num_train_epochs=NUM_EPOCHS,
            learning_rate=LEARNING_RATE,
            per_device_train_batch_size=TRAIN_BATCH_SIZE,
            per_device_eval_batch_size=EVAL_BATCH_SIZE,
            weight_decay=WEIGHT_DECAY,
            warmup_steps=warmup_steps,
            load_best_model_at_end=True,
            # Pilih model terbaik berdasarkan F1 (bukan eval_loss).
            # eval_loss dan EM/F1 tidak berkorelasi monoton pada dataset kecil —
            # tanpa compute_metrics, epoch 2 (EM=0%) bisa terpilih karena
            # loss-nya terendah.
            metric_for_best_model="f1",
            greater_is_better=True,
            seed=RANDOM_SEED,
            fp16=torch.cuda.is_available(),
            report_to=[],
        )
        trainer = Trainer(
            model=self.model,
            args=args,
            train_dataset=train_features,
            eval_dataset=val_features,
            processing_class=self.tokenizer,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
        )

        logger.info(
            "Mulai training: %d train features, %d val features, device=%s",
            len(train_features),
            len(val_features),
            "cuda" if torch.cuda.is_available() else "cpu",
        )
        try:
            trainer.train()
        except Exception as exc:  # noqa: BLE001 - dibungkus jadi TrainingError
            raise TrainingError(f"Training gagal: {exc}") from exc

        self.save_best_model(trainer)
        self.save_training_log(trainer)
        self.rename_checkpoints_per_epoch()
        return trainer

    def save_best_model(self, trainer: Trainer) -> None:
        """Simpan model terbaik (val loss terendah) ke ``models/best_model/``.

        Args:
            trainer: Trainer setelah ``train()`` dengan
                ``load_best_model_at_end=True`` (bobot terbaik sudah termuat).
        """
        trainer.save_model(str(BEST_MODEL_DIR))
        self.tokenizer.save_pretrained(str(BEST_MODEL_DIR))
        logger.info("Best model tersimpan di %s", BEST_MODEL_DIR)

    def save_training_log(self, trainer: Trainer) -> None:
        """Simpan ``log_history`` trainer ke JSON untuk tab Evaluasi Streamlit.

        Args:
            trainer: Trainer setelah training selesai.
        """
        TRAINING_LOG_JSON.parent.mkdir(parents=True, exist_ok=True)
        TRAINING_LOG_JSON.write_text(
            json.dumps(trainer.state.log_history, indent=2), encoding="utf-8"
        )
        logger.info("Log training tersimpan di %s", TRAINING_LOG_JSON)

    @staticmethod
    def rename_checkpoints_per_epoch() -> None:
        """Ubah nama ``checkpoint-<step>`` menjadi ``epoch_01`` dst.

        Menyesuaikan konvensi penamaan ARCHITECTURE.md §12. Urutan epoch
        mengikuti urutan step global HuggingFace.
        """
        checkpoints = sorted(
            (p for p in CHECKPOINTS_DIR.glob("checkpoint-*") if p.is_dir()),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        for epoch, checkpoint in enumerate(checkpoints, start=1):
            target = CHECKPOINTS_DIR / f"epoch_{epoch:02d}"
            if target.exists():
                shutil.rmtree(target)
            checkpoint.rename(target)
            logger.info("Checkpoint %s → %s", checkpoint.name, target.name)

    @staticmethod
    def _reset_checkpoints_dir() -> None:
        """Kosongkan folder checkpoints agar run baru tidak tercampur run lama."""
        if CHECKPOINTS_DIR.exists():
            logger.warning("Menghapus checkpoint run sebelumnya di %s", CHECKPOINTS_DIR)
            shutil.rmtree(CHECKPOINTS_DIR)
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


def _make_compute_metrics(
    val_features_with_offset: Dataset,
    val_examples: list[dict],
) -> Callable[[EvalPrediction], dict[str, float]]:
    """Buat fungsi ``compute_metrics`` untuk HuggingFace Trainer.

    Closure ini memegang referensi ke ``val_features_with_offset`` dan
    ``val_examples`` yang dibutuhkan untuk postprocessing logit → teks span
    → EM/F1. Trainer memanggil closure ini dengan ``EvalPrediction`` tiap
    akhir epoch.

    Args:
        val_features_with_offset: Dataset dari :func:`prepare_validation_features`
            yang masih menyimpan ``example_id`` dan ``offset_mapping``.
        val_examples: List dict raw examples dengan key ``id`` dan ``context``.

    Returns:
        Callable ``(EvalPrediction) → {"exact_match": float, "f1": float}``.
    """
    feature_dicts = [
        {"example_id": ex_id, "offset_mapping": offsets}
        for ex_id, offsets in zip(
            val_features_with_offset["example_id"],
            val_features_with_offset["offset_mapping"],
        )
    ]

    def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
        """Postprocess logits menjadi EM/F1 untuk pemilihan model terbaik."""
        start_logits: np.ndarray
        end_logits: np.ndarray
        start_logits, end_logits = eval_pred.predictions
        predictions = postprocess_qa_predictions(
            examples=val_examples,
            features=feature_dicts,
            start_logits=start_logits,
            end_logits=end_logits,
        )
        references = {ex["id"]: ex["answers"]["text"][0] for ex in val_examples}
        metrics = compute_em_f1(predictions, references)
        logger.info(
            "compute_metrics: EM=%.2f F1=%.2f",
            metrics["exact_match"],
            metrics["f1"],
        )
        return metrics

    return compute_metrics


def checkpoint_dirs() -> list[Path]:
    """Daftar folder checkpoint per epoch, terurut naik.

    Returns:
        List path ``models/checkpoints/epoch_XX`` yang ada di disk.
    """
    return sorted(CHECKPOINTS_DIR.glob("epoch_*"))
