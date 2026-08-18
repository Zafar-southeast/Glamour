from __future__ import annotations

import inspect
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from citation_models.common.reproducibility import seed_everything


def fine_tune_graph_language_model(
    train_corpus: str | Path,
    validation_corpus: str | Path,
    output_dir: str | Path,
    *,
    model_name: str = "distilroberta-base",
    mlm_probability: float = 0.15,
    batch_size: int = 16,
    epochs: int = 6,
    learning_rate: float = 5e-4,
    weight_decay: float = 0.01,
    gradient_accumulation_steps: int = 20,
    max_length: int = 512,
    fp16: bool | None = None,
    dataloader_num_workers: int = 8,
    gradient_checkpointing: bool = False,
    resume_from_checkpoint: bool | str | Path = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune DistilRoBERTa with masked-token cross-entropy (Equation 1)."""
    import torch
    from datasets import load_dataset
    from transformers import (
        AutoModelForMaskedLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    train_corpus = Path(train_corpus)
    validation_corpus = Path(validation_corpus)
    output_dir = Path(output_dir)
    if not train_corpus.is_file() or train_corpus.stat().st_size == 0:
        raise ValueError("GLAMOR training corpus is missing or empty")
    if not validation_corpus.is_file() or validation_corpus.stat().st_size == 0:
        raise ValueError("GLAMOR validation corpus is missing or empty")
    if not 0.0 < mlm_probability < 1.0:
        raise ValueError("mlm_probability must be in (0, 1)")
    if min(batch_size, epochs, gradient_accumulation_steps, max_length) <= 0:
        raise ValueError("Batch size, epochs, accumulation steps, and max length must be positive")
    if learning_rate <= 0 or weight_decay < 0 or dataloader_num_workers < 0:
        raise ValueError("Invalid GLAMOR optimizer/worker settings")
    if fp16 is True and not torch.cuda.is_available():
        raise ValueError("fp16=true requires a CUDA device; set fp16=false for CPU runs")

    seed_everything(seed)
    datasets = load_dataset(
        "text",
        data_files={"train": str(train_corpus), "validation": str(validation_corpus)},
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model_provenance = {
        "model_name": model.config.name_or_path,
        "model_class": type(model).__name__,
        "hidden_size": int(model.config.hidden_size),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "revision": getattr(model.config, "_commit_hash", None),
    }

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    tokenized = datasets.map(tokenize, batched=True, remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=mlm_probability
    )
    training_kwargs = {
        "output_dir": str(output_dir),
        "overwrite_output_dir": not bool(resume_from_checkpoint),
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_train_epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "fp16": torch.cuda.is_available() if fp16 is None else fp16,
        "bf16": False,
        "dataloader_num_workers": dataloader_num_workers,
        "seed": seed,
        "data_seed": seed,
        "report_to": [],
        "save_total_limit": 2,
        "gradient_checkpointing": gradient_checkpointing,
    }
    strategy_key = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters
        else "evaluation_strategy"
    )
    training_kwargs[strategy_key] = "epoch"
    args = TrainingArguments(**training_kwargs)
    trainer_kwargs = {
        "model": model,
        "args": args,
        "train_dataset": tokenized["train"],
        "eval_dataset": tokenized["validation"],
        "data_collator": collator,
    }
    tokenizer_key = (
        "processing_class"
        if "processing_class" in inspect.signature(Trainer).parameters
        else "tokenizer"
    )
    trainer_kwargs[tokenizer_key] = tokenizer
    trainer = Trainer(
        **trainer_kwargs,
    )
    if isinstance(resume_from_checkpoint, (str, Path)):
        resume_from_checkpoint = str(resume_from_checkpoint)
        if not Path(resume_from_checkpoint).is_dir():
            raise FileNotFoundError(
                f"GLAMOR resume checkpoint does not exist: {resume_from_checkpoint}"
            )
    training_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint or None)
    evaluation_metrics = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    metrics = {
        key: float(value)
        for key, value in {**training_result.metrics, **evaluation_metrics}.items()
        if isinstance(value, (int, float))
    }
    metrics["model"] = model_provenance
    return metrics


class GraphLanguageModelEncoder:
    """Mean-token node-name/ID embeddings, as stated in GLAMOR and WalkLM."""

    def __init__(self, model_name_or_path: str, device: str | None = None):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        mlm_model = AutoModelForMaskedLM.from_pretrained(model_name_or_path)
        # Embed with the exact base encoder trained by the MLM objective. Loading
        # AutoModel directly adds an unused, randomly initialized RoBERTa pooler.
        self.model = mlm_model.base_model.to(self.device).eval()
        del mlm_model

    def _encoded_batches(
        self, texts: Sequence[str], *, batch_size: int, max_length: int
    ):
        if not texts:
            raise ValueError("The graph language model cannot encode an empty collection")
        if batch_size <= 0 or max_length <= 0:
            raise ValueError("batch_size and max_length must be positive")
        with self.torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(
                    list(texts[start : start + batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                batch = {key: value.to(self.device) for key, value in batch.items()}
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                # Exclude special tokens when the tokenizer exposes that mask.
                special = self.torch.tensor(
                    [
                        self.tokenizer.get_special_tokens_mask(
                            ids.tolist(), already_has_special_tokens=True
                        )
                        for ids in batch["input_ids"]
                    ],
                    device=self.device,
                    dtype=hidden.dtype,
                ).unsqueeze(-1)
                mask = mask * (1.0 - special)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                result = pooled.cpu().numpy().astype(np.float32)
                if not np.isfinite(result).all():
                    raise FloatingPointError("Non-finite GLAMOR embeddings")
                yield result

    def encode(
        self, texts: Sequence[str], *, batch_size: int = 64, max_length: int = 512
    ) -> np.ndarray:
        outputs = list(
            self._encoded_batches(texts, batch_size=batch_size, max_length=max_length)
        )
        matrix = np.concatenate(outputs, axis=0)
        return matrix

    def encode_to_npy(
        self,
        texts: Sequence[str],
        output_path: str | Path,
        *,
        batch_size: int = 64,
        max_length: int = 512,
    ) -> tuple[int, int]:
        """Encode directly into a NumPy memory-mapped file.

        This retains the paper's mean-token embeddings while bounding host RAM
        by one transformer batch, even when every entity in the full KG is
        embedded.
        """
        if not texts:
            raise ValueError("The graph language model cannot encode an empty collection")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shape = (len(texts), int(self.model.config.hidden_size))
        temporary_path = output_path.with_name(output_path.name + ".tmp")
        destination = np.lib.format.open_memmap(
            temporary_path, mode="w+", dtype=np.float32, shape=shape
        )
        written = 0
        for batch in self._encoded_batches(
            texts, batch_size=batch_size, max_length=max_length
        ):
            destination[written : written + len(batch)] = batch
            written += len(batch)
        if written != len(texts):
            raise RuntimeError(f"Encoded {written}/{len(texts)} GLAMOR entities")
        destination.flush()
        del destination
        temporary_path.replace(output_path)
        return shape
