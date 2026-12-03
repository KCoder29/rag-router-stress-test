"""DistilBERT router. Train this once, on a GPU.

The question split is already frozen. This file only reads it. It does not
change the logistic-regression weights.
"""

import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

LABELS = ["A", "B", "C"]
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
SEED = 0


class QuestionSet(Dataset):
    """One encoded question and its A/B/C id."""

    def __init__(self, encodings, label_ids):
        self.encodings = encodings
        self.label_ids = label_ids

    def __len__(self):
        return len(self.label_ids)

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.label_ids[index]
        return item


class WeightedTrainer(Trainer):
    """Same loss as usual, with a heavier penalty on the rarer labels.

    Logistic regression used class_weight balanced. A is the small class, so
    an ordinary loss would mostly learn B and C. The weights make one A
    mistake count about as much as one B mistake.
    """

    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = self.class_weights.to(outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=weight
        )
        return (loss, outputs) if return_outputs else loss


def balanced_weights(label_ids):
    """Sklearn's balanced weight: total / (number of classes * class count)."""
    counts = np.bincount(label_ids, minlength=len(LABELS)).astype(float)
    weights = len(label_ids) / (len(LABELS) * counts)
    return torch.tensor(weights, dtype=torch.float)


def encode(questions, label_names, tokenizer):
    """Turn question text into token ids and labels into 0, 1, 2."""
    encodings = tokenizer(
        list(questions),
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )
    label_ids = [LABELS.index(str(name)) for name in label_names]
    return QuestionSet(encodings, label_ids), label_ids


def score_predictions(true_ids, predicted_ids):
    """Macro-F1, accuracy, and F1 for A, B, and C."""
    per_label = f1_score(
        true_ids,
        predicted_ids,
        average=None,
        labels=[0, 1, 2],
        zero_division=0,
    )
    return {
        "macro_f1": float(
            f1_score(
                true_ids,
                predicted_ids,
                average="macro",
                labels=[0, 1, 2],
                zero_division=0,
            )
        ),
        "accuracy": float(accuracy_score(true_ids, predicted_ids)),
        "f1_by_label": {
            label: float(score) for label, score in zip(LABELS, per_label)
        },
    }


def compute_metrics(eval_pred):
    logits, true_ids = eval_pred
    predicted = np.argmax(logits, axis=-1)
    scores = score_predictions(true_ids, predicted)
    return {"macro_f1": scores["macro_f1"], "accuracy": scores["accuracy"]}


def training_arguments(checkpoint_dir):
    """Three passes. Keep the pass with the best validation macro-F1."""
    shared = dict(
        output_dir=str(checkpoint_dir),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=32,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
        logging_steps=50,
        save_total_limit=1,
    )
    try:
        return TrainingArguments(eval_strategy="epoch", **shared)
    except TypeError:
        return TrainingArguments(evaluation_strategy="epoch", **shared)


def train_and_score(questions_path, output_dir):
    """Fit DistilBERT on the train rows and score the test rows once.

    The validation rows choose which of the three passes to keep. The test
    rows are not used for that choice. The logistic-regression file is not
    read and not written.
    """
    questions_path = Path(questions_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"

    random.seed(SEED)
    np.random.seed(SEED)
    set_seed(SEED)

    frame = pd.read_parquet(questions_path)
    piles = {
        name: frame.loc[frame["split"] == name].reset_index(drop=True)
        for name in ("train", "validation", "test")
    }
    for name, pile in piles.items():
        if pile.empty:
            raise ValueError(f"The question table has no {name} rows")
    print(
        "Rows:",
        {name: len(pile) for name, pile in piles.items()},
    )
    if not torch.cuda.is_available():
        print("No GPU is visible. Training will be much slower.")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label={index: label for index, label in enumerate(LABELS)},
        label2id={label: index for index, label in enumerate(LABELS)},
    )

    train_set, train_ids = encode(
        piles["train"]["question"], piles["train"]["label"], tokenizer
    )
    validation_set, _ = encode(
        piles["validation"]["question"], piles["validation"]["label"], tokenizer
    )
    test_set, test_ids = encode(
        piles["test"]["question"], piles["test"]["label"], tokenizer
    )

    trainer = WeightedTrainer(
        class_weights=balanced_weights(train_ids),
        model=model,
        args=training_arguments(checkpoint_dir),
        train_dataset=train_set,
        eval_dataset=validation_set,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    validation_history = []
    for row in trainer.state.log_history:
        if "eval_macro_f1" in row:
            validation_history.append(
                {
                    "epoch": float(row["epoch"]),
                    "validation_macro_f1": float(row["eval_macro_f1"]),
                }
            )
    validation_scores = score_predictions(
        validation_set.label_ids,
        np.argmax(trainer.predict(validation_set).predictions, axis=-1),
    )
    test_scores = score_predictions(
        test_ids,
        np.argmax(trainer.predict(test_set).predictions, axis=-1),
    )

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    record = {
        "model_name": MODEL_NAME,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "class_weight": "balanced",
        "validation_history": validation_history,
        "validation_macro_f1": validation_scores["macro_f1"],
        "validation_accuracy": validation_scores["accuracy"],
        "validation_f1_by_label": validation_scores["f1_by_label"],
        "test_macro_f1": test_scores["macro_f1"],
        "test_accuracy": test_scores["accuracy"],
        "test_f1_by_label": test_scores["f1_by_label"],
    }
    record_path = output_dir / "selection.json"
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)

    print("Validation macro-F1 by epoch:")
    for row in validation_history:
        print(f"  epoch {row['epoch']:<4}  {row['validation_macro_f1']:.3f}")
    print(
        "Test F1 for A, B, C:",
        [round(test_scores["f1_by_label"][label], 3) for label in LABELS],
    )
    print(f"Test macro-F1: {test_scores['macro_f1']:.3f}")
    print(f"Test accuracy: {test_scores['accuracy']:.3f}")
    print(f"Saved to {output_dir}")
    return record
