"""Laptop router. Functions are added one at a time.

This file does not shuffle the questions again. The loader already dealt them.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

LABELS = ["A", "B", "C"]

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load import load_config


def load_splits(config):
    """Read the frozen question table and separate train, validation, and test.

    The loader already dealt the rows with seed 0. Training has to study those
    same rows, so this function only filters the table. It does not shuffle.
    """
    path = ROOT / config["outputs"]["questions"]
    frame = pd.read_parquet(path)
    piles = {}
    for name in ("train", "validation", "test"):
        pile = frame.loc[frame["split"] == name].reset_index(drop=True)
        if pile.empty:
            raise ValueError(f"The question table has no {name} rows")
        piles[name] = pile
    return piles


def embed_questions(questions, config):
    """Turn question text into vectors of 384 numbers.

    Logistic regression cannot read words. MiniLM, named in the config, reads
    each question and returns 384 numbers. MiniLM's own weights stay frozen.
    This function does not teach MiniLM the A, B, and C labels.
    """
    from sentence_transformers import SentenceTransformer

    router = config["router"]
    model = SentenceTransformer(router["embedding_model"])
    return model.encode(
        list(questions),
        normalize_embeddings=router["normalize_embeddings"],
        show_progress_bar=False,
    )


def fit_router(vectors, labels, config, C):
    """Fit one logistic regression for a single value of C.

    Each of the 384 numbers in a question vector gets a weight for A, a weight
    for B, and a weight for C. C controls how large those weights may grow.
    This function fits one setting. Choosing among 0.1, 1.0, and 10 comes later.
    """
    router = config["router"]
    model = LogisticRegression(
        C=C,
        class_weight=router["class_weight"],
        max_iter=router["max_iter"],
        random_state=router["seed"],
    )
    model.fit(vectors, list(labels))
    return model


def macro_f1(true_labels, predicted_labels):
    """Average the F1 of A, of B, and of C. Each label counts once.

    For one label, F1 balances two rates. Precision is the share of predictions
    of that label that were right. Recall is the share of true questions of
    that label that were found. The average is unweighted, so A counts as much
    as B and C.
    """
    score = f1_score(
        list(true_labels),
        list(predicted_labels),
        average="macro",
        labels=LABELS,
        zero_division=0,
    )
    return float(score)


def select_C(train_vectors, train_labels, validation_vectors, validation_labels, config):
    """Fit one router for each C and keep the best validation macro-F1.

    The test pile is not an argument. This choice is made without seeing it.
    If two values of C tie, the earlier one in the config grid is kept.
    """
    chosen = None
    scores = []
    for C in config["router"]["C_grid"]:
        model = fit_router(train_vectors, train_labels, config, C)
        predicted = model.predict(validation_vectors)
        score = macro_f1(validation_labels, predicted)
        scores.append((float(C), score))
        if chosen is None or score > chosen["score"]:
            chosen = {"C": float(C), "score": score, "model": model}
    return chosen, scores


def save_router(chosen, scores, config):
    """Write the chosen logistic regression and the scores that selected it.

    MiniLM is not in the file. Its weights were not trained here, and the
    config already names which MiniLM to load. The saved object is the
    3 by 384 weight table plus the chosen C.
    """
    directory = ROOT / config["outputs"]["model_dir"]
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "router.joblib"
    record_path = directory / "selection.json"
    joblib.dump(chosen["model"], model_path)
    record = {
        "C": chosen["C"],
        "validation_macro_f1": chosen["score"],
        "grid": [
            {"C": C, "validation_macro_f1": score} for C, score in scores
        ],
        "embedding_model": config["router"]["embedding_model"],
        "normalize_embeddings": config["router"]["normalize_embeddings"],
        "class_weight": config["router"]["class_weight"],
        "seed": config["router"]["seed"],
    }
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return model_path, record_path


def main():
    config = load_config()
    piles = load_splits(config)
    for name, pile in piles.items():
        print(f"{name}: {len(pile)} questions")

    train = piles["train"]
    validation = piles["validation"]
    print(f"\nEmbedding {len(train)} training questions and {len(validation)} validation questions...")
    train_vectors = embed_questions(train["question"], config)
    validation_vectors = embed_questions(validation["question"], config)
    chosen, scores = select_C(
        train_vectors,
        train["label"],
        validation_vectors,
        validation["label"],
        config,
    )
    print("Validation macro-F1 for each C:")
    for C, score in scores:
        print(f"  C = {C:<4}  {score:.3f}")
    print(f"Kept C = {chosen['C']} with validation macro-F1 {chosen['score']:.3f}")
    model_path, record_path = save_router(chosen, scores, config)
    print(f"Saved weights to {model_path}")
    print(f"Saved the choice to {record_path}")

    loaded = joblib.load(model_path)
    test = piles["test"]
    print(f"\nEmbedding {len(test)} test questions...")
    test_vectors = embed_questions(test["question"], config)
    predicted = loaded.predict(test_vectors)
    per_label = f1_score(
        test["label"],
        predicted,
        average=None,
        labels=LABELS,
        zero_division=0,
    )
    score = macro_f1(test["label"], predicted)
    print("Test F1 for A, B, C:", [round(float(value), 3) for value in per_label])
    print(f"Test macro-F1: {score:.3f}")

    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["test_macro_f1"] = score
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
