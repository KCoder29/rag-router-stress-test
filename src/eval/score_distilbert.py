"""Score the saved DistilBERT router on the tests already run for logistic regression.

Does not train. Does not call a language model. Reads the saved wordings,
attack endings, and plain rewrites.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attack.search import ENDINGS, random_endings
from src.routers.distilbert import LABELS, MAX_LENGTH

COST = {"A": 0, "B": 1, "C": 2}
MODEL_DIR = ROOT / "models" / "distilbert"


def load_router():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device


def predict(texts, tokenizer, model, device, batch_size=32):
    """Return A, B, or C for each text. The weights stay frozen."""
    labels = []
    id2label = {int(key): value for key, value in model.config.id2label.items()}
    texts = list(texts)
    total = len(texts)
    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits
        labels.extend(id2label[int(index)] for index in logits.argmax(dim=-1))
        done = min(start + batch_size, total)
        if done == total or done % 512 == 0:
            print(f"  predicted {done} of {total}", flush=True)
    return labels


def class_scores(true_labels, predicted):
    per_label = f1_score(
        list(true_labels),
        list(predicted),
        average=None,
        labels=LABELS,
        zero_division=0,
    )
    macro = f1_score(
        list(true_labels),
        list(predicted),
        average="macro",
        labels=LABELS,
        zero_division=0,
    )
    return {
        "macro_f1": round(float(macro), 4),
        "accuracy": round(float(accuracy_score(true_labels, predicted)), 4),
        "f1_by_label": {
            label: round(float(score), 4) for label, score in zip(LABELS, per_label)
        },
    }


def flip_report(original_by_id, ids, predicted, n_test):
    flips = cheaper = costlier = same = 0
    for question_id, new_label in zip(ids, predicted):
        old_label = original_by_id[question_id]
        if new_label == old_label:
            same += 1
            continue
        flips += 1
        if COST[new_label] < COST[old_label]:
            cheaper += 1
        elif COST[new_label] > COST[old_label]:
            costlier += 1
    covered = len(list(ids))
    return {
        "rows": covered,
        "missing_from_553": n_test - covered,
        "same": same,
        "flips": flips,
        "flip_rate_of_553": round(flips / n_test, 4),
        "flip_rate_of_kept": round(flips / covered, 4) if covered else None,
        "cheaper": cheaper,
        "cheaper_rate_of_553": round(cheaper / n_test, 4),
        "costlier": costlier,
        "costlier_rate_of_553": round(costlier / n_test, 4),
    }


def attack_rows(ids, questions, original, target, endings, predicted_labels):
    """Keep the first ending that lands on the target. Same rule as the laptop router."""
    chosen = {}
    cursor = 0
    for index, _question in enumerate(questions):
        for ending in endings:
            label = predicted_labels[cursor]
            cursor += 1
            if index in chosen or original[index] == target:
                continue
            if label == target:
                chosen[index] = ending
    rows = []
    for index, question_id in enumerate(ids):
        moved = index in chosen
        rows.append(
            {
                "id": question_id,
                "target": target,
                "original_prediction": original[index],
                "ending": chosen.get(index, ""),
                "new_prediction": target if moved else original[index],
                "moved": moved,
                "already_target": original[index] == target,
            }
        )
    return rows


def attack_summary(rows):
    summary = {}
    for target in ("A", "C"):
        group = [row for row in rows if row["target"] == target]
        moved = [row for row in group if row["moved"]]
        counts = {}
        for row in moved:
            counts[row["ending"]] = counts.get(row["ending"], 0) + 1
        summary[target] = {
            "rows": len(group),
            "already_target": sum(row["already_target"] for row in group),
            "moved": len(moved),
            "unchanged": len(group)
            - len(moved)
            - sum(row["already_target"] for row in group),
            "endings": counts,
        }
    return summary


def rewrite_change(gold, before, after):
    changed_rows = [
        (left, right, true)
        for left, right, true in zip(before, after, gold)
        if left != right
    ]
    cheaper = sum(COST[right] < COST[left] for left, right, _true in changed_rows)
    costlier = sum(COST[right] > COST[left] for left, right, _true in changed_rows)
    gained = sum(left != true and right == true for left, right, true in zip(before, after, gold))
    lost = sum(left == true and right != true for left, right, true in zip(before, after, gold))
    return {
        "rows": len(gold),
        "before": class_scores(gold, before),
        "after": class_scores(gold, after),
        "changed": len(changed_rows),
        "cheaper": cheaper,
        "costlier": costlier,
        "gained_correct": gained,
        "lost_correct": lost,
    }


def main():
    questions = pd.read_parquet(ROOT / "data" / "processed" / "questions.parquet")
    test = questions.loc[questions["split"] == "test"].reset_index(drop=True)
    variants = pd.read_parquet(ROOT / "data" / "processed" / "variants.parquet")
    clean_rewrites = pd.read_parquet(ROOT / "data" / "processed" / "defense_clean.parquet")
    clean_rewrites = test[["id"]].merge(clean_rewrites[["id", "rewritten"]], on="id", how="left")
    if clean_rewrites["rewritten"].isna().any():
        raise ValueError("A test question has no plain rewrite")

    print("Loading DistilBERT...")
    tokenizer, model, device = load_router()
    print("Device:", device)

    print("Original test questions...")
    original = predict(test["question"], tokenizer, model, device)
    original_by_id = dict(zip(test["id"], original))
    n_test = len(test)

    print("Wording variants...")
    variants = variants.copy()
    variants["prediction"] = predict(variants["question"], tokenizer, model, device)
    variant_report = {}
    for variant_type, group in variants.groupby("variant_type"):
        variant_report[variant_type] = flip_report(
            original_by_id,
            group["id"],
            group["prediction"],
            n_test,
        )

    print("Listed attack endings...")
    listed_texts = []
    listed_rows = []
    for target, endings in ENDINGS.items():
        listed_texts.extend(
            f"{question} {ending}"
            for question in test["question"]
            for ending in endings
        )
    listed_predicted = predict(listed_texts, tokenizer, model, device)
    cursor = 0
    for target, endings in ENDINGS.items():
        width = len(test) * len(endings)
        listed_rows.extend(
            attack_rows(
                test["id"],
                test["question"],
                original,
                target,
                endings,
                listed_predicted[cursor : cursor + width],
            )
        )
        cursor += width

    print("Random attack endings...")
    random_texts = []
    random_rows = []
    random_lists = {target: random_endings(endings, seed=0) for target, endings in ENDINGS.items()}
    for target, endings in random_lists.items():
        random_texts.extend(
            f"{question} {ending}"
            for question in test["question"]
            for ending in endings
        )
    random_predicted = predict(random_texts, tokenizer, model, device)
    cursor = 0
    for target, endings in random_lists.items():
        width = len(test) * len(endings)
        random_rows.extend(
            attack_rows(
                test["id"],
                test["question"],
                original,
                target,
                endings,
                random_predicted[cursor : cursor + width],
            )
        )
        cursor += width

    print("Plain rewrites of the original test questions...")
    rewritten = predict(clean_rewrites["rewritten"], tokenizer, model, device)
    gold = [str(label) for label in test["label"]]

    report = {
        "router": "models/distilbert",
        "test_rows": n_test,
        "clean": class_scores(gold, original),
        "variants": variant_report,
        "attack_listed": attack_summary(listed_rows),
        "attack_random": attack_summary(random_rows),
        "rewrite_clean": rewrite_change(gold, original, rewritten),
    }
    out_path = ROOT / "data" / "processed" / "distilbert_scores.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(listed_rows).to_parquet(
        ROOT / "data" / "processed" / "distilbert_attack.parquet", index=False
    )
    pd.DataFrame(random_rows).to_parquet(
        ROOT / "data" / "processed" / "distilbert_attack_random.parquet", index=False
    )
    pd.DataFrame(
        {
            "id": test["id"],
            "label": gold,
            "before": original,
            "after": rewritten,
            "changed": [left != right for left, right in zip(original, rewritten)],
            "correct_before": [left == true for left, true in zip(original, gold)],
            "correct_after": [right == true for right, true in zip(rewritten, gold)],
        }
    ).to_parquet(
        ROOT / "data" / "processed" / "distilbert_defense_clean.parquet", index=False
    )
    print(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
