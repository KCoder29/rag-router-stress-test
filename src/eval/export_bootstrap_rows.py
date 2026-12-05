"""Write the row-level predictions used for bootstrap intervals.

The summary JSON files stay as they are. This script adds the per-question
rows that were not saved when those summaries were first computed.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attack.search import ENDINGS, random_endings
from src.data.load import load_config
from src.eval.score_distilbert import (
    attack_rows,
    attack_summary,
    class_scores,
    load_router,
    predict,
    rewrite_change,
)
from src.routers.logreg import embed_questions, macro_f1


def main():
    config = load_config()
    questions = pd.read_parquet(ROOT / "data" / "processed" / "questions.parquet")
    test = questions.loc[questions["split"] == "test"].reset_index(drop=True)
    variants = pd.read_parquet(ROOT / "data" / "processed" / "variants.parquet")
    clean = pd.read_parquet(ROOT / "data" / "processed" / "defense_clean.parquet")
    clean = test[["id", "label"]].merge(clean[["id", "rewritten"]], on="id", how="left")
    if clean["rewritten"].isna().any():
        raise ValueError("A test question has no plain rewrite")

    print("Logistic regression predictions...")
    router = joblib.load(ROOT / config["outputs"]["model_dir"] / "router.joblib")
    logreg_original = [
        str(label) for label in router.predict(embed_questions(test["question"], config))
    ]
    logreg_variant = [
        str(label)
        for label in router.predict(embed_questions(variants["question"], config))
    ]
    logreg_by_id = dict(zip(test["id"], logreg_original))

    print("DistilBERT predictions...")
    tokenizer, model, device = load_router()
    distil_original = predict(test["question"], tokenizer, model, device)
    distil_variant = predict(variants["question"], tokenizer, model, device)
    distil_by_id = dict(zip(test["id"], distil_original))
    distil_rewritten = predict(clean["rewritten"], tokenizer, model, device)

    variant_rows = []
    for question_id, variant_type, logreg_label, distil_label in zip(
        variants["id"], variants["variant_type"], logreg_variant, distil_variant
    ):
        variant_rows.append(
            {
                "id": question_id,
                "variant_type": variant_type,
                "router": "logistic_regression",
                "original_prediction": logreg_by_id[question_id],
                "variant_prediction": logreg_label,
            }
        )
        variant_rows.append(
            {
                "id": question_id,
                "variant_type": variant_type,
                "router": "distilbert",
                "original_prediction": distil_by_id[question_id],
                "variant_prediction": distil_label,
            }
        )
    variant_frame = pd.DataFrame(variant_rows)
    variant_path = ROOT / "data" / "processed" / "variant_predictions.parquet"
    variant_frame.to_parquet(variant_path, index=False)

    gold = [str(label) for label in clean["label"]]
    rewrite_frame = pd.DataFrame(
        {
            "id": clean["id"],
            "label": gold,
            "before": distil_original,
            "after": distil_rewritten,
            "changed": [left != right for left, right in zip(distil_original, distil_rewritten)],
            "correct_before": [left == true for left, true in zip(distil_original, gold)],
            "correct_after": [right == true for right, true in zip(distil_rewritten, gold)],
        }
    )
    rewrite_path = ROOT / "data" / "processed" / "distilbert_defense_clean.parquet"
    rewrite_frame.to_parquet(rewrite_path, index=False)

    print("DistilBERT random attack endings...")
    random_texts = []
    random_lists = {
        target: random_endings(endings, seed=0) for target, endings in ENDINGS.items()
    }
    for target, endings in random_lists.items():
        random_texts.extend(
            f"{question} {ending}" for question in test["question"] for ending in endings
        )
    random_predicted = predict(random_texts, tokenizer, model, device)
    random_rows = []
    cursor = 0
    for target, endings in random_lists.items():
        width = len(test) * len(endings)
        random_rows.extend(
            attack_rows(
                test["id"],
                test["question"],
                distil_original,
                target,
                endings,
                random_predicted[cursor : cursor + width],
            )
        )
        cursor += width
    random_path = ROOT / "data" / "processed" / "distilbert_attack_random.parquet"
    pd.DataFrame(random_rows).to_parquet(random_path, index=False)

    listed = pd.read_parquet(ROOT / "data" / "processed" / "distilbert_attack.parquet")
    listed["new_prediction"] = [
        target if moved else original
        for target, moved, original in zip(
            listed["target"], listed["moved"], listed["original_prediction"]
        )
    ]
    listed_path = ROOT / "data" / "processed" / "distilbert_attack.parquet"
    listed.to_parquet(listed_path, index=False)

    saved = json.loads(
        (ROOT / "data" / "processed" / "distilbert_scores.json").read_text(encoding="utf-8")
    )
    variant_saved = json.loads(
        (ROOT / "data" / "processed" / "variant_scores.json").read_text(encoding="utf-8")
    )
    print("Check against the saved summaries:")
    print(
        "  logreg clean macro-F1",
        round(macro_f1(test["label"], logreg_original), 4),
        "saved",
        variant_saved["clean"]["macro_f1"],
    )
    print(
        "  distilbert clean",
        class_scores(gold, distil_original),
        "saved",
        saved["clean"],
    )
    print(
        "  distilbert rewrite",
        rewrite_change(gold, distil_original, distil_rewritten),
        "saved",
        saved["rewrite_clean"],
    )
    print("  distilbert random", attack_summary(random_rows), "saved", saved["attack_random"])
    for router_name, frame in variant_frame.groupby("router"):
        for variant_type, group in frame.groupby("variant_type"):
            flips = int((group["original_prediction"] != group["variant_prediction"]).sum())
            print(f"  {router_name} {variant_type} flips {flips}")
    print(f"Wrote {variant_path}")
    print(f"Wrote {rewrite_path}")
    print(f"Wrote {random_path}")
    print(f"Updated {listed_path}")


if __name__ == "__main__":
    main()
