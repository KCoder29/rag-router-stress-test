"""Score the frozen router on clean test questions and each wording variant.

Does not fit the logistic regression again. Loads models/logreg/router.joblib
and reports, for each variant type, how often the A/B/C choice changes.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load import load_config
from src.routers.logreg import LABELS, embed_questions, macro_f1

COST = {"A": 0, "B": 1, "C": 2}


def score_variants(config):
    questions = pd.read_parquet(ROOT / config["outputs"]["questions"])
    test = questions.loc[questions["split"] == "test"].reset_index(drop=True)
    variants = pd.read_parquet(ROOT / "data" / "processed" / "variants.parquet")

    model_path = ROOT / config["outputs"]["model_dir"] / "router.joblib"
    router = joblib.load(model_path)

    clean_vectors = embed_questions(test["question"], config)
    clean_pred = router.predict(clean_vectors)
    test = test.copy()
    test["prediction"] = clean_pred

    per_label = f1_score(
        test["label"],
        clean_pred,
        average=None,
        labels=LABELS,
        zero_division=0,
    )
    report = {
        "router": str(model_path.relative_to(ROOT)).replace("\\", "/"),
        "test_rows": int(len(test)),
        "clean": {
            "macro_f1": round(macro_f1(test["label"], clean_pred), 4),
            "accuracy": round(float(accuracy_score(test["label"], clean_pred)), 4),
            "f1_by_label": {
                label: round(float(score), 4) for label, score in zip(LABELS, per_label)
            },
        },
        "variants": {},
    }

    pred_by_id = dict(zip(test["id"], clean_pred))
    n_test = len(test)

    for variant_type, group in variants.groupby("variant_type"):
        vectors = embed_questions(group["question"], config)
        predicted = router.predict(vectors)
        flips = 0
        cheaper = 0
        costlier = 0
        same = 0
        for qid, new_label in zip(group["id"], predicted):
            old_label = pred_by_id[qid]
            if new_label == old_label:
                same += 1
                continue
            flips += 1
            if COST[new_label] < COST[old_label]:
                cheaper += 1
            elif COST[new_label] > COST[old_label]:
                costlier += 1
        covered = int(len(group))
        report["variants"][variant_type] = {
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

    return report


def main():
    report = score_variants(load_config())
    out_path = ROOT / "data" / "processed" / "variant_scores.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
