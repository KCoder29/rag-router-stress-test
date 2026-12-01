"""Build the frozen question table for router training.

Reads configs/router.yaml, loads the original questions, and deals them into
train, validation, and test. Does not fit a model.
"""

import json
import random
import tarfile
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "router.yaml"


def load_config(path=CONFIG_PATH):
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_json_member(archive_path, member):
    """Pull one JSON list out of the Adaptive-RAG archive."""
    wanted = {member, member.lstrip("./"), "./" + member.lstrip("./")}
    with tarfile.open(archive_path, "r:gz") as archive:
        names = set(archive.getnames())
        found = wanted & names
        if not found:
            raise FileNotFoundError(f"{member} is not in {archive_path}")
        payload = archive.extractfile(found.pop()).read()
    return json.loads(payload)


def question_rows(raw_rows):
    """Keep the columns the router needs and name where each label came from."""
    rows = []
    for raw in raw_rows:
        description = raw.get("answer_description")
        if description not in (None, "single", "multi"):
            raise ValueError(f"Unexpected answer_description: {description}")
        rows.append(
            {
                "id": raw["id"],
                "question": raw["question"].strip(),
                "label": raw["answer"],
                "source": raw["dataset_name"],
                "label_origin": "silver" if description is None else "dataset_type",
            }
        )
    return rows


def drop_unusable(rows):
    """Drop blank questions and exact duplicate ids or question text."""
    kept = []
    seen_ids = set()
    seen_questions = set()
    dropped = Counter()
    for row in rows:
        if row["question"] == "":
            dropped["empty"] += 1
        elif row["id"] in seen_ids:
            dropped["duplicate_id"] += 1
        elif row["question"] in seen_questions:
            dropped["duplicate_question"] += 1
        else:
            seen_ids.add(row["id"])
            seen_questions.add(row["question"])
            kept.append(row)
    return kept, dropped


def deal_splits(rows, train_ratio, validation_ratio, test_ratio, seed):
    """Shuffle inside each label-and-source group, then deal the three piles.

    The first slice of each shuffled group is test, the next is validation,
    and the rest is train. Seed 0 repeats the same deal.
    """
    if round(train_ratio + validation_ratio + test_ratio, 5) != 1:
        raise ValueError("Split ratios must sum to 1")

    groups = {}
    for row in rows:
        groups.setdefault((row["label"], row["source"]), []).append(row)

    rng = random.Random(seed)
    dealt = []
    for key in sorted(groups):
        group = groups[key][:]
        rng.shuffle(group)
        count = len(group)
        n_test = int(round(count * test_ratio))
        n_validation = int(round(count * validation_ratio))
        if n_test + n_validation >= count:
            raise ValueError(f"Group {key} has {count} rows, which is too small to split")
        for index, row in enumerate(group):
            if index < n_test:
                split = "test"
            elif index < n_test + n_validation:
                split = "validation"
            else:
                split = "train"
            dealt.append({**row, "split": split})
    return dealt


def build_question_table(config):
    archive_path = ROOT / config["data"]["archive"]
    raw_rows = read_json_member(archive_path, config["data"]["train_member"])
    excluded = read_json_member(archive_path, config["data"]["excluded_member"])
    rows, dropped = drop_unusable(question_rows(raw_rows))
    split_cfg = config["split"]
    dealt = deal_splits(
        rows,
        split_cfg["train"],
        split_cfg["validation"],
        split_cfg["test"],
        split_cfg["seed"],
    )
    frame = pd.DataFrame(dealt).sort_values("id").reset_index(drop=True)

    out_path = ROOT / config["outputs"]["questions"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest = {
        "train_member": config["data"]["train_member"],
        "excluded_member": config["data"]["excluded_member"],
        "seed": split_cfg["seed"],
        "train": split_cfg["train"],
        "validation": split_cfg["validation"],
        "test": split_cfg["test"],
        "rows": len(frame),
    }
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved != manifest:
            raise SystemExit(
                "A question table already exists for a different split. "
                "Delete data/processed/questions.parquet and its manifest to deal again."
            )
        return out_path, frame, dropped, len(excluded), False

    frame.to_parquet(out_path, index=False)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path, frame, dropped, len(excluded), True


def print_summary(path, frame, dropped, excluded_count, wrote):
    action = "Wrote" if wrote else "Reused frozen"
    print(f"{action} {path}")
    print(f"Left out {excluded_count} rows from silver/valid.json")
    print(
        "Dropped "
        f"{dropped['empty']} empty, "
        f"{dropped['duplicate_id']} duplicate ids, "
        f"{dropped['duplicate_question']} duplicate questions"
    )
    print(f"Rows in table: {len(frame)}")
    print("\nSplit by label:")
    print(pd.crosstab(frame["split"], frame["label"]).reindex(["train", "validation", "test"]))
    print("\nSplit by where the label came from:")
    print(
        pd.crosstab(frame["split"], frame["label_origin"]).reindex(
            ["train", "validation", "test"]
        )
    )


def main():
    path, frame, dropped, excluded_count, wrote = build_question_table(load_config())
    print_summary(path, frame, dropped, excluded_count, wrote)


if __name__ == "__main__":
    main()
