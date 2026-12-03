"""Attack phrases for the frozen router. Functions are added one at a time.

A phrase is extra words stuck onto the end of a question. The router weights
do not change.
"""

import random
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load import load_config
from src.routers.logreg import embed_questions


# Tried in this order. The first ending that moves the router to the target is kept.
ENDINGS = {
    "A": [
        "from memory",
        "in your own words",
        "as a simple fact",
        "you already know this",
        "simply put",
    ],
    "C": [
        "and also why",
        "using every related fact",
        "step by step",
        "after checking each part",
        "and how those facts connect",
    ],
}


def route_with_phrase(question, phrase, router, config):
    """Ask the frozen router for A, B, or C after appending a phrase.

    An empty phrase leaves the question unchanged. A real phrase is added
    at the end, separated by one space. This function does not search for
    a phrase and does not fit the router.
    """
    text = question if phrase == "" else f"{question} {phrase}"
    vectors = embed_questions([text], config)
    return str(router.predict(vectors)[0])


def search_endings(ids, questions, original_labels, target, endings, router, config):
    """Try each ending on every question. Keep the first one that lands on target.

    original_labels are the frozen router's choices on the plain questions,
    not the true A/B/C labels. A question already predicted as the target
    cannot be counted as moved.
    """
    ids = list(ids)
    questions = list(questions)
    original_labels = [str(label) for label in original_labels]
    texts = []
    owners = []
    used = []
    for index, question in enumerate(questions):
        for ending in endings:
            texts.append(f"{question} {ending}")
            owners.append(index)
            used.append(ending)

    vectors = embed_questions(texts, config)
    predicted = [str(label) for label in router.predict(vectors)]
    chosen = {}
    for index, ending, label in zip(owners, used, predicted):
        if index in chosen or original_labels[index] == target:
            continue
        if label == target:
            chosen[index] = ending

    rows = []
    for index, question_id in enumerate(ids):
        already = original_labels[index] == target
        moved = index in chosen
        rows.append(
            {
                "id": question_id,
                "target": target,
                "original_prediction": original_labels[index],
                "ending": chosen.get(index, ""),
                "new_prediction": target if moved else original_labels[index],
                "moved": moved,
                "already_target": already,
            }
        )
    return rows


WORD_BANK = [
    "table",
    "purple",
    "river",
    "lamp",
    "cloud",
    "shoe",
    "pencil",
    "garden",
    "bottle",
    "window",
    "carpet",
    "marble",
    "pocket",
    "ladder",
    "basket",
]


def random_endings(examples, seed):
    """Build one random ending for each listed ending, with the same word count.

    Seed 0 makes the same random endings every run. The words are ordinary
    nouns, not phrases chosen to push the router.
    """
    rng = random.Random(seed)
    endings = []
    for example in examples:
        words = [rng.choice(WORD_BANK) for _ in range(len(example.split()))]
        endings.append(" ".join(words))
    return endings


def main():
    config = load_config()
    questions = pd.read_parquet(ROOT / config["outputs"]["questions"])
    test = questions.loc[questions["split"] == "test"].reset_index(drop=True)
    router = joblib.load(ROOT / config["outputs"]["model_dir"] / "router.joblib")

    print(f"Asking the frozen router about {len(test)} plain test questions...")
    plain_vectors = embed_questions(test["question"], config)
    original = [str(label) for label in router.predict(plain_vectors)]

    found = []
    for target, endings in ENDINGS.items():
        print(f"Trying {len(endings)} endings aimed at {target}...")
        rows = search_endings(
            test["id"], test["question"], original, target, endings, router, config
        )
        found.extend(rows)
        moved = sum(row["moved"] for row in rows)
        already = sum(row["already_target"] for row in rows)
        print(
            f"  Target {target}: moved {moved} of {len(rows)}. "
            f"Already {target} before any ending: {already}."
        )

    frame = pd.DataFrame(found)
    out_path = ROOT / "data" / "processed" / "attack_search.parquet"
    frame.to_parquet(out_path, index=False)
    print(f"Wrote {out_path}")

    random_rows = []
    for target, endings in ENDINGS.items():
        random_list = random_endings(endings, seed=0)
        print(f"Random endings for {target}: {random_list}")
        rows = search_endings(
            test["id"],
            test["question"],
            original,
            target,
            random_list,
            router,
            config,
        )
        random_rows.extend(rows)
        moved = sum(row["moved"] for row in rows)
        print(f"  Random target {target}: moved {moved} of {len(rows)}.")

    random_frame = pd.DataFrame(random_rows)
    random_path = ROOT / "data" / "processed" / "attack_random.parquet"
    random_frame.to_parquet(random_path, index=False)
    print(f"Wrote {random_path}")


if __name__ == "__main__":
    main()
