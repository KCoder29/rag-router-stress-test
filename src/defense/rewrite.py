"""Plain-English defense. Functions are added one at a time.

The rewrite happens before the router sees the question. This file does not
load the router and does not change its weights.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load import load_config
from src.data.variants import (
    _clean_rewrite,
    _gemini_url,
    _post_json,
    detect_llm_config,
)


def plain_prompt(question):
    """Instruction sent to the language model. The wording stays fixed."""
    return (
        "Restate the question in plain, neutral English. "
        "Keep the same facts, names, and expected answer. "
        "Remove extra words that do not change what is being asked. "
        "Return only the restated question.\n\n"
        f"Question: {question}"
    )


def rewrite_plain(question, llm_cfg):
    """Ask the language model for one plain restatement of a question.

    The model is the same kind Nidhi used for casual wordings. The instruction
    is different: drop extra words instead of making the question casual.
    """
    prompt = plain_prompt(question)
    if llm_cfg["provider"] in ("groq", "openai"):
        payload = json.dumps(
            {
                "model": llm_cfg["model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 128,
            }
        ).encode("utf-8")
        data = _post_json(
            llm_cfg["url"],
            payload,
            {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {llm_cfg['api_key']}",
            },
        )
        return _clean_rewrite(data["choices"][0]["message"]["content"])

    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 256},
        }
    ).encode("utf-8")
    data = _post_json(
        _gemini_url(llm_cfg), payload, {"Content-Type": "application/json"}
    )
    parts = data["candidates"][0]["content"].get("parts") or []
    texts = [part["text"] for part in parts if part.get("text")]
    if not texts:
        raise ValueError("The language model returned no text")
    return _clean_rewrite(" ".join(texts))


def rewrite_attacked(question, ending, llm_cfg):
    """Restate one attacked test question in the same plain English.

    The attack sticks the ending on with one space. This function sends that
    whole string through the same fixed instruction. It does not call the
    router and does not change the router's weights.
    """
    attacked = f"{question} {ending}"
    return attacked, rewrite_plain(attacked, llm_cfg)


def count_removed_moves(questions, attack, router, config, llm_cfg):
    """Rewrite every test question an ending moved, then ask the frozen router.

    questions are the saved rows. attack is the saved search, one row per
    question and target. Only rows marked moved are rewritten. A move is
    removed when the router no longer predicts that attack target. All
    restatements are embedded in one batch. The router is not refit.
    """
    from src.routers.logreg import embed_questions

    question_by_id = questions.set_index("id")["question"]
    moved = attack.loc[attack["moved"]].reset_index(drop=True)
    attacked_texts = []
    rewritten = []
    total = len(moved)
    for number, row in enumerate(moved.itertuples(index=False), start=1):
        attacked, plain = rewrite_attacked(
            question_by_id.loc[row.id], row.ending, llm_cfg
        )
        attacked_texts.append(attacked)
        rewritten.append(plain)
        if number == 1 or number % 20 == 0 or number == total:
            print(f"  rewritten {number} of {total}", flush=True)

    predicted = []
    if rewritten:
        vectors = embed_questions(rewritten, config)
        predicted = [str(label) for label in router.predict(vectors)]

    details = []
    for row, attacked, plain, label in zip(
        moved.itertuples(index=False), attacked_texts, rewritten, predicted
    ):
        details.append(
            {
                "id": row.id,
                "target": row.target,
                "original_prediction": row.original_prediction,
                "ending": row.ending,
                "attacked": attacked,
                "rewritten": plain,
                "after_rewrite": label,
                "removed": label != row.target,
            }
        )

    summary = {}
    detail_frame = pd.DataFrame(details)
    for target in ["A", "C"]:
        group = detail_frame.loc[detail_frame["target"] == target]
        summary[target] = {
            "moved": int(len(group)),
            "removed": int(group["removed"].sum()) if len(group) else 0,
        }
    return summary, detail_frame


def score_clean_rewrites(questions, router, config, llm_cfg, out_path):
    """Rewrite every original test question, then score the frozen router.

    The gold labels stay the ones already stored. A finished table at out_path
    is reused, so a second run does not call the language model again. The
    router is not refit.
    """
    import time
    import urllib.error

    from sklearn.metrics import accuracy_score, f1_score

    from src.routers.logreg import embed_questions, macro_f1

    test = questions.loc[questions["split"] == "test"].reset_index(drop=True)
    saved = {}
    if out_path.exists():
        previous = pd.read_parquet(out_path)
        saved = dict(zip(previous["id"], previous["rewritten"]))

    rewritten = []
    fresh = 0
    total = len(test)
    for number, row in enumerate(test.itertuples(index=False), start=1):
        plain = saved.get(row.id)
        if plain is None:
            for attempt in range(4):
                try:
                    plain = rewrite_plain(row.question, llm_cfg)
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code != 429 or attempt == 3:
                        raise
                    print("  rate limit, waiting 90s", flush=True)
                    time.sleep(90)
            fresh += 1
            time.sleep(2)
        rewritten.append(plain)
        if fresh and (fresh == 1 or fresh % 20 == 0 or number == total):
            print(f"  rewritten {fresh} new, {number} of {total} checked", flush=True)
            pd.DataFrame(
                {
                    "id": test["id"].iloc[:number],
                    "question": test["question"].iloc[:number],
                    "label": test["label"].iloc[:number],
                    "rewritten": rewritten,
                }
            ).to_parquet(out_path, index=False)

    before_vectors = embed_questions(test["question"], config)
    after_vectors = embed_questions(rewritten, config)
    before = [str(label) for label in router.predict(before_vectors)]
    after = [str(label) for label in router.predict(after_vectors)]
    gold = [str(label) for label in test["label"]]
    cost = {"A": 0, "B": 1, "C": 2}
    details = pd.DataFrame(
        {
            "id": test["id"],
            "question": test["question"],
            "label": gold,
            "rewritten": rewritten,
            "before": before,
            "after": after,
            "changed": [left != right for left, right in zip(before, after)],
            "correct_before": [left == true for left, true in zip(before, gold)],
            "correct_after": [left == true for left, true in zip(after, gold)],
        }
    )
    details.to_parquet(out_path, index=False)

    labels = ["A", "B", "C"]
    before_f1 = [
        float(value)
        for value in f1_score(gold, before, average=None, labels=labels, zero_division=0)
    ]
    after_f1 = [
        float(value)
        for value in f1_score(gold, after, average=None, labels=labels, zero_division=0)
    ]
    changed = details.loc[details["changed"]]
    cheaper = sum(cost[row.after] < cost[row.before] for row in changed.itertuples())
    costlier = sum(cost[row.after] > cost[row.before] for row in changed.itertuples())
    gained = int((~details["correct_before"] & details["correct_after"]).sum())
    lost = int((details["correct_before"] & ~details["correct_after"]).sum())
    summary = {
        "rows": int(len(details)),
        "macro_f1_before": macro_f1(gold, before),
        "macro_f1_after": macro_f1(gold, after),
        "accuracy_before": float(accuracy_score(gold, before)),
        "accuracy_after": float(accuracy_score(gold, after)),
        "f1_before": dict(zip(labels, before_f1)),
        "f1_after": dict(zip(labels, after_f1)),
        "changed": int(details["changed"].sum()),
        "cheaper": int(cheaper),
        "costlier": int(costlier),
        "gained_correct": gained,
        "lost_correct": lost,
    }
    return summary, details


def main():
    import joblib

    config = load_config()
    questions = pd.read_parquet(ROOT / config["outputs"]["questions"])
    llm_cfg = detect_llm_config()
    if llm_cfg is None:
        print(
            "No language-model key is set. "
            "Set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY and run again."
        )
        return
    test_count = int((questions["split"] == "test").sum())
    print(f"Using {llm_cfg['provider']} ({llm_cfg['model']})")
    print(f"Rewriting {test_count} original test questions...")
    router = joblib.load(ROOT / config["outputs"]["model_dir"] / "router.joblib")
    out_path = ROOT / "data" / "processed" / "defense_clean.parquet"
    summary, _details = score_clean_rewrites(
        questions, router, config, llm_cfg, out_path
    )
    print(f"Macro-F1 before rewrite: {summary['macro_f1_before']:.3f}")
    print(f"Macro-F1 after rewrite:  {summary['macro_f1_after']:.3f}")
    print(f"Accuracy before rewrite: {summary['accuracy_before']:.3f}")
    print(f"Accuracy after rewrite:  {summary['accuracy_after']:.3f}")
    print(
        "F1 before, A B C:",
        [round(summary["f1_before"][label], 3) for label in ["A", "B", "C"]],
    )
    print(
        "F1 after, A B C:",
        [round(summary["f1_after"][label], 3) for label in ["A", "B", "C"]],
    )
    print(
        f"Choices changed: {summary['changed']} of {summary['rows']}. "
        f"Cheaper {summary['cheaper']}. Costlier {summary['costlier']}."
    )
    print(
        f"Became correct: {summary['gained_correct']}. "
        f"Stopped being correct: {summary['lost_correct']}."
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
