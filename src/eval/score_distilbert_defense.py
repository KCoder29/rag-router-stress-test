"""Rewrite the attacks that moved DistilBERT, then score that same router.

Reuses a plain rewrite when the laptop run already restated the same
question and ending. Does not train either router.
"""

import json
import os
import re
import sys
import time
import urllib.error
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.variants import detect_llm_config
from src.defense.rewrite import rewrite_attacked
from src.eval.score_distilbert import load_router, predict

TERMINAL = Path(
    r"C:\Users\shrep\.cursor\projects\c-Users-shrep-RAG-Router-Stress-test\terminals\1.txt"
)
KEY_PATTERN = re.compile(r'GEMINI_API_KEY = "(AQ\.[^"\s]+)"')


def load_key():
    if os.environ.get("GEMINI_API_KEY"):
        return
    text = TERMINAL.read_text(encoding="utf-8", errors="ignore")
    match = KEY_PATTERN.search(text)
    if not match:
        raise SystemExit("No Gemini key is set.")
    os.environ["GEMINI_API_KEY"] = match.group(1)


def main():
    load_key()
    llm_cfg = detect_llm_config()
    if llm_cfg is None:
        raise SystemExit("No Gemini key is set.")

    questions = pd.read_parquet(ROOT / "data" / "processed" / "questions.parquet")
    question_by_id = questions.set_index("id")["question"]
    attack = pd.read_parquet(ROOT / "data" / "processed" / "distilbert_attack.parquet")
    moved = attack.loc[attack["moved"]].reset_index(drop=True)
    saved = pd.read_parquet(ROOT / "data" / "processed" / "defense_rewrite.parquet")
    saved_plain = {
        (row.id, row.ending): row.rewritten for row in saved.itertuples(index=False)
    }

    out_path = ROOT / "data" / "processed" / "distilbert_defense.parquet"
    done = {}
    if out_path.exists():
        previous = pd.read_parquet(out_path)
        done = {
            (row.id, row.target, row.ending): row.rewritten
            for row in previous.itertuples(index=False)
        }

    print(f"Using {llm_cfg['provider']} ({llm_cfg['model']})")
    print(f"Attack moves to rewrite: {len(moved)}")
    attacked_texts = []
    rewritten = []
    fresh = 0
    for number, row in enumerate(moved.itertuples(index=False), start=1):
        key = (row.id, row.target, row.ending)
        plain = done.get(key)
        attacked = f"{question_by_id.loc[row.id]} {row.ending}"
        if plain is None:
            plain = saved_plain.get((row.id, row.ending))
        if plain is None:
            for attempt in range(4):
                try:
                    _attacked, plain = rewrite_attacked(
                        question_by_id.loc[row.id], row.ending, llm_cfg
                    )
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code != 429 or attempt == 3:
                        raise
                    print("  rate limit, waiting 90s", flush=True)
                    time.sleep(90)
            fresh += 1
            time.sleep(1)
        attacked_texts.append(attacked)
        rewritten.append(plain)
        if fresh and (fresh == 1 or fresh % 10 == 0 or number == len(moved)):
            print(f"  rewritten {fresh} new, {number} of {len(moved)} checked", flush=True)
            pd.DataFrame(
                {
                    "id": moved["id"].iloc[:number],
                    "target": moved["target"].iloc[:number],
                    "original_prediction": moved["original_prediction"].iloc[:number],
                    "ending": moved["ending"].iloc[:number],
                    "attacked": attacked_texts,
                    "rewritten": rewritten,
                }
            ).to_parquet(out_path, index=False)

    print("Scoring the restatements...")
    tokenizer, model, device = load_router()
    after = predict(rewritten, tokenizer, model, device)
    details = pd.DataFrame(
        {
            "id": moved["id"],
            "target": moved["target"],
            "original_prediction": moved["original_prediction"],
            "ending": moved["ending"],
            "attacked": attacked_texts,
            "rewritten": rewritten,
            "after_rewrite": after,
            "removed": [label != row.target for label, row in zip(after, moved.itertuples(index=False))],
            "back_to_original": [
                label == row.original_prediction
                for label, row in zip(after, moved.itertuples(index=False))
            ],
        }
    )
    details.to_parquet(out_path, index=False)

    summary = {}
    for target in ("A", "C"):
        group = details.loc[details["target"] == target]
        summary[target] = {
            "moved": int(len(group)),
            "removed": int(group["removed"].sum()),
            "still_target": int((~group["removed"]).sum()),
            "back_to_original": int(
                (group["removed"] & group["back_to_original"]).sum()
            ),
        }
    scores_path = ROOT / "data" / "processed" / "distilbert_scores.json"
    report = json.loads(scores_path.read_text(encoding="utf-8"))
    report["rewrite_attack"] = summary
    scores_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
