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


def main():
    import joblib

    config = load_config()
    questions = pd.read_parquet(ROOT / config["outputs"]["questions"])
    attack = pd.read_parquet(ROOT / "data" / "processed" / "attack_search.parquet")
    llm_cfg = detect_llm_config()
    if llm_cfg is None:
        print(
            "No language-model key is set. "
            "Set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY and run again."
        )
        return
    moved_count = int(attack["moved"].sum())
    print(f"Using {llm_cfg['provider']} ({llm_cfg['model']})")
    print(f"Rewriting {moved_count} attacked test questions...")
    router = joblib.load(ROOT / config["outputs"]["model_dir"] / "router.joblib")
    summary, details = count_removed_moves(
        questions, attack, router, config, llm_cfg
    )
    out_path = ROOT / "data" / "processed" / "defense_rewrite.parquet"
    details.to_parquet(out_path, index=False)
    for target in ["A", "C"]:
        item = summary[target]
        print(
            f"Target {target}: removed {item['removed']} of {item['moved']} moves."
        )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
