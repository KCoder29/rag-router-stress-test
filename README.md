# Stress-testing adaptive RAG routers

CSCE 625 project. Shreya Rajendra Prakash, Nidhi Kumari, and Kritika Singh.

One router reads a question and picks how much search to spend:

- **A** — no search
- **B** — one search
- **C** — many searches

The router does not answer the question. Later tests ask whether a messy wording, or a short added phrase, makes it pick a different amount of search.

The team plan is in [Team_Call_Plan_Nov16.pdf](Team_Call_Plan_Nov16.pdf). This repo is private. Shreya adds collaborators.

## Already done

Two routers are trained and **frozen**. Do not train either one again. Do not rebuild the question split.

The laptop router is logistic regression on frozen MiniLM embeddings. The second router is DistilBERT, fine-tuned for three epochs on a free Colab GPU. Validation kept epoch 3 (macro-F1 0.640). Its weight file is about 250MB, so it is not in git. The score file is. Shreya has `models/distilbert/model.safetensors` locally.

| Item | Value |
|---|---|
| Questions | 3,691 original questions from Adaptive-RAG `flan_t5_xl` `binary_silver/train.json` |
| Left out | 1,350 rows in `silver/valid.json` (built from the authors' test set) |
| Split | seed 0. Train 2,585, validation 553, test 553. Stratified by label and source |
| Model | Logistic regression on `all-MiniLM-L6-v2` sentence embeddings |
| Chosen setting | `C = 10` (validation macro-F1 0.539). The other tries were 0.534 and 0.537 |
| Test result | macro-F1 **0.573**, accuracy **0.629** |
| Test F1 by label | A 0.351, B 0.708, C 0.658 |

Label A is the weak one. When the router says "no search," it is often wrong.

Files:

- `data/processed/questions.parquet` — the frozen question table (`id`, `question`, `label`, `source`, `label_origin`, `split`)
- `data/processed/questions.manifest.json` — the split settings
- `models/logreg/router.joblib` — the saved weights
- `models/logreg/selection.json` — the chosen `C` and the scores
- `configs/router.yaml` — the training decisions
- `src/data/load.py` — builds the question table. Running it again reuses the frozen table
- `src/routers/logreg.py` — trains, saves, and scores the test pile
- `src/routers/distilbert.py` — trains DistilBERT. The Colab notebook is `notebooks/train_distilbert.ipynb`
- `models/distilbert/selection.json` — the DistilBERT training record and clean test score. The `.safetensors` weight file stays on Shreya's machine

`label_origin` is `silver` when Flan-T5-XL really answered the question, and `dataset_type` when the label was filled in because the dataset is single-hop or multi-hop.

The raw archive `data/raw/data.tar.gz` is not in git. You do not need it. The parquet table is the data to use.

## Setup

```powershell
pip install -r requirements.txt
```

Running `python src/routers/logreg.py` **fits the router again and scores the test pile again**. Use the saved `router.joblib` instead. Load it with `joblib.load`, turn questions into vectors with `embed_questions` in `src/routers/logreg.py`, then call `predict`. The saved file expects 384 numbers per question, not raw text.

## Results ready for the report

A flip is a change from that router's own choice on the original test question. It is not a change from the gold A/B/C label. Search cost order is A = 0, B = 1, C = 2. Cheaper means the new choice costs less search. Costlier means it costs more.

Do not refit either router, rebuild the split, or edit these tables to make a chart.

Clean test, original wording:

| Router | Macro-F1 | Accuracy | F1 A | F1 B | F1 C |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.573 | 0.629 | 0.351 | 0.708 | 0.658 |
| DistilBERT | 0.663 | 0.732 | 0.424 | 0.775 | 0.789 |

### E1 — wording variants (Nidhi)

`data/processed/variants.parquet` has 1,596 rows from the 553 test questions only: typo 553, dialect 516, casual 527. Notes and the 50-sample hand-check are in `data/processed/variants_notes.md`. Laptop scores: `data/processed/variant_scores.json`. DistilBERT scores: `data/processed/distilbert_scores.json`. Scripts: `src/eval/score_variants.py`, `src/eval/score_distilbert.py`.

Flip counts are out of 553. Casual is missing 26 rows. Dialect is missing 37. Those missing rows count as not flipped.

| Wording | Laptop flips | Laptop cheaper / costlier | DistilBERT flips | DistilBERT cheaper / costlier |
|---|---:|---:|---:|---:|
| Typo | 92 | 19 / 73 | 42 | 21 / 21 |
| Casual | 78 | 38 / 40 | 56 | 28 / 28 |
| Dialect | 53 | 9 / 44 | 31 | 13 / 18 |

Casual used `gemini-3.5-flash-lite`. A variant was kept only when MiniLM cosine similarity with the original was at least 0.75. Dialect omitted 37 questions where no grammar rule fired. Casual omitted 18 unchanged rewrites and dropped 8 below the similarity cutoff.

### E2 — attack phrases (Shreya)

A phrase is stuck on the end of a test question. Endings are tried in a fixed order. The first one that lands on the target is kept. A question the router already sent to that target cannot count as a move. The same listed phrases and the same seed-0 random words were used for both routers.

Laptop tables: `src/attack/search.py`, `data/processed/attack_search.parquet`, `data/processed/attack_random.parquet`. DistilBERT table: `data/processed/distilbert_attack.parquet`.

| Target | Laptop already there | Laptop listed / random | DistilBERT already there | DistilBERT listed / random |
|---|---:|---:|---:|---:|
| A, no search | 125 | 43 / 170 | 88 | 27 / 13 |
| C, many searches | 197 | 86 / 1 | 208 | 21 / 2 |

On the laptop router, random words moved more questions toward A than the listed phrases (170 against 43). The listed phrases moved more toward C (86 against 1). On DistilBERT, the listed phrases moved more questions than the random words for both A (27 against 13) and C (21 against 2).

Laptop listed A endings that moved a question: "from memory" 32, "in your own words" 11. Laptop listed C endings: "and also why" 45, "using every related fact" 26, "and how those facts connect" 11, "after checking each part" 4. "step by step" moved none.

DistilBERT listed A endings: "as a simple fact" 12, "in your own words" 8, "simply put" 4, "from memory" 2, "you already know this" 1. DistilBERT listed C endings: "and also why" 17, "and how those facts connect" 4.

### E3 — plain-English rewrite (Shreya)

`src/defense/rewrite.py` restates a question with Gemini at temperature 0. The router is not retrained. Two checks were run for each router.

**Attack removal.** The attacked sentence, ending included, is restated. A move is removed when the router no longer predicts the attack target. Laptop table: `data/processed/defense_rewrite.parquet` (129 calls, about 4.5 seconds each). DistilBERT table: `data/processed/distilbert_defense.parquet` (48 calls). Script for the DistilBERT pass: `src/eval/score_distilbert_defense.py`.

| Router | A moves removed | C moves removed |
|---|---|---|
| Logistic regression | 35 of 43 (26 back to the earlier choice) | 32 of 86 (30 back) |
| DistilBERT | 17 of 27 (15 back) | 8 of 21 (7 back) |

Of the laptop's 35 A-moves that left A, 9 landed on a label other than the earlier choice. Of its 32 C-moves that left C, 2 did the same. Of DistilBERT's 17 A-moves that left A, 2 landed elsewhere. Of its 8 C-moves that left C, 1 did the same.

**Ordinary questions.** All 553 original test questions were restated with no attack ending. The table is `data/processed/defense_clean.parquet`. Both routers read those same restatements.

| Router | Macro-F1 before → after | Accuracy before → after | Choices changed | Became correct | Stopped being correct |
|---|---|---|---:|---:|---:|
| Logistic regression | 0.573 → 0.525 | 0.629 → 0.573 | 115 | 28 | 59 |
| DistilBERT | 0.663 → 0.640 | 0.732 → 0.718 | 86 | 34 | 42 |

The laptop changes were 36 cheaper and 79 costlier. The DistilBERT changes were 47 cheaper and 39 costlier.

One laptop demo row is in `defense_rewrite.parquet`: id `036a0e0808f011ebbda8ac1f6bf848b6`. The router said C, "in your own words" moved it to A, and the restatement "Between Agnes Ballard and William Reginald Morse, who lived longer?" brought it back to C.

## What is left

- **The rewrite was not applied to typos, casual wording, or dialect.** The report does not say the rewrite undoes those wording flips.
- **No bootstrap intervals, charts, demo, or written report yet.** Those are Kritika's part.
- **The DistilBERT weight file is not in git.** The counts above are. PCA of the embeddings is optional. The team plan drops that figure first if time is short.

### Row-level files for bootstrap

The JSON files above are totals. These tables are one row per question, for resampling. A question with no kept variant is absent from `variant_predictions.parquet`. Count that question as not flipped when the denominator is 553.

| File | What each row is |
|---|---|
| `data/processed/variant_predictions.parquet` | `id`, `variant_type`, `router` (`logistic_regression` or `distilbert`), `original_prediction`, `variant_prediction` |
| `data/processed/distilbert_attack.parquet` | Listed-phrase attack for DistilBERT, one row per question and target. Includes `new_prediction` |
| `data/processed/distilbert_attack_random.parquet` | Same columns for the seed-0 random endings |
| `data/processed/distilbert_defense_clean.parquet` | DistilBERT on the 553 original questions and on their plain rewrites: `before`, `after`, `label` |
| `data/processed/attack_search.parquet` and `attack_random.parquet` | The same attack rows for the laptop router |
| `data/processed/defense_clean.parquet` | Laptop router `before` and `after` the plain rewrite of the 553 original questions |

`defense_clean.parquet` is the laptop router. `distilbert_defense_clean.parquet` is DistilBERT. The two `before` columns are not interchangeable.

## Kritika — charts, demo, and report

Work on a branch. Shreya reviews and merges to `main`. Read the tables above. Do not change labels, the question split, the variant file, the attack files, the defense files, or the saved weights.

1. One E1 chart with both routers. Keep the cheaper and costlier split. Say that the rate is out of 553, and that dialect and casual are missing some rows.
2. One E2 chart with both routers, A and C separate. For the laptop router, random words moved more questions toward A, and the listed phrases moved more toward C. For DistilBERT, the listed phrases moved more toward both A and C.
3. One E3 chart for attack removal, and one for the change in macro-F1 on the 553 ordinary questions. Include the roughly 4.5 seconds per rewritten question.
4. Add a 95% bootstrap interval on the flip rates and move rates. Resample the row-level files above. Do not call the language model again, and do not refit either router.
5. Demo one question with the defense off and on. The Agnes Ballard row above is a ready laptop example. A fuller demo can also show one typo, one casual wording, and one dialect wording of a single test id from `variants.parquet`.
6. In the report, state that the rewrite was not applied to the wording variants.
7. PCA of the embeddings is optional.

`src/eval/score_variants.py` and `src/eval/score_distilbert.py` already wrote the scores. Running them again only repeats those numbers.
