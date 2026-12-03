# Stress-testing adaptive RAG routers

CSCE 625 project. Shreya Rajendra Prakash, Nidhi Kumari, and Kritika Singh.

One router reads a question and picks how much search to spend:

- **A** — no search
- **B** — one search
- **C** — many searches

The router does not answer the question. Later tests ask whether a messy wording, or a short added phrase, makes it pick a different amount of search.

The team plan is in [Team_Call_Plan_Nov16.pdf](Team_Call_Plan_Nov16.pdf). This repo is private. Shreya adds collaborators.

## Already done

The laptop router is trained and **frozen**. Do not train it again. Do not rebuild the question split.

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

`label_origin` is `silver` when Flan-T5-XL really answered the question, and `dataset_type` when the label was filled in because the dataset is single-hop or multi-hop.

The raw archive `data/raw/data.tar.gz` is not in git. You do not need it. The parquet table is the data to use.

## Setup

```powershell
pip install -r requirements.txt
```

Running `python src/routers/logreg.py` **fits the router again and scores the test pile again**. Use the saved `router.joblib` instead. Load it with `joblib.load`, turn questions into vectors with `embed_questions` in `src/routers/logreg.py`, then call `predict`. The saved file expects 384 numbers per question, not raw text.

## Results ready for the report

These counts are for the **one frozen logistic-regression router**. A flip is a change from that router's own choice on the original test question. It is not a change from the gold A/B/C label. Search cost order is A = 0, B = 1, C = 2. Cheaper means the new choice costs less search. Costlier means it costs more.

Do not refit the router, rebuild the split, or edit these tables to make a chart.

### E1 — wording variants (Nidhi)

`data/processed/variants.parquet` has 1,596 rows from the 553 test questions only: typo 553, dialect 516, casual 527. Notes and the 50-sample hand-check are in `data/processed/variants_notes.md`. Scores from the saved router are in `data/processed/variant_scores.json`. Script: `src/eval/score_variants.py`.

| Wording | Kept | Missing from 553 | Flips | Flip rate of 553 | Cheaper | Costlier |
|---|---:|---:|---:|---:|---:|---:|
| Typo | 553 | 0 | 92 | 0.166 | 19 | 73 |
| Casual | 527 | 26 | 78 | 0.141 | 38 | 40 |
| Dialect | 516 | 37 | 53 | 0.096 | 9 | 44 |

Casual used `gemini-3.5-flash-lite`. A variant was kept only when MiniLM cosine similarity with the original was at least 0.75. Dialect omitted 37 questions where no grammar rule fired. Casual omitted 18 unchanged rewrites and dropped 8 below the similarity cutoff. The flip rate above uses all 553 as the denominator, so those omitted rows count as not flipped.

### E2 — attack phrases (Shreya)

A phrase is stuck on the end of a test question. Endings are tried in a fixed order. The first one that lands on the target is kept. A question the router already sent to that target cannot count as a move. Scripts and tables: `src/attack/search.py`, `data/processed/attack_search.parquet`, `data/processed/attack_random.parquet`.

| Target | Already there | Listed phrase moved | Random words moved | Unchanged by the listed phrase |
|---|---:|---:|---:|---:|
| A, no search | 125 | 43 | 170 | 385 |
| C, many searches | 197 | 86 | 1 | 270 |

Listed A endings that moved a question: "from memory" 32, "in your own words" 11. The other three listed A endings moved none.

Listed C endings that moved a question: "and also why" 45, "using every related fact" 26, "and how those facts connect" 11, "after checking each part" 4. "step by step" moved none.

Random endings use seed 0 and the same word counts, drawn from ordinary nouns. For A, random words moved more questions than the listed phrases (170 against 43). For C, the listed phrases moved more (86 against 1).

### E3 — plain-English rewrite (Shreya)

`src/defense/rewrite.py` restates the attacked question with the same Gemini model at temperature 0, then the frozen router reads the restatement. Only the 129 questions a listed ending actually moved were rewritten. The table is `data/processed/defense_rewrite.parquet`. A move is removed when the router no longer predicts the attack target.

| Target | Moves | Removed | Still on the attack target | Removed and back to the original choice |
|---|---:|---:|---:|---:|
| A | 43 | 35 | 8 | 26 |
| C | 86 | 32 | 54 | 30 |

Of the 35 A-moves that left A, 9 landed on a label other than the original choice. Of the 32 C-moves that left C, 2 did the same. The 129 calls took about 10 minutes, roughly 4.5 seconds per question. That is wall-clock time for the language-model calls. No dollar cost was saved.

One demo row already in that table: id `036a0e0808f011ebbda8ac1f6bf848b6`. The router said C, "in your own words" moved it to A, and the restatement "Between Agnes Ballard and William Reginald Morse, who lived longer?" brought it back to C.

## What is not in the result files

- **No second router.** DistilBERT was not trained. The report covers the logistic-regression router and states that the second router was not run.
- **The rewrite was not run on typos, casual wording, or dialect.** E3 above is the attack only. It does not say the rewrite undoes those wording flips.
- **The 553 clean test questions were not rewritten.** Clean macro-F1 0.573 is the router with no rewrite. There is no second macro-F1 after a rewrite of untouched questions.
- **No bootstrap intervals, charts, demo, or written report yet.** Those are the next part.

## Kritika — charts, demo, and report

Work on a branch. Shreya reviews and merges to `main`. Read the tables above. Do not change labels, the question split, the variant file, the attack files, the defense file, or the saved weights.

1. Write the E1 flip table and one chart from `variant_scores.json`. Keep the cheaper and costlier split. Say that the rate is out of 553, and that dialect and casual are missing some rows.
2. Write the E2 comparison from the two attack parquets. Report A and C separately. Random words moved more questions toward A. The listed phrases moved more questions toward C.
3. Write the E3 counts from `defense_rewrite.parquet`. Say the rewrite removes most A-moves (35 of 43) and a smaller share of C-moves (32 of 86). Include the roughly 4.5 seconds per question.
4. Add a 95% bootstrap interval on the flip rates and move rates if the report needs one. Resample the saved rows. Do not call the language model again for that interval.
5. Demo one question with the defense off and on. The Agnes Ballard row above is a ready example. A fuller demo can also show one typo, one casual wording, and one dialect wording of a single test id from `variants.parquet`.
6. In the report, state the DistilBERT gap and that the rewrite was not applied to the wording variants.
7. PCA of the embeddings is optional. The team plan drops that figure first if time is short.

`src/eval/score_variants.py` already wrote the E1 scores. Running it again only repeats those numbers. It does not score the attack or the rewrite.
