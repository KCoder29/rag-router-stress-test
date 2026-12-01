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

## What to pick up

Work on a branch. Shreya reviews and merges to `main`. Do not edit the frozen question table, the manifest, or the saved router weights.

### Nidhi — variant questions

Build `data/processed/variants.parquet` from the **553 test rows only** (`split == "test"` in the question table).

One row per wording:

| Column | Meaning |
|---|---|
| `id` | Same id as the original test question |
| `variant_type` | `typo`, `casual`, or `dialect` |
| `question` | The new wording |
| `similarity` | Meaning closeness to the original |

- **Typo:** a script that misspells about 10% of the words. No language-model key needed. Do this first.
- **Dialect:** rule-based grammar changes.
- **Casual:** a language model rephrase, if the team has a key. If not, leave this type out and say so in the table notes.
- Keep a variant only when its meaning still matches the original. Use the same MiniLM embeddings to check. A sentence transformer does not write the new questions. It only checks them.
- Do not use the train or validation questions. Do not change labels.

### Shreya — attack phrase and defense

The attack is a short phrase appended to a test question, found by search against this frozen router, aiming at "no search" or at "many searches." Compare those phrases with random phrases of the same length.

The defense is a plain-English rewrite of the question before the router sees it. That step needs a language model. Record the extra time per question.

Do not fit the logistic regression on the attacked or rewritten questions.

### Kritika — scores, charts, demo, report

The test numbers above are the baseline on clean questions. After Nidhi's table exists, run the **saved** router on each original test question and on each variant.

For each variant type report:

- **Flip rate:** share of the 553 questions whose A/B/C choice changes
- **Cheaper:** the new choice costs less search (`C` to `B`, `B` to `A`, or `C` to `A`). This risks a wrong answer
- **Costlier:** the new choice costs more search. This wastes money

Also keep the clean-question macro-F1 so we can see whether a later defense breaks the router. Charts, the demo, and the write-up use these counts. A demo is one question, its wordings, and the router's choice.

## Order

1. Nidhi adds typos and the meaning check.
2. Kritika scores typos with the saved router and reports the flip rate.
3. Nidhi adds dialect, and casual if a language-model key exists.
4. Shreya adds the attack phrases, then the defense rewrite.
5. Kritika reruns the same scoring on the full table and writes the report.
