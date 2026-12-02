"""Build variant wordings from the frozen test split for router stress-testing.

Reads data/processed/questions.parquet (test split only: 553 rows), applies
typo and rule-based dialect transformations (plus optional LLM casual rewrites
if an API key is configured), filters variants by MiniLM cosine similarity to
preserve original meaning, and writes data/processed/variants.parquet.
"""

import argparse
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load import load_config

DEFAULT_MIN_SIMILARITY = 0.75
DEFAULT_TYPO_RATE = 0.10
MAX_TYPO_ATTEMPTS = 8

QWERTY_NEIGHBORS = {
    "a": "qwsz",
    "b": "vghn",
    "c": "xdfv",
    "d": "serfcx",
    "e": "wsdr",
    "f": "drtgvc",
    "g": "ftyhbv",
    "h": "gyujnb",
    "i": "ujko",
    "j": "huikmn",
    "k": "jiolm",
    "l": "kop",
    "m": "njk",
    "n": "bhjm",
    "o": "iklp",
    "p": "ol",
    "q": "wa",
    "r": "edft",
    "s": "awedxz",
    "t": "rfgy",
    "u": "yhji",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tghu",
    "z": "asx",
}

# Documented subset of Multi-VALUE / eWAVE morphosyntactic resources.
REL_NOUNS = (
    r"(?:person|people|man|men|woman|women|actor|actress|director|player|author|"
    r"writer|singer|artist|leader|president|king|queen|emperor|poet|painter|"
    r"composer|musician|scientist|doctor|teacher|student|students|coach|general|"
    r"founder|member|character|characters|one|anyone|someone|boy|girl|guy|child|"
    r"children|politician|governor|senator|prime minister|host|producer|team|"
    r"company|film|movie|book|song|album|band|group|agency|organization|"
    r"university|college|school|city|town|country|state|empire|kingdom|ship|"
    r"building|club|show|series|game|award|law|act|work|ensemble|war|treaty|"
    r"novel|play|single|newspaper|magazine|river|mountain|lake|island|village|"
    r"bridge|church|station|hospital|museum|hotel|restaurant|park|league|employer)"
)

PAST_PARTICIPLES = (
    r"(?:born|killed|buried|founded|created|established|filmed|made|written|"
    r"released|located|built|formed|started|ended|moved|raised|educated|married|"
    r"held|played|recorded|published|invented|discovered|named|produced|directed|"
    r"designed|developed|opened|closed|adopted|banned|crowned|elected|assassinated|"
    r"executed|captured|defeated|awarded|signed|composed|painted|constructed|"
    r"destroyed|brought|used|called|set|shot|staged|based|known|won|lost|sold|"
    r"chosen|selected|appointed|nominated|inducted|introduced|launched|"
    r"completed|finished|situated|stationed|quartered|headquartered|taught|"
    r"cremated|interred|passed|enacted|ratified|split|divided|involved|modified|"
    r"adapted|handled|aired|seen|heard|blocked|stopped|pushed|ordered|forced|"
    r"allowed|required|considered|expected|supposed|believed|reported|claimed|"
    r"shown|given|taken|driven|spoken|broken|drawn|thrown|worn|grown|kept|sent|"
    r"paid|told|elected|appointed|crowned|recognized|celebrated|remembered)"
)

V3SG_DROP_S = {
    "plays": "play",
    "lives": "live",
    "hosts": "host",
    "employs": "employ",
    "holds": "hold",
    "makes": "make",
    "gives": "give",
    "takes": "take",
    "runs": "run",
    "leads": "lead",
    "means": "mean",
    "includes": "include",
    "contains": "contain",
    "produces": "produce",
    "uses": "use",
    "calls": "call",
    "serves": "serve",
    "represents": "represent",
    "operates": "operate",
    "borders": "border",
    "connects": "connect",
    "belongs": "belong",
    "appears": "appear",
    "occurs": "occur",
    "starts": "start",
    "ends": "end",
    "wins": "win",
    "owns": "own",
    "wears": "wear",
    "grows": "grow",
    "flows": "flow",
    "flies": "fly",
    "keeps": "keep",
    "brings": "bring",
    "buys": "buy",
    "sells": "sell",
    "tells": "tell",
    "shows": "show",
    "finds": "find",
    "knows": "know",
    "thinks": "think",
    "feels": "feel",
    "sees": "see",
    "hears": "hear",
    "comes": "come",
    "goes": "go",
    "gets": "get",
    "wants": "want",
    "needs": "need",
    "likes": "like",
    "loves": "love",
    "works": "work",
    "helps": "help",
    "moves": "move",
    "turns": "turn",
    "opens": "open",
    "closes": "close",
    "stays": "stay",
    "leaves": "leave",
    "arrives": "arrive",
    "enters": "enter",
    "reaches": "reach",
    "causes": "cause",
    "creates": "create",
    "forms": "form",
    "builds": "build",
    "designs": "design",
    "develops": "develop",
    "publishes": "publish",
    "releases": "release",
    "directs": "direct",
    "features": "feature",
    "stars": "star",
    "accommodates": "accommodate",
    "handles": "handle",
    "lies": "lie",
    "sits": "sit",
    "stands": "stand",
    "falls": "fall",
    "dies": "die",
    "speaks": "speak",
    "writes": "write",
    "reads": "read",
    "sings": "sing",
    "has": "have",
    "does": "do",
    "covers": "cover",
    "receives": "receive",
    "requires": "require",
    "supports": "support",
    "follows": "follow",
    "allows": "allow",
    "provides": "provide",
    "offers": "offer",
    "carries": "carry",
    "bears": "bear",
    "marks": "mark",
    "separates": "separate",
    "shares": "share",
    "links": "link",
    "joins": "join",
    "combines": "combine",
    "divides": "divide",
    "celebrates": "celebrate",
    "depicts": "depict",
    "portrays": "portray",
    "describes": "describe",
    "explains": "explain",
    "states": "state",
    "claims": "claim",
    "refers": "refer",
    "relates": "relate",
}

ADVERB_DROP_LY = {
    "originally": "original",
    "commonly": "common",
    "widely": "wide",
    "publicly": "public",
    "formerly": "former",
    "previously": "previous",
    "officially": "official",
    "currently": "current",
    "typically": "typical",
    "usually": "usual",
    "mainly": "main",
    "mostly": "most",
    "largely": "large",
}


def normalize_spaces(text):
    return " ".join(text.split())


def load_embedder(config):
    """Load the frozen MiniLM embedder specified in configs/router.yaml.

    Tries local cache first so offline runs avoid repeated Hub timeouts, then
    falls back to standard Hub loading if the model has not been cached yet.
    """
    from sentence_transformers import SentenceTransformer

    model_name = config["router"]["embedding_model"]
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def embed_texts(texts, model, config):
    return model.encode(
        list(texts),
        normalize_embeddings=config["router"]["normalize_embeddings"],
        show_progress_bar=False,
    )


def corrupt_word(word, rng):
    """Apply one realistic typing mistake to an alphabetic token."""
    n = len(word)
    if n < 3:
        return word

    # Preserve initial letter for len >= 4 so words stay human-readable.
    start = 1 if n >= 4 else 0
    ops = []
    swap_positions = [
        i for i in range(start, n - 1) if word[i].lower() != word[i + 1].lower()
    ]
    if swap_positions:
        ops.append(("swap", swap_positions))
    if n >= 5:
        ops.append(("delete", list(range(1, n - 1))))
    if n >= 4:
        ops.append(("repeat", list(range(1, n - 1))))
    neighbor_positions = [
        i
        for i in range(start, n - 1)
        if word[i].islower() and word[i] in QWERTY_NEIGHBORS
    ]
    if neighbor_positions:
        ops.append(("neighbor", neighbor_positions))
    if not ops:
        return word

    op, positions = rng.choice(ops)
    i = rng.choice(positions)
    if op == "swap":
        chars = list(word)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
        return "".join(chars)
    if op == "delete":
        return word[:i] + word[i + 1 :]
    if op == "repeat":
        return word[:i] + word[i] + word[i:]
    repl = rng.choice(QWERTY_NEIGHBORS[word[i]])
    return word[:i] + repl + word[i + 1 :]


def make_typo_candidate(question, rng, rate=DEFAULT_TYPO_RATE, attempt=0):
    """Misspell ~10% of words while preferring lowercase non-entity words."""
    matches = list(re.finditer(r"[A-Za-z]+", question))
    if not matches:
        return question

    target_count = max(1, round(rate * len(matches)))
    lower4 = [
        idx
        for idx, m in enumerate(matches)
        if len(m.group(0)) >= 4 and m.group(0).islower()
    ]
    non_upper4 = [
        idx
        for idx, m in enumerate(matches)
        if len(m.group(0)) >= 4 and not m.group(0).isupper()
    ]
    any3 = [idx for idx, m in enumerate(matches) if len(m.group(0)) >= 3]

    if attempt == 0 and len(lower4) >= target_count:
        eligible = lower4
    elif attempt > 0 and lower4:
        # On retry after a low-similarity hit (e.g., an entity typo), target one lowercase word.
        eligible = lower4
        target_count = 1
    elif len(non_upper4) >= target_count:
        eligible = non_upper4
    elif any3:
        eligible = any3
    else:
        eligible = list(range(len(matches)))

    chosen = set(rng.sample(eligible, min(target_count, len(eligible))))
    parts = []
    last = 0
    for idx, m in enumerate(matches):
        parts.append(question[last : m.start()])
        token = m.group(0)
        if idx in chosen:
            token = corrupt_word(token, rng)
        parts.append(token)
        last = m.end()
    parts.append(question[last:])
    return "".join(parts)


def apply_dialect_rules(question):
    """Apply documented Multi-VALUE / eWAVE morphosyntactic grammar rules.

    Returns (transformed_question, list_of_applied_rule_names).
    """
    s = normalize_spaces(question)
    applied = []

    def step(rule_name, pattern, repl, flags=0, count=0):
        nonlocal s
        new_s = re.sub(pattern, repl, s, count=count, flags=flags)
        if new_s != s:
            applied.append(rule_name)
            s = new_s

    # eWAVE #173: Existential there -> it / they
    step("existential_it", r"\bThere\s+is\b", "It's")
    step("existential_it", r"\bthere\s+is\b", "it's")
    step("existential_it", r"\bThere\s+are\b", "They")
    step("existential_it", r"\bthere\s+are\b", "they")
    step("existential_it", r"\bThere\s+was\b", "It was")
    step("existential_it", r"\bthere\s+was\b", "it was")
    step("existential_it", r"\bThere\s+were\b", "They was")
    step("existential_it", r"\bthere\s+were\b", "they was")

    # eWAVE #163: was/were generalization (were -> was)
    step("was_were_leveling", r"\bWere\b", "Was")
    step("was_were_leveling", r"\bwere\b", "was")

    # eWAVE #154/#158: ain't and invariant don't
    step("aint_negation", r"\b(?:is|are|has|have)\s+not\b", "ain't", flags=re.I)
    step("aint_negation", r"\b(?:isn't|aren't|hasn't|haven't)\b", "ain't", flags=re.I)
    step("invariant_dont", r"\bdoes\s+not\b", "don't", flags=re.I)
    step("invariant_dont", r"\bdoesn't\b", "don't", flags=re.I)

    # eWAVE #104: Completive done with perfect passive/participle
    step(
        "completive_done",
        rf"\b(?:has|have)\s+been\s+({PAST_PARTICIPLES})\b",
        r"done been \1",
    )
    step("completive_done", rf"\b(?:has|have)\s+({PAST_PARTICIPLES})\b", r"done \1")

    # eWAVE #228/#229: Drop auxiliary do/does/did in wh-questions
    step(
        "drop_wh_do_support",
        r"(^|,\s*)((?:In\s+)?(?:What|Who|Where|When|Why|How|Which)(?:\s+[a-z]+){0,3})\s+(?:did|does|do)\s+(?=(?:the|a|an|his|her|their|its|this|that|they|he|she|it|we|you|[A-Z]))",
        r"\1\2 ",
        flags=re.I,
    )
    step("invariant_do", r"\bDoes\b", "Do")
    step("invariant_do", r"\bdoes\b", "do")

    # Multi-VALUE get-passive: was + past participle -> got + past participle
    step("get_passive", rf"\bwas\s+({PAST_PARTICIPLES})\b", r"got \1")

    # eWAVE #228: Uninverted wh + was + NP + participle -> Wh + NP + got + participle
    step(
        "uninverted_wh_passive",
        rf"^((?:In\s+)?(?:What|Which)(?:\s+[a-z]+){{1,3}}|Where|When|Why|How)\s+was\s+(.+?)\s+({PAST_PARTICIPLES})\b",
        r"\1 \2 got \3",
        flags=re.I,
    )

    # eWAVE #174/#229: Zero copula in yes/no questions starting with Are/Is
    step(
        "zero_copula_yn",
        r"^(?:Are|Is)\s+(.+?\?)$",
        lambda m: m.group(1)[0].upper() + m.group(1)[1:],
    )

    # eWAVE #174/#176: Zero copula after Wh-phrase (present tense is/are)
    step(
        "zero_copula_wh",
        r"^((?:In\s+)?(?:What|Who|Where|When|Why|How|Which)(?:\s+[a-z]+){0,4})\s+(?:is|are)\s+(?=(?:the|a|an|his|her|their|its|my|our|this|that|these|those|more|most|less|older|younger|bigger|smaller|higher|lower|known|located|called|used|named|born|[A-Z]))",
        r"\1 ",
        flags=re.I,
    )

    # eWAVE #174/#176: Zero copula mid-clause before predicate/participle
    step(
        "zero_copula_mid",
        rf"\b(?:is|are)\s+(?=(?:{PAST_PARTICIPLES}|also\s+known|the\s+|a\s+|an\s+))",
        "",
    )

    # Multi-VALUE possessive got for has/have
    step(
        "possessive_got",
        r"\b(?:has|have)\s+(a|an|the|no|any|more|two|three|many|several)\b",
        r"got \1",
    )

    # eWAVE #185: Relativizer leveling (whom -> who, who/which -> that)
    step("relativizer_that", r"\bwhom\b", "who", flags=re.I)
    step("relativizer_that", rf"\b({REL_NOUNS})\s+who\b", r"\1 that", flags=re.I)
    step("relativizer_that", rf"\b({REL_NOUNS})\s+which\b", r"\1 that", flags=re.I)

    # Dialectal interrogative determiner: which <noun> -> what <noun>
    step("which_to_what", r"\bWhich\s+(?!(?:of|one)\b)([A-Za-z-]+)\b", r"What \1")
    step("which_to_what", r"\bwhich\s+(?!(?:of|one)\b)([A-Za-z-]+)\b", r"what \1")

    # eWAVE #104: Completive done before past-tense verb after Wh-subject
    step(
        "completive_done",
        r"^(Who|who|What|what|What\s+\w+|what\s+\w+)\s+([a-z]+ed|came|won|wrote|made|took|gave|found|built|held|led|began|became|sold|bought|told|sent|kept|ran|met|paid|said|saw|sang|had)\b",
        r"\1 done \2",
    )

    # eWAVE #170: 3rd-person singular -s absence
    verb_pat = "|".join(V3SG_DROP_S.keys())

    def _drop_s(match):
        word = match.group(2)
        rep = V3SG_DROP_S.get(word.lower(), word)
        if word[0].isupper():
            rep = rep.capitalize()
        return f"{match.group(1)} {rep}"

    step(
        "drop_3sg_s",
        rf"\b(Who|who|What|what|also|that|which|games|teams|companies|rnas)\s+({verb_pat})\b",
        _drop_s,
    )

    # eWAVE #221: Adverbial -ly drop
    step("drop_adverb_ly", r"\bmore\s+recently\b", "more recent", flags=re.I)
    step(
        "drop_adverb_ly",
        r"\b(originally|commonly|widely|publicly|formerly|previously|officially|currently|typically|usually|mainly|mostly|largely)\b",
        lambda m: ADVERB_DROP_LY[m.group(1).lower()],
    )

    # eWAVE #72: Indefinite article 'a' before vowel-initial nouns
    step(
        "indef_a_before_vowel",
        r"\b([Aa])n\s+([aeiouAEIOU][a-z]+)\b",
        lambda m: ("A" if m.group(1) == "A" else "a") + " " + m.group(2),
    )

    # eWAVE #68 & colloquial contractions
    step("demonstrative_them", r"\bthose\s+([a-z]+s)\b", r"them \1", flags=re.I)
    step("colloquial_contraction", r"\bgoing\s+to\s+([a-z]+)\b", r"gonna \1")
    step("colloquial_contraction", r"\bwant\s+to\s+([a-z]+)\b", r"wanna \1")
    step("colloquial_contraction", r"\bkind\s+of\s+([a-z]+)\b", r"kinda \1")

    # Fallback Multi-VALUE rules for remaining standard questions so coverage stays high
    # while keeping every edit grammatically grounded.
    if s == normalize_spaces(question):
        # eWAVE #228: Uninverted copular Wh-question (Wh + was/is/are + NP -> Wh + NP + was/is/are)
        step(
            "uninverted_wh_copula",
            r"^((?:In\s+)?(?:What|Who|Where|When|Why|How)(?:\s+[a-z]+){0,3})\s+(was|is|are)\s+([^?]+)(\?)?$",
            lambda m: f"{m.group(1)} {m.group(3).strip()} {m.group(2)}{m.group(4) or ''}",
            flags=re.I,
        )
    if s == normalize_spaces(question):
        # eWAVE #229: Drop initial do/did in yes/no questions
        step(
            "drop_yn_do_support",
            r"^(?:Did|Do|Does)\s+([a-z].+?\?|[A-Z].+?\?)$",
            lambda m: m.group(1)[0].upper() + m.group(1)[1:],
        )
    if s == normalize_spaces(question):
        # eWAVE #104: Preverbal completive done before finite past verb
        step(
            "completive_done",
            r"\b(also\s+)?(recorded|achieved|played|created|designed|directed|produced|founded|wrote|co-wrote|handled|ended|began|won|made|had|modified|adapted|served|blocked|starred|worked|published|released|sang|received|entered|shared|originated)\b",
            lambda m: (m.group(1) or "") + "done " + m.group(2),
            count=1,
        )
    if s == normalize_spaces(question):
        step("get_passive", r"\bcan\s+be\s+([a-z]+ed)\b", r"can get \1")
    if s == normalize_spaces(question):
        step("which_to_what", r"\bWhich\s+of\s+the\s+following\b", "What one of these")

    s = normalize_spaces(s)
    # Deduplicate rule list preserving order
    unique_rules = list(dict.fromkeys(applied))
    return s, unique_rules


def detect_llm_config():
    """Return provider details if a supported LLM API key is set in the environment."""
    if os.environ.get("GROQ_API_KEY"):
        return {
            "provider": "groq",
            "api_key": os.environ["GROQ_API_KEY"],
            "url": "https://api.groq.com/openai/v1/chat/completions",
            "model": os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
        }
    if os.environ.get("OPENAI_API_KEY"):
        return {
            "provider": "openai",
            "api_key": os.environ["OPENAI_API_KEY"],
            "url": "https://api.openai.com/v1/chat/completions",
            "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        }
    if os.environ.get("GEMINI_API_KEY"):
        return {
            "provider": "gemini",
            "api_key": os.environ["GEMINI_API_KEY"],
            "model": os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
        }
    return None


def rewrite_casual_llm(question, llm_cfg):
    """Rephrase one question in casual everyday English using a configured LLM API."""
    prompt = (
        "Rewrite the following question in casual, everyday conversational English "
        "while preserving its exact factual meaning, entities, and answer. "
        "Return only the rewritten question with no quotes or explanation.\n\n"
        f"Question: {question}"
    )
    if llm_cfg["provider"] in ("groq", "openai"):
        payload = json.dumps(
            {
                "model": llm_cfg["model"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 128,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            llm_cfg["url"],
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {llm_cfg['api_key']}",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return normalize_spaces(data["choices"][0]["message"]["content"])

    # Gemini generateContent REST API
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{llm_cfg['model']}:generateContent?key={llm_cfg['api_key']}"
    )
    payload = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 128},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return normalize_spaces(text)


def load_test_questions(config):
    questions_path = ROOT / config["outputs"]["questions"]
    frame = pd.read_parquet(questions_path)
    test = frame.loc[frame["split"] == "test"].reset_index(drop=True)
    if test.empty:
        raise ValueError(f"No test rows found in {questions_path}")
    return test


def summarize_sims(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {
        "min": round(float(arr.min()), 4),
        "p5": round(float(np.percentile(arr, 5)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "max": round(float(arr.max()), 4),
    }


def build_variants(
    config,
    min_similarity=DEFAULT_MIN_SIMILARITY,
    typo_rate=DEFAULT_TYPO_RATE,
    seed=None,
    include_casual=True,
):
    if seed is None:
        seed = int(config["split"]["seed"])

    test = load_test_questions(config)
    ids = test["id"].tolist()
    originals = test["question"].tolist()

    model = load_embedder(config)
    orig_embs = embed_texts(originals, model, config)

    rows = []
    stats = {
        "test_rows": len(test),
        "min_similarity": float(min_similarity),
        "typo_rate": float(typo_rate),
        "seed": int(seed),
        "embedding_model": config["router"]["embedding_model"],
    }

    # 1. Typo variants (~10% misspelled words, retried up to MAX_TYPO_ATTEMPTS if similarity < threshold)
    typo_kept = []
    typo_dropped = 0
    for idx, (qid, orig) in enumerate(zip(ids, originals)):
        best_cand = None
        best_sim = -1.0
        for attempt in range(MAX_TYPO_ATTEMPTS):
            rng = random.Random(seed * 100000 + idx * 100 + attempt)
            cand = make_typo_candidate(orig, rng, rate=typo_rate, attempt=attempt)
            if cand == orig:
                continue
            cand_emb = embed_texts([cand], model, config)[0]
            sim = float(np.dot(orig_embs[idx], cand_emb))
            if sim > best_sim:
                best_cand, best_sim = cand, sim
            if sim >= min_similarity:
                break
        if best_cand is not None and best_sim >= min_similarity:
            rows.append(
                {
                    "id": qid,
                    "variant_type": "typo",
                    "question": best_cand,
                    "similarity": round(best_sim, 6),
                }
            )
            typo_kept.append(best_sim)
        else:
            typo_dropped += 1

    stats["typo"] = {
        "attempted": len(originals),
        "kept": len(typo_kept),
        "dropped_low_similarity": typo_dropped,
        "similarity": summarize_sims(typo_kept),
    }

    # 2. Dialect variants (rule-based Multi-VALUE / eWAVE grammar changes)
    dialect_candidates = []
    dialect_indices = []
    dialect_unchanged = 0
    rule_counts = Counter()

    for idx, orig in enumerate(originals):
        cand, applied = apply_dialect_rules(orig)
        if cand == normalize_spaces(orig):
            dialect_unchanged += 1
            continue
        for rule_name in applied:
            rule_counts[rule_name] += 1
        dialect_candidates.append(cand)
        dialect_indices.append(idx)

    dialect_kept = []
    dialect_dropped = 0
    if dialect_candidates:
        dial_embs = embed_texts(dialect_candidates, model, config)
        for pos, idx in enumerate(dialect_indices):
            sim = float(np.dot(orig_embs[idx], dial_embs[pos]))
            if sim >= min_similarity:
                rows.append(
                    {
                        "id": ids[idx],
                        "variant_type": "dialect",
                        "question": dialect_candidates[pos],
                        "similarity": round(sim, 6),
                    }
                )
                dialect_kept.append(sim)
            else:
                dialect_dropped += 1

    stats["dialect"] = {
        "attempted": len(originals),
        "transformed": len(dialect_candidates),
        "unchanged_skipped": dialect_unchanged,
        "kept": len(dialect_kept),
        "dropped_low_similarity": dialect_dropped,
        "similarity": summarize_sims(dialect_kept),
        "rule_counts": dict(rule_counts.most_common()),
    }

    # 3. Casual variants (only if an LLM API key is configured, per README.md)
    llm_cfg = detect_llm_config() if include_casual else None
    if llm_cfg is None:
        stats["casual"] = {
            "included": False,
            "reason": (
                "No LLM API key (GROQ_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY) "
                "was configured in the environment; per README.md, casual variants "
                "are omitted and documented in the table notes."
            ),
        }
    else:
        casual_kept = []
        casual_dropped = 0
        casual_errors = 0
        for idx, (qid, orig) in enumerate(zip(ids, originals)):
            try:
                cand = rewrite_casual_llm(orig, llm_cfg)
            except (urllib.error.URLError, KeyError, ValueError, TimeoutError):
                casual_errors += 1
                continue
            if not cand or cand == normalize_spaces(orig):
                continue
            cand_emb = embed_texts([cand], model, config)[0]
            sim = float(np.dot(orig_embs[idx], cand_emb))
            if sim >= min_similarity:
                rows.append(
                    {
                        "id": qid,
                        "variant_type": "casual",
                        "question": cand,
                        "similarity": round(sim, 6),
                    }
                )
                casual_kept.append(sim)
            else:
                casual_dropped += 1
        stats["casual"] = {
            "included": True,
            "provider": llm_cfg["provider"],
            "model": llm_cfg["model"],
            "kept": len(casual_kept),
            "dropped_low_similarity": casual_dropped,
            "errors": casual_errors,
            "similarity": summarize_sims(casual_kept),
        }

    variants_df = (
        pd.DataFrame(rows, columns=["id", "variant_type", "question", "similarity"])
        .sort_values(["variant_type", "id"])
        .reset_index(drop=True)
    )
    return variants_df, stats


def export_handcheck_samples(variants_df, test_df, n_samples=50, seed=0):
    """Return a deterministic sample of n_samples per variant_type for manual inspection."""
    merged = variants_df.merge(
        test_df[["id", "source", "label", "question"]],
        on="id",
        suffixes=("_variant", "_original"),
    )
    samples = {}
    for vtype in sorted(merged["variant_type"].unique()):
        sub = merged.loc[merged["variant_type"] == vtype].reset_index(drop=True)
        k = min(n_samples, len(sub))
        sampled = sub.sample(n=k, random_state=seed).reset_index(drop=True)
        samples[vtype] = sampled
    return samples


def main():
    parser = argparse.ArgumentParser(description="Build data/processed/variants.parquet")
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY)
    parser.add_argument("--typo-rate", type=float, default=DEFAULT_TYPO_RATE)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-casual", action="store_true")
    parser.add_argument(
        "--handcheck",
        action="store_true",
        help="Print 50 sampled rows per variant type for manual verification.",
    )
    args = parser.parse_args()

    config = load_config()
    variants_df, stats = build_variants(
        config,
        min_similarity=args.min_similarity,
        typo_rate=args.typo_rate,
        seed=args.seed,
        include_casual=not args.no_casual,
    )

    out_path = ROOT / "data" / "processed" / "variants.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    variants_df.to_parquet(out_path, index=False)

    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"Wrote {out_path} ({len(variants_df)} rows)")
    print(f"Wrote {manifest_path}")
    print(json.dumps(stats, indent=2))

    if args.handcheck:
        test_df = load_test_questions(config)
        samples = export_handcheck_samples(
            variants_df, test_df, n_samples=50, seed=stats["seed"]
        )
        for vtype, frame in samples.items():
            print(f"\n=== Hand-check sample ({vtype}: {len(frame)} rows) ===")
            for i, row in frame.iterrows():
                print(
                    f"[{i+1:02d}] ({row['source']}, sim={row['similarity']:.3f}) "
                    f"ORIG: {row['question_original']} || VAR: {row['question_variant']}"
                )


if __name__ == "__main__":
    main()
