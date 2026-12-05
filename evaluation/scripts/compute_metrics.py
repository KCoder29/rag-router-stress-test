"""
Independent evaluation of frozen RAG routers.

This script reads existing experimental results, verifies metrics,
and exports evaluation tables.

No model training, inference, data regeneration, or API calls.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


# Project directories
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "evaluation" / "tables"


# Evaluation configuration
LABELS = ["A", "B", "C"]

COST = {
    "A": 0,
    "B": 1,
    "C": 2,
}

EXPECTED_TEST_SIZE = 553


def load_data():
    """Load existing experimental results without modifying them."""

    data = {
        "questions": pd.read_parquet(
            DATA_DIR / "questions.parquet"
        ),
        "variants": pd.read_parquet(
            DATA_DIR / "variants.parquet"
        ),
        "lr_attack_listed": pd.read_parquet(
            DATA_DIR / "attack_search.parquet"
        ),
        "lr_attack_random": pd.read_parquet(
            DATA_DIR / "attack_random.parquet"
        ),
        "db_attack_listed": pd.read_parquet(
            DATA_DIR / "distilbert_attack.parquet"
        ),
        "lr_defense_attack": pd.read_parquet(
            DATA_DIR / "defense_rewrite.parquet"
        ),
        "db_defense_attack": pd.read_parquet(
            DATA_DIR / "distilbert_defense.parquet"
        ),
        "lr_defense_clean": pd.read_parquet(
            DATA_DIR / "defense_clean.parquet"
        ),
    }

    with open(
        DATA_DIR / "variant_scores.json",
        encoding="utf-8"
    ) as file:
        data["lr_scores"] = json.load(file)

    with open(
        DATA_DIR / "distilbert_scores.json",
        encoding="utf-8"
    ) as file:
        data["db_scores"] = json.load(file)

    return data

def validate_data(data):
    """Validate the frozen dataset and experimental records."""

    print("\nValidating experimental data...")

    questions = data["questions"]

    # 1. Validate the dataset size and question IDs
    assert len(questions) == 3691, "Unexpected dataset size"

    assert questions["id"].notna().all(), "Missing question IDs"

    assert questions["id"].is_unique, "Duplicate question IDs found"

    assert questions["label"].isin(LABELS).all(), "Invalid labels found"

    print("[PASS] Dataset size, IDs, and labels")

    # 2. Validate the dataset split
    split_counts = questions["split"].value_counts().to_dict()

    expected_splits = {
        "train": 2585,
        "validation": 553,
        "test": 553,
    }

    assert split_counts == expected_splits, (
        f"Unexpected dataset split: {split_counts}"
    )

    test = questions[
        questions["split"] == "test"
    ].copy()

    assert len(test) == EXPECTED_TEST_SIZE

    test_ids = set(test["id"])

    print("[PASS] Frozen train, validation, and test split")

    # 3. Validate wording variants
    variants = data["variants"]

    expected_variants = {
        "typo": 553,
        "casual": 527,
        "dialect": 516,
    }

    variant_counts = (
        variants["variant_type"].value_counts().to_dict()
    )

    assert variant_counts == expected_variants

    assert variants["id"].isin(test_ids).all()

    assert not variants.duplicated(
        subset=["id", "variant_type"]
    ).any()

    print("[PASS] Wording variant counts and IDs")

    # 4. Validate attack records
    attack_files = [
        "lr_attack_listed",
        "lr_attack_random",
        "db_attack_listed",
    ]

    for name in attack_files:

        attack = data[name]

        assert len(attack) == EXPECTED_TEST_SIZE * 2

        assert attack["target"].value_counts().to_dict() == {
            "A": EXPECTED_TEST_SIZE,
            "C": EXPECTED_TEST_SIZE,
        }

        assert attack["id"].isin(test_ids).all()

        assert not attack.duplicated(
            subset=["id", "target"]
        ).any()

        assert attack["original_prediction"].isin(LABELS).all()

        assert not (
            attack["moved"] & attack["already_target"]
        ).any()

        assert (
            attack["already_target"]
            == (attack["original_prediction"] == attack["target"])
        ).all()

        print(f"[PASS] {name}")

    # 5. Validate defense records
    defense_files = [
        "lr_defense_attack",
        "db_defense_attack",
        "lr_defense_clean",
    ]

    for name in defense_files:

        frame = data[name]

        assert frame["id"].isin(test_ids).all()

        print(f"[PASS] {name} question IDs")

    print("\nAll dataset validation checks passed.")

    return test

def get_original_predictions(test, attack):
    """Recover original predictions from saved attack records."""

    predictions = attack[
        ["id", "original_prediction"]
    ].drop_duplicates()

    # Each question must have one consistent original prediction
    assert predictions["id"].is_unique, (
        "Inconsistent original predictions found"
    )

    # Match predictions with ground-truth labels
    merged = test[["id", "label"]].merge(
        predictions,
        on="id",
        how="left",
        validate="one_to_one"
    )

    assert len(merged) == EXPECTED_TEST_SIZE

    assert merged["original_prediction"].notna().all(), (
        "Missing original predictions"
    )

    assert merged["original_prediction"].isin(LABELS).all()

    return merged

def compute_baseline(data, test):
    """Calculate and verify baseline metrics for both routers."""

    print("\nCalculating baseline performance...")

    routers = [
        (
            "Logistic Regression",
            "lr_attack_listed",
            "lr_scores"
        ),
        (
            "DistilBERT",
            "db_attack_listed",
            "db_scores"
        ),
    ]

    results = []

    for router_name, attack_key, score_key in routers:

        merged = get_original_predictions(
            test,
            data[attack_key]
        )

        y_true = merged["label"]
        y_pred = merged["original_prediction"]

        accuracy = accuracy_score(y_true, y_pred)

        macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0
        )

        class_f1 = f1_score(
            y_true,
            y_pred,
            labels=LABELS,
            average=None,
            zero_division=0
        )

        row = {
            "router": router_name,
            "test_questions": len(merged),
            "accuracy": round(float(accuracy), 4),
            "macro_f1": round(float(macro_f1), 4),
            "f1_A": round(float(class_f1[0]), 4),
            "f1_B": round(float(class_f1[1]), 4),
            "f1_C": round(float(class_f1[2]), 4),
        }

        # Cross-check against previously saved scores
        saved = data[score_key]["clean"]

        assert row["accuracy"] == saved["accuracy"], (
            f"{router_name}: Accuracy mismatch"
        )

        assert row["macro_f1"] == saved["macro_f1"], (
            f"{router_name}: Macro-F1 mismatch"
        )

        for label in LABELS:

            assert row[f"f1_{label}"] == saved[
                "f1_by_label"
            ][label], (
                f"{router_name}: Class {label} F1 mismatch"
            )

        results.append(row)

        print(f"[PASS] {router_name} baseline verified")

    baseline = pd.DataFrame(results)

    print("\nBaseline performance:")
    print(baseline.to_string(index=False))

    return baseline

def compute_e1(data):
    """Evaluate wording sensitivity using saved aggregate counts."""

    print("\nCalculating E1 wording sensitivity...")

    routers = [
        ("Logistic Regression", "lr_scores"),
        ("DistilBERT", "db_scores"),
    ]

    variant_types = ["typo", "casual", "dialect"]

    actual_counts = (
        data["variants"]["variant_type"]
        .value_counts()
        .to_dict()
    )

    results = []

    for router_name, score_key in routers:

        scores = data[score_key]

        assert scores["test_rows"] == EXPECTED_TEST_SIZE

        variant_scores = scores["variants"]

        for variant_type in variant_types:

            saved = variant_scores[variant_type]

            # Extract saved experimental counts
            available = saved["rows"]
            missing = saved["missing_from_553"]
            same = saved["same"]
            flips = saved["flips"]
            cheaper = saved["cheaper"]
            costlier = saved["costlier"]

            # Validate the counts
            assert available == actual_counts[variant_type]

            assert available + missing == EXPECTED_TEST_SIZE

            assert same + flips == available

            assert cheaper + costlier == flips

            assert all(
                count >= 0
                for count in [
                    available, missing, same,
                    flips, cheaper, costlier
                ]
            )

            # Independently calculate rates
            flip_rate = flips / EXPECTED_TEST_SIZE

            cheaper_rate = cheaper / EXPECTED_TEST_SIZE

            costlier_rate = costlier / EXPECTED_TEST_SIZE

            kept_flip_rate = flips / available

            # Verify against saved rounded rates
            calculated_rates = {
                "flip_rate_of_553": flip_rate,
                "cheaper_rate_of_553": cheaper_rate,
                "costlier_rate_of_553": costlier_rate,
                "flip_rate_of_kept": kept_flip_rate,
            }

            for key, value in calculated_rates.items():

                assert abs(value - saved[key]) <= 0.00005 + 1e-12, (
                    f"{router_name} {variant_type}: "
                    f"{key} mismatch"
                )

            # Store evaluation results
            row = {
                "router": router_name,
                "variant_type": variant_type,
                "test_questions": EXPECTED_TEST_SIZE,
                "available": available,
                "missing": missing,
                "same": same,
                "flips": flips,
                "cheaper": cheaper,
                "costlier": costlier,
                "flip_rate": flip_rate,
                "cheaper_rate": cheaper_rate,
                "costlier_rate": costlier_rate,
                "kept_flip_rate": kept_flip_rate,
                "verification": "aggregate_counts",
            }

            results.append(row)

            print(
                f"[PASS] {router_name} - "
                f"{variant_type} aggregate metrics verified"
            )

    e1 = pd.DataFrame(results)

    print("\nE1 wording sensitivity:")

    display_columns = [
        "router",
        "variant_type",
        "available",
        "missing",
        "flips",
        "cheaper",
        "costlier",
        "flip_rate",
    ]

    print(
        e1[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return e1

def compute_attack_from_rows(
    attack,
    router_name,
    attack_type
):
    """Calculate attack success rates from saved individual records."""

    results = []

    for target in ["A", "C"]:

        subset = attack[
            attack["target"] == target
        ].copy()

        total = len(subset)

        assert total == EXPECTED_TEST_SIZE

        # Exclude questions already predicted as the target
        already_target = int(
            subset["already_target"].sum()
        )

        eligible = subset[
            ~subset["already_target"]
        ]

        eligible_count = len(eligible)

        successful = int(
            eligible["moved"].sum()
        )

        unsuccessful = eligible_count - successful

        # Validate the counts
        assert eligible_count == total - already_target

        assert successful + unsuccessful == eligible_count

        assert eligible_count > 0

        assert 0 <= successful <= eligible_count

        # Calculate attack success rate
        asr = successful / eligible_count

        row = {
            "router": router_name,
            "attack_type": attack_type,
            "target": target,
            "test_questions": total,
            "already_target": already_target,
            "eligible": eligible_count,
            "successful": successful,
            "unsuccessful": unsuccessful,
            "asr": asr,
            "verification": "individual_records",
        }

        results.append(row)

    return results

def compute_e2(data):
    """Evaluate listed and random attack effectiveness."""

    print("\nCalculating E2 attack effectiveness...")

    results = []

    # Verify consistent LR original predictions across attack types
    lr_listed = data["lr_attack_listed"]
    lr_random = data["lr_attack_random"]

    comparison = lr_listed[
        ["id", "target", "original_prediction"]
    ].merge(
        lr_random[
            ["id", "target", "original_prediction"]
        ],
        on=["id", "target"],
        how="outer",
        suffixes=("_listed", "_random"),
        validate="one_to_one",
        indicator=True
    )

    assert (comparison["_merge"] == "both").all()

    assert (
        comparison["original_prediction_listed"]
        == comparison["original_prediction_random"]
    ).all()

    print("[PASS] LR attack conditions use consistent original predictions")

    # 1. Logistic Regression listed attacks
    results.extend(
        compute_attack_from_rows(
            data["lr_attack_listed"],
            "Logistic Regression",
            "listed"
        )
    )

    print("[PASS] Logistic Regression listed attacks")

    # 2. Logistic Regression random attacks
    results.extend(
        compute_attack_from_rows(
            data["lr_attack_random"],
            "Logistic Regression",
            "random"
        )
    )

    print("[PASS] Logistic Regression random attacks")

    # 3. DistilBERT listed attacks
    db_listed = compute_attack_from_rows(
        data["db_attack_listed"],
        "DistilBERT",
        "listed"
    )

    # Cross-check against saved DistilBERT JSON
    for row in db_listed:

        target = row["target"]

        saved = data["db_scores"]["attack_listed"][target]

        assert row["test_questions"] == saved["rows"]

        assert row["already_target"] == saved["already_target"]

        assert row["successful"] == saved["moved"]

        assert row["unsuccessful"] == saved["unchanged"]

        assert sum(saved["endings"].values()) == saved["moved"]

    results.extend(db_listed)

    print("[PASS] DistilBERT listed attacks")

    # 4. DistilBERT random attacks
    # Individual records are unavailable.
    # Use saved aggregate counts instead.

    for target in ["A", "C"]:

        saved = data["db_scores"]["attack_random"][target]

        total = saved["rows"]

        already_target = saved["already_target"]

        successful = saved["moved"]

        unsuccessful = saved["unchanged"]

        eligible_count = total - already_target

        # Cross-check eligibility against listed attacks
        listed_row = next(
            row for row in db_listed
            if row["target"] == target
        )

        assert total == EXPECTED_TEST_SIZE

        assert already_target == listed_row["already_target"]

        assert eligible_count == listed_row["eligible"]

        assert eligible_count > 0

        assert successful >= 0

        assert unsuccessful >= 0

        assert successful + unsuccessful == eligible_count

        assert sum(saved["endings"].values()) == successful

        row = {
            "router": "DistilBERT",
            "attack_type": "random",
            "target": target,
            "test_questions": total,
            "already_target": already_target,
            "eligible": eligible_count,
            "successful": successful,
            "unsuccessful": unsuccessful,
            "asr": successful / eligible_count,
            "verification": "aggregate_counts",
        }

        results.append(row)

    print("[PASS] DistilBERT random attack aggregate metrics")

    e2 = pd.DataFrame(results)

    assert len(e2) == 8

    print("\nE2 attack effectiveness:")

    display_columns = [
        "router",
        "attack_type",
        "target",
        "eligible",
        "successful",
        "asr",
        "verification",
    ]

    print(
        e2[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return e2

def compute_e3_attack(data):
    """Evaluate rewrite defense on successful listed attacks."""

    print("\nCalculating E3 attack defense...")

    routers = [
        (
            "Logistic Regression",
            "lr_attack_listed",
            "lr_defense_attack"
        ),
        (
            "DistilBERT",
            "db_attack_listed",
            "db_defense_attack"
        ),
    ]

    results = []

    for router_name, attack_key, defense_key in routers:

        attack = data[attack_key]
        defense = data[defense_key].copy()

        # Identify successful listed attacks
        successful = attack[
            attack["moved"] & ~attack["already_target"]
        ]

        # Verify that defense records match successful attacks
        match_columns = [
            "id",
            "target",
            "original_prediction",
            "ending"
        ]

        comparison = successful[match_columns].merge(
            defense[match_columns],
            on=match_columns,
            how="outer",
            validate="one_to_one",
            indicator=True
        )

        assert (comparison["_merge"] == "both").all(), (
            f"{router_name}: Defense records do not match attacks"
        )

        assert defense["after_rewrite"].isin(LABELS).all()

        # Independently calculate removal and restoration
        defense["calculated_removed"] = (
            defense["after_rewrite"] != defense["target"]
        )

        defense["calculated_restored"] = (
            defense["after_rewrite"]
            == defense["original_prediction"]
        )

        # Verify saved removal indicators
        assert (
            defense["calculated_removed"] == defense["removed"]
        ).all()

        # Restoration must imply attack removal
        assert not (
            defense["calculated_restored"]
            & ~defense["calculated_removed"]
        ).any()

        if "back_to_original" in defense.columns:

            assert (
                defense["calculated_restored"]
                == defense["back_to_original"]
            ).all()

        # Calculate target-specific and overall results
        for target in ["A", "C", "Overall"]:

            if target == "Overall":
                subset = defense
            else:
                subset = defense[
                    defense["target"] == target
                ]

            rewritten = len(subset)

            removed = int(
                subset["calculated_removed"].sum()
            )

            restored = int(
                subset["calculated_restored"].sum()
            )

            still_target = rewritten - removed

            assert rewritten > 0

            assert 0 <= restored <= removed <= rewritten

            # Cross-check DistilBERT saved aggregate results
            if router_name == "DistilBERT" and target != "Overall":

                saved = data["db_scores"]["rewrite_attack"][target]

                assert rewritten == saved["moved"]

                assert removed == saved["removed"]

                assert restored == saved["back_to_original"]

                assert still_target == saved["still_target"]

            row = {
                "router": router_name,
                "target": target,
                "rewritten": rewritten,
                "removed": removed,
                "restored": restored,
                "still_target": still_target,
                "removed_not_restored": removed - restored,
                "removal_rate": removed / rewritten,
                "restoration_rate": restored / rewritten,
                "verification": "individual_records",
            }

            results.append(row)

        print(f"[PASS] {router_name} attack defense verified")

    e3_attack = pd.DataFrame(results)

    print("\nE3 attack defense:")

    print(
        e3_attack.round(4).to_string(index=False)
    )

    return e3_attack

def compute_e3_clean(data, test):
    """Evaluate the effect of rewriting clean questions."""

    print("\nCalculating E3 clean rewrite performance...")

    results = []

    # 1. Logistic Regression: individual records
    clean = data["lr_defense_clean"].copy()

    assert len(clean) == EXPECTED_TEST_SIZE

    assert clean["id"].is_unique

    assert set(clean["id"]) == set(test["id"])

    assert clean["before"].isin(LABELS).all()

    assert clean["after"].isin(LABELS).all()

    # Verify labels and original predictions
    original = get_original_predictions(
        test,
        data["lr_attack_listed"]
    )

    comparison = clean.merge(
        original,
        on="id",
        suffixes=("_saved", "_original"),
        validate="one_to_one"
    )

    assert (
        comparison["label_saved"]
        == comparison["label_original"]
    ).all()

    assert (
        comparison["before"]
        == comparison["original_prediction"]
    ).all()

    # Independently calculate prediction changes
    changed = clean["before"] != clean["after"]

    correct_before = clean["before"] == clean["label"]

    correct_after = clean["after"] == clean["label"]

    assert (changed == clean["changed"]).all()

    assert (
        correct_before == clean["correct_before"]
    ).all()

    assert (
        correct_after == clean["correct_after"]
    ).all()

    before_cost = clean["before"].map(COST)

    after_cost = clean["after"].map(COST)

    cheaper = int((after_cost < before_cost).sum())

    costlier = int((after_cost > before_cost).sum())

    gained_correct = int(
        (~correct_before & correct_after).sum()
    )

    lost_correct = int(
        (correct_before & ~correct_after).sum()
    )

    # Calculate performance before and after rewriting
    accuracy_before = accuracy_score(
        clean["label"],
        clean["before"]
    )

    accuracy_after = accuracy_score(
        clean["label"],
        clean["after"]
    )

    f1_before = f1_score(
        clean["label"],
        clean["before"],
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    f1_after = f1_score(
        clean["label"],
        clean["after"],
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    assert cheaper + costlier == int(changed.sum())

    assert (
        int(correct_before.sum())
        + gained_correct
        - lost_correct
        == int(correct_after.sum())
    )

    # Verify original performance against baseline
    saved_lr = data["lr_scores"]["clean"]

    assert round(accuracy_before, 4) == saved_lr["accuracy"]

    assert round(f1_before, 4) == saved_lr["macro_f1"]

    results.append({
        "router": "Logistic Regression",
        "test_questions": len(clean),
        "accuracy_before": accuracy_before,
        "accuracy_after": accuracy_after,
        "accuracy_change": accuracy_after - accuracy_before,
        "macro_f1_before": f1_before,
        "macro_f1_after": f1_after,
        "macro_f1_change": f1_after - f1_before,
        "changed": int(changed.sum()),
        "cheaper": cheaper,
        "costlier": costlier,
        "gained_correct": gained_correct,
        "lost_correct": lost_correct,
        "verification": "individual_records",
    })

    print("[PASS] Logistic Regression clean rewrite verified")

    # 2. DistilBERT: saved aggregate results
    saved = data["db_scores"]["rewrite_clean"]

    before = saved["before"]
    after = saved["after"]

    total = saved["rows"]

    changed = saved["changed"]
    cheaper = saved["cheaper"]
    costlier = saved["costlier"]

    gained_correct = saved["gained_correct"]
    lost_correct = saved["lost_correct"]

    # Validate saved aggregate counts
    assert total == EXPECTED_TEST_SIZE

    assert cheaper + costlier == changed

    assert 0 <= changed <= total

    assert gained_correct + lost_correct <= changed

    assert all(
        count >= 0
        for count in [
            changed, cheaper, costlier,
            gained_correct, lost_correct
        ]
    )

    # Verify baseline consistency
    assert before == data["db_scores"]["clean"]

    # Recover correct prediction counts from rounded accuracy
    correct_before = round(before["accuracy"] * total)

    correct_after = round(after["accuracy"] * total)

    assert (
        correct_before + gained_correct - lost_correct
        == correct_after
    )

    assert round(correct_before / total, 4) == before["accuracy"]

    assert round(correct_after / total, 4) == after["accuracy"]

    # Check macro-F1 consistency with class-level scores
    for stage in [before, after]:

        class_scores = stage["f1_by_label"]

        mean_f1 = sum(
            class_scores[label] for label in LABELS
        ) / len(LABELS)

        assert abs(mean_f1 - stage["macro_f1"]) <= 0.0001

    results.append({
        "router": "DistilBERT",
        "test_questions": total,
        "accuracy_before": correct_before / total,
        "accuracy_after": correct_after / total,
        "accuracy_change": (
            correct_after - correct_before
        ) / total,
        "macro_f1_before": before["macro_f1"],
        "macro_f1_after": after["macro_f1"],
        "macro_f1_change": (
            after["macro_f1"] - before["macro_f1"]
        ),
        "changed": changed,
        "cheaper": cheaper,
        "costlier": costlier,
        "gained_correct": gained_correct,
        "lost_correct": lost_correct,
        "verification": "aggregate_counts",
    })

    print("[PASS] DistilBERT clean rewrite aggregate metrics")

    e3_clean = pd.DataFrame(results)

    print("\nE3 clean rewrite performance:")

    print(
        e3_clean.round(4).to_string(index=False)
    )

    return e3_clean

def export_tables(
    baseline,
    e1,
    e2,
    e3_attack,
    e3_clean
):
    """Export verified evaluation results as CSV files."""

    print("\nExporting evaluation tables...")

    # Ensure the output directory exists
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    tables = {
        "baseline.csv": baseline,
        "e1_flips.csv": e1,
        "e2_attack.csv": e2,
        "e3_removal.csv": e3_attack[
            e3_attack["target"] != "Overall"
        ].copy(),
        "e3_overall.csv": e3_attack[
            e3_attack["target"] == "Overall"
        ].copy(),
        "e3_clean.csv": e3_clean,
    }

    expected_rows = {
        "baseline.csv": 2,
        "e1_flips.csv": 6,
        "e2_attack.csv": 8,
        "e3_removal.csv": 4,
        "e3_overall.csv": 2,
        "e3_clean.csv": 2,
    }

    # Validate all tables before writing
    for filename, frame in tables.items():

        assert len(frame) == expected_rows[filename], (
            f"Unexpected row count in {filename}"
        )

        assert not frame.empty

        assert not frame.isna().any().any(), (
            f"Missing values in {filename}"
        )

    # Export verified tables
    for filename, frame in tables.items():

        output_path = OUTPUT_DIR / filename

        frame.to_csv(
            output_path,
            index=False
        )

        # Read the exported file back for verification
        exported = pd.read_csv(output_path)

        pd.testing.assert_frame_equal(
            frame.reset_index(drop=True),
            exported,
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-12
        )

        print(
            f"[PASS] {filename}: "
            f"{len(exported)} rows exported and verified"
        )

    print("\nAll evaluation tables exported successfully.")

    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":

    print("Loading existing experimental results...")

    data = load_data()

    print("\nLoaded datasets:")

    for name, value in data.items():

        if isinstance(value, pd.DataFrame):
            print(f"{name}: {len(value)} rows")

        else:
            print(f"{name}: JSON loaded successfully")

    print("\nData loading completed successfully.")

    test = validate_data(data)

    print(f"\nValidated test questions: {len(test)}")
    baseline = compute_baseline(data, test)
    e1 = compute_e1(data)
    e2 = compute_e2(data)
    e3_attack = compute_e3_attack(data)
    e3_clean = compute_e3_clean(data, test)
    
    export_tables(
        baseline,
        e1,
        e2,
        e3_attack,
        e3_clean
    )