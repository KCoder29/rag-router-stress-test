
"""
Bootstrap confidence intervals for frozen RAG router experiments.

This script resamples existing prediction records to estimate
statistical uncertainty.

"""

import numpy as np
import pandas as pd

from compute_metrics import (
    load_data,
    validate_data,
    validate_prediction_records,
    ROOT,
    LABELS,
    COST,
    EXPECTED_TEST_SIZE,
)


# Bootstrap configuration
N_BOOTSTRAP = 10000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

OUTPUT_DIR = ROOT / "evaluation" / "tables"


def percentile_interval(samples):
    """Calculate a percentile-based confidence interval."""

    samples = np.asarray(samples, dtype=float)

    assert samples.ndim == 1
    assert len(samples) > 0
    assert np.isfinite(samples).all()

    alpha = 1 - CONFIDENCE_LEVEL

    lower = np.quantile(samples, alpha / 2)
    upper = np.quantile(samples, 1 - alpha / 2)

    return float(lower), float(upper)


def bootstrap_rate(values, seed=RANDOM_SEED):
    """Calculate a rate and its bootstrap confidence interval."""

    values = np.asarray(values, dtype=float)

    # Validate the input observations.
    assert values.ndim == 1
    assert len(values) > 0
    assert np.isin(values, [0, 1]).all()

    n = len(values)

    # Calculate the observed rate.
    estimate = float(values.mean())

    # Initialize a reproducible random number generator.
    rng = np.random.default_rng(seed)

    bootstrap_samples = np.empty(
        N_BOOTSTRAP,
        dtype=float,
    )

    # Resample observations with replacement.
    for i in range(N_BOOTSTRAP):

        indices = rng.integers(
            low=0,
            high=n,
            size=n,
        )

        sample = values[indices]

        bootstrap_samples[i] = sample.mean()

    # Calculate the confidence interval.
    ci_low, ci_high = percentile_interval(
        bootstrap_samples
    )

    assert 0 <= ci_low <= ci_high <= 1

    return {
        "n": n,
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }

def bootstrap_e1(data, test):
    """Calculate bootstrap confidence intervals for E1."""

    print("\nCalculating E1 bootstrap confidence intervals...")

    predictions = data["variant_predictions"]

    test_ids = pd.Index(test["id"])

    assert len(test_ids) == EXPECTED_TEST_SIZE
    assert test_ids.is_unique

    # Load our verified E1 point estimates.
    reference = pd.read_csv(
        OUTPUT_DIR / "e1_flips.csv"
    )

    routers = [
        ("Logistic Regression", "logistic_regression"),
        ("DistilBERT", "distilbert"),
    ]

    variant_types = ["typo", "casual", "dialect"]

    results = []

    for router_name, router_key in routers:

        for variant_type in variant_types:

            # Select individual prediction records.
            subset = predictions[
                (predictions["router"] == router_key)
                & (predictions["variant_type"] == variant_type)
            ].copy()

            assert subset["id"].is_unique

            # Calculate routing cost differences.
            original_cost = subset[
                "original_prediction"
            ].map(COST)

            variant_cost = subset[
                "variant_prediction"
            ].map(COST)

            assert original_cost.notna().all()
            assert variant_cost.notna().all()

            delta = variant_cost - original_cost

            # Create binary indicators.
            subset["flip_rate"] = (
                delta != 0
            ).astype(int)

            subset["cheaper_rate"] = (
                delta < 0
            ).astype(int)

            subset["costlier_rate"] = (
                delta > 0
            ).astype(int)

            metrics = [
                "flip_rate",
                "cheaper_rate",
                "costlier_rate",
            ]

            # Align with all 553 frozen test questions.
            # Missing variants contribute zero flips.
            aligned = (
                subset.set_index("id")[metrics]
                .reindex(test_ids, fill_value=0)
            )

            assert len(aligned) == EXPECTED_TEST_SIZE

            assert (
                aligned["flip_rate"]
                == aligned["cheaper_rate"]
                + aligned["costlier_rate"]
            ).all()

            available = len(subset)
            missing = EXPECTED_TEST_SIZE - available

            # Find the corresponding verified CSV row.
            expected = reference[
                (reference["router"] == router_name)
                & (
                    reference["variant_type"]
                    == variant_type
                )
            ]

            assert len(expected) == 1

            expected = expected.iloc[0]

            assert available == expected["available"]
            assert missing == expected["missing"]

            for metric in metrics:

                # Bootstrap individual binary observations.
                result = bootstrap_rate(
                    aligned[metric].to_numpy()
                )

                # Verify the original point estimate.
                assert np.isclose(
                    result["estimate"],
                    expected[metric],
                    rtol=0,
                    atol=1e-12,
                ), (
                    f"{router_name} {variant_type} "
                    f"{metric}: Point estimate mismatch"
                )

                results.append({
                    "experiment": "E1",
                    "router": router_name,
                    "condition": variant_type,
                    "target": "N/A",
                    "metric": metric,
                    **result,
                    "method": "question_level_percentile",
                    "seed": RANDOM_SEED,
                    "n_bootstrap": N_BOOTSTRAP,
                    "confidence_level": CONFIDENCE_LEVEL,
                })

            print(
                f"[PASS] {router_name} - "
                f"{variant_type}: 3 confidence intervals"
            )

    e1_bootstrap = pd.DataFrame(results)

    assert len(e1_bootstrap) == 18

    assert (
        e1_bootstrap["n"] == EXPECTED_TEST_SIZE
    ).all()

    print("\nE1 bootstrap results:")

    display_columns = [
        "router",
        "condition",
        "metric",
        "n",
        "estimate",
        "ci_low",
        "ci_high",
    ]

    print(
        e1_bootstrap[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return e1_bootstrap


def bootstrap_e2(data):
    """Calculate bootstrap confidence intervals for E2."""

    print("\nCalculating E2 bootstrap confidence intervals...")

    # Load verified attack success rates.
    reference = pd.read_csv(
        OUTPUT_DIR / "e2_attack.csv"
    )

    attack_configs = [
        (
            "Logistic Regression",
            "listed",
            "lr_attack_listed",
        ),
        (
            "Logistic Regression",
            "random",
            "lr_attack_random",
        ),
        (
            "DistilBERT",
            "listed",
            "db_attack_listed",
        ),
        (
            "DistilBERT",
            "random",
            "db_attack_random",
        ),
    ]

    results = []

    for router_name, attack_type, data_key in attack_configs:

        attack = data[data_key]

        for target in ["A", "C"]:

            # Select the target-specific attack records.
            subset = attack[
                attack["target"] == target
            ].copy()

            assert len(subset) == EXPECTED_TEST_SIZE
            assert subset["id"].is_unique

            # Exclude questions already predicted
            # as the attack target.
            eligible = subset[
                ~subset["already_target"]
            ].copy()

            assert len(eligible) > 0
            assert eligible["id"].is_unique

            assert (
                eligible["original_prediction"] != target
            ).all()

            # Create binary attack success indicators.
            outcomes = (
                eligible["moved"]
                .astype(int)
                .to_numpy()
            )

            # Find the verified reference row.
            expected = reference[
                (reference["router"] == router_name)
                & (
                    reference["attack_type"]
                    == attack_type
                )
                & (reference["target"] == target)
            ]

            assert len(expected) == 1

            expected = expected.iloc[0]

            # Verify sample size and successful attacks.
            assert len(eligible) == expected["eligible"]

            assert (
                int(outcomes.sum())
                == expected["successful"]
            )

            # Calculate bootstrap confidence interval.
            result = bootstrap_rate(outcomes)

            # Verify the observed attack success rate.
            assert np.isclose(
                result["estimate"],
                expected["asr"],
                rtol=0,
                atol=1e-12,
            ), (
                f"{router_name} {attack_type} "
                f"target {target}: Point estimate mismatch"
            )

            results.append({
                "experiment": "E2",
                "router": router_name,
                "condition": attack_type,
                "target": target,
                "metric": "asr",
                **result,
                "method": "eligible_question_percentile",
                "seed": RANDOM_SEED,
                "n_bootstrap": N_BOOTSTRAP,
                "confidence_level": CONFIDENCE_LEVEL,
            })

            print(
                f"[PASS] {router_name} - "
                f"{attack_type} - Target {target}"
            )

    e2_bootstrap = pd.DataFrame(results)

    assert len(e2_bootstrap) == 8

    print("\nE2 bootstrap results:")

    display_columns = [
        "router",
        "condition",
        "target",
        "metric",
        "n",
        "estimate",
        "ci_low",
        "ci_high",
    ]

    print(
        e2_bootstrap[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return e2_bootstrap


def bootstrap_grouped_rate(
    frame,
    outcome_column,
    seed=RANDOM_SEED,
):
    """Bootstrap a rate while grouping records by question ID."""

    assert len(frame) > 0
    assert frame["id"].notna().all()
    assert frame[outcome_column].isin([0, 1]).all()

    # Group associated attack records by question.
    grouped = frame.groupby("id")[outcome_column].agg(
        ["sum", "count"]
    )

    successes = grouped["sum"].to_numpy(dtype=float)
    counts = grouped["count"].to_numpy(dtype=float)

    n_groups = len(grouped)
    n_records = len(frame)

    assert n_groups > 0
    assert counts.sum() == n_records

    # Calculate the original record-level rate.
    estimate = float(
        successes.sum() / counts.sum()
    )

    rng = np.random.default_rng(seed)

    bootstrap_samples = np.empty(
        N_BOOTSTRAP,
        dtype=float,
    )

    for i in range(N_BOOTSTRAP):

        # Resample complete question groups.
        indices = rng.integers(
            low=0,
            high=n_groups,
            size=n_groups,
        )

        sampled_successes = successes[indices].sum()
        sampled_counts = counts[indices].sum()

        bootstrap_samples[i] = (
            sampled_successes / sampled_counts
        )

    ci_low, ci_high = percentile_interval(
        bootstrap_samples
    )

    assert 0 <= ci_low <= ci_high <= 1

    return {
        "n": n_records,
        "estimate": estimate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_groups": n_groups,
    }


def bootstrap_e3_attack(data):
    """Calculate confidence intervals for attack defense."""

    print("\nCalculating E3 attack defense confidence intervals...")

    # Combine verified target-specific and overall results.
    reference = pd.concat(
        [
            pd.read_csv(OUTPUT_DIR / "e3_removal.csv"),
            pd.read_csv(OUTPUT_DIR / "e3_overall.csv"),
        ],
        ignore_index=True,
    )

    routers = [
        (
            "Logistic Regression",
            "lr_defense_attack",
            "lr_attack_listed",
        ),
        (
            "DistilBERT",
            "db_defense_attack",
            "db_attack_listed",
        ),
    ]

    results = []

    for router_name, defense_key, attack_key in routers:

        defense = data[defense_key].copy()
        attack = data[attack_key]

        # Verify that defense records correspond exactly
        # to successful listed attacks.
        successful = attack[
            attack["moved"]
            & ~attack["already_target"]
        ]

        match_columns = [
            "id",
            "target",
            "original_prediction",
            "ending",
        ]

        comparison = successful[match_columns].merge(
            defense[match_columns],
            on=match_columns,
            how="outer",
            validate="one_to_one",
            indicator=True,
        )

        assert (comparison["_merge"] == "both").all()

        assert defense["after_rewrite"].isin(LABELS).all()

        # Independently calculate defense outcomes.
        defense["removal_rate"] = (
            defense["after_rewrite"]
            != defense["target"]
        ).astype(int)

        defense["restoration_rate"] = (
            defense["after_rewrite"]
            == defense["original_prediction"]
        ).astype(int)

        assert (
            defense["removal_rate"]
            == defense["removed"].astype(int)
        ).all()

        assert (
            defense["restoration_rate"]
            <= defense["removal_rate"]
        ).all()

        if "back_to_original" in defense.columns:

            assert (
                defense["restoration_rate"]
                == defense["back_to_original"].astype(int)
            ).all()

        for target in ["A", "C", "Overall"]:

            if target == "Overall":

                subset = defense.copy()

            else:

                subset = defense[
                    defense["target"] == target
                ].copy()

                assert subset["id"].is_unique

            assert len(subset) > 0

            # Find the corresponding verified result.
            expected = reference[
                (reference["router"] == router_name)
                & (reference["target"] == target)
            ]

            assert len(expected) == 1

            expected = expected.iloc[0]

            assert len(subset) == expected["rewritten"]

            assert (
                subset["removal_rate"].sum()
                == expected["removed"]
            )

            assert (
                subset["restoration_rate"].sum()
                == expected["restored"]
            )

            for metric in [
                "removal_rate",
                "restoration_rate",
            ]:

                if target == "Overall":

                    result = bootstrap_grouped_rate(
                        subset,
                        metric,
                    )

                    method = "question_cluster_percentile"

                else:

                    result = bootstrap_rate(
                        subset[metric].to_numpy()
                    )

                    result["n_groups"] = len(subset)

                    method = "question_level_percentile"

                # Verify the original point estimate.
                assert np.isclose(
                    result["estimate"],
                    expected[metric],
                    rtol=0,
                    atol=1e-12,
                ), (
                    f"{router_name} {target} "
                    f"{metric}: Point estimate mismatch"
                )

                results.append({
                    "experiment": "E3",
                    "router": router_name,
                    "condition": "attack_defense",
                    "target": target,
                    "metric": metric,
                    **result,
                    "method": method,
                    "seed": RANDOM_SEED,
                    "n_bootstrap": N_BOOTSTRAP,
                    "confidence_level": CONFIDENCE_LEVEL,
                })

            print(
                f"[PASS] {router_name} - "
                f"Target {target}: 2 confidence intervals"
            )

    e3_bootstrap = pd.DataFrame(results)

    assert len(e3_bootstrap) == 12

    print("\nE3 attack defense bootstrap results:")

    display_columns = [
        "router",
        "target",
        "metric",
        "n",
        "n_groups",
        "estimate",
        "ci_low",
        "ci_high",
    ]

    print(
        e3_bootstrap[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return e3_bootstrap


def macro_f1_from_confusion(confusion):
    """Calculate macro-F1 from a confusion matrix."""

    confusion = np.asarray(confusion, dtype=float)

    assert confusion.shape == (
        len(LABELS),
        len(LABELS),
    )

    true_positives = np.diag(confusion)

    denominator = (
        confusion.sum(axis=0)
        + confusion.sum(axis=1)
    )

    class_f1 = np.divide(
        2 * true_positives,
        denominator,
        out=np.zeros_like(true_positives),
        where=denominator != 0,
    )

    return float(class_f1.mean())


def bootstrap_paired_metrics(
    labels,
    before,
    after,
    seed=RANDOM_SEED,
):
    """Bootstrap paired changes in accuracy and macro-F1."""

    labels = np.asarray(labels)
    before = np.asarray(before)
    after = np.asarray(after)

    assert labels.ndim == 1
    assert before.ndim == 1
    assert after.ndim == 1

    n = len(labels)

    assert n > 0
    assert len(before) == n
    assert len(after) == n

    assert np.isin(labels, LABELS).all()
    assert np.isin(before, LABELS).all()
    assert np.isin(after, LABELS).all()

    # Encode routing labels as integers.
    label_map = {
        label: i
        for i, label in enumerate(LABELS)
    }

    y = np.array([
        label_map[value]
        for value in labels
    ])

    b = np.array([
        label_map[value]
        for value in before
    ])

    a = np.array([
        label_map[value]
        for value in after
    ])

    k = len(LABELS)

    # Encode true/predicted class combinations.
    before_codes = y * k + b
    after_codes = y * k + a

    def calculate_metrics(codes):

        confusion = np.bincount(
            codes,
            minlength=k * k,
        ).reshape(k, k)

        accuracy = float(
            np.trace(confusion) / confusion.sum()
        )

        macro_f1 = macro_f1_from_confusion(
            confusion
        )

        return accuracy, macro_f1

    # Calculate original point estimates.
    accuracy_before, f1_before = calculate_metrics(
        before_codes
    )

    accuracy_after, f1_after = calculate_metrics(
        after_codes
    )

    accuracy_change = (
        accuracy_after - accuracy_before
    )

    f1_change = f1_after - f1_before

    rng = np.random.default_rng(seed)

    accuracy_samples = np.empty(
        N_BOOTSTRAP,
        dtype=float,
    )

    f1_samples = np.empty(
        N_BOOTSTRAP,
        dtype=float,
    )

    for i in range(N_BOOTSTRAP):

        # Use identical indices for before and after.
        indices = rng.integers(
            low=0,
            high=n,
            size=n,
        )

        acc_b, f1_b = calculate_metrics(
            before_codes[indices]
        )

        acc_a, f1_a = calculate_metrics(
            after_codes[indices]
        )

        accuracy_samples[i] = acc_a - acc_b

        f1_samples[i] = f1_a - f1_b

    accuracy_low, accuracy_high = percentile_interval(
        accuracy_samples
    )

    f1_low, f1_high = percentile_interval(
        f1_samples
    )

    return {
        "accuracy_change": {
            "n": n,
            "estimate": accuracy_change,
            "ci_low": accuracy_low,
            "ci_high": accuracy_high,
        },
        "macro_f1_change": {
            "n": n,
            "estimate": f1_change,
            "ci_low": f1_low,
            "ci_high": f1_high,
        },
    }


def bootstrap_e3_clean(data, test):
    """Calculate paired confidence intervals for clean rewrites."""

    from sklearn.metrics import (
        accuracy_score,
        f1_score,
    )

    print("\nCalculating E3 clean-rewrite confidence intervals...")

    reference = pd.read_csv(
        OUTPUT_DIR / "e3_clean.csv"
    )

    routers = [
        (
            "Logistic Regression",
            "lr_defense_clean",
        ),
        (
            "DistilBERT",
            "db_defense_clean",
        ),
    ]

    results = []

    for router_name, data_key in routers:

        clean = data[data_key].copy()

        assert len(clean) == EXPECTED_TEST_SIZE
        assert clean["id"].is_unique

        assert set(clean["id"]) == set(test["id"])

        # Align records with the frozen test questions.
        clean = (
            clean.set_index("id")
            .reindex(test["id"])
            .reset_index()
        )

        assert np.array_equal(
            clean["label"].to_numpy(),
            test["label"].to_numpy(),
        )

        labels = clean["label"].to_numpy()
        before = clean["before"].to_numpy()
        after = clean["after"].to_numpy()

        # Calculate independent scikit-learn references.
        expected_accuracy_change = (
            accuracy_score(labels, after)
            - accuracy_score(labels, before)
        )

        expected_f1_change = (
            f1_score(
                labels,
                after,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
            - f1_score(
                labels,
                before,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        )

        expected_changes = {
            "accuracy_change": expected_accuracy_change,
            "macro_f1_change": expected_f1_change,
        }

        # Calculate paired bootstrap intervals.
        paired = bootstrap_paired_metrics(
            labels,
            before,
            after,
        )

        expected = reference[
            reference["router"] == router_name
        ]

        assert len(expected) == 1

        expected = expected.iloc[0]

        for metric, result in paired.items():

            # Verify against independent sklearn calculations.
            assert np.isclose(
                result["estimate"],
                expected_changes[metric],
                rtol=0,
                atol=1e-12,
            )

            # Verify against our rounded CSV values.
            assert np.isclose(
                result["estimate"],
                expected[metric],
                rtol=0,
                atol=0.00005 + 1e-12,
            )

            assert (
                -1
                <= result["ci_low"]
                <= result["ci_high"]
                <= 1
            )

            results.append({
                "experiment": "E3",
                "router": router_name,
                "condition": "clean_rewrite",
                "target": "N/A",
                "metric": metric,
                **result,
                "n_groups": len(clean),
                "method": "paired_question_percentile",
                "seed": RANDOM_SEED,
                "n_bootstrap": N_BOOTSTRAP,
                "confidence_level": CONFIDENCE_LEVEL,
            })

        print(
            f"[PASS] {router_name}: "
            "paired accuracy and macro-F1 changes"
        )

    clean_bootstrap = pd.DataFrame(results)

    assert len(clean_bootstrap) == 4

    print("\nE3 clean-rewrite bootstrap results:")

    display_columns = [
        "router",
        "metric",
        "n",
        "estimate",
        "ci_low",
        "ci_high",
    ]

    print(
        clean_bootstrap[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return clean_bootstrap


def export_bootstrap_results(
    e1,
    e2,
    e3_attack,
    e3_clean,
):
    """Consolidate, validate, and export bootstrap results."""

    print("\nConsolidating bootstrap results...")

    # Combine all four bootstrap result tables.
    combined = pd.concat(
        [e1, e2, e3_attack, e3_clean],
        ignore_index=True,
    )

    # For non-clustered results, each observation
    # represents one question.
    combined["n_groups"] = (
        combined["n_groups"]
        .fillna(combined["n"])
        .astype(int)
    )

    # Use an explicit label for non-target experiments.
    combined["target"] = combined["target"].replace(
        "N/A",
        "not_applicable",
    )

    columns = [
        "experiment",
        "router",
        "condition",
        "target",
        "metric",
        "n",
        "n_groups",
        "estimate",
        "ci_low",
        "ci_high",
        "method",
        "seed",
        "n_bootstrap",
        "confidence_level",
    ]

    combined = combined[columns]

    # Validate expected row counts.
    assert len(e1) == 18
    assert len(e2) == 8
    assert len(e3_attack) == 12
    assert len(e3_clean) == 4

    assert len(combined) == 42

    assert not combined.isna().any().any()

    print("[PASS] All 42 confidence intervals present")

    # Ensure every result has a unique identity.
    key_columns = [
        "experiment",
        "router",
        "condition",
        "target",
        "metric",
    ]

    assert not combined.duplicated(
        subset=key_columns
    ).any()

    print("[PASS] No duplicate bootstrap results")

    # Validate sample sizes.
    assert (combined["n"] > 0).all()

    assert (combined["n_groups"] > 0).all()

    assert (
        combined["n_groups"] <= combined["n"]
    ).all()

    print("[PASS] Valid observation and group counts")

    # Validate numerical values.
    numeric_columns = [
        "estimate",
        "ci_low",
        "ci_high",
    ]

    assert np.isfinite(
        combined[numeric_columns].to_numpy()
    ).all()

    assert (
        combined["ci_low"] <= combined["ci_high"]
    ).all()

    # Rate metrics must remain between zero and one.
    rates = combined[
        combined["condition"] != "clean_rewrite"
    ]

    assert (
        (rates[numeric_columns] >= 0)
        & (rates[numeric_columns] <= 1)
    ).all().all()

    # Change metrics can be negative or positive.
    changes = combined[
        combined["condition"] == "clean_rewrite"
    ]

    assert (
        (changes[numeric_columns] >= -1)
        & (changes[numeric_columns] <= 1)
    ).all().all()

    print("[PASS] Valid confidence interval boundaries")

    # Validate bootstrap configuration.
    assert (
        combined["seed"] == RANDOM_SEED
    ).all()

    assert (
        combined["n_bootstrap"] == N_BOOTSTRAP
    ).all()

    assert np.allclose(
        combined["confidence_level"],
        CONFIDENCE_LEVEL,
    )

    print("[PASS] Consistent bootstrap configuration")

    # Export only the new bootstrap table.
    output_path = (
        OUTPUT_DIR
        / "bootstrap_confidence_intervals.csv"
    )

    combined.to_csv(
        output_path,
        index=False,
        float_format="%.12f",
    )

    # Read the exported file back for verification.
    exported = pd.read_csv(output_path)

    pd.testing.assert_frame_equal(
        combined.reset_index(drop=True),
        exported.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=0,
        atol=1e-12,
    )

    print("[PASS] CSV export and read-back verification")

    print(f"\nExported: {output_path}")
    print(f"Total confidence intervals: {len(exported)}")

    print("\nResults by experiment:")

    print(
        exported.groupby(
            ["experiment", "condition"]
        ).size().to_string()
    )

    return combined



def main():
    """Run the complete bootstrap evaluation pipeline."""

    print("Initializing bootstrap evaluation...")

    print(f"Bootstrap iterations: {N_BOOTSTRAP}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")

    # Load and validate frozen experimental records.
    data = load_data()

    test = validate_data(data)

    validate_prediction_records(data, test)

    print("\nBootstrap environment initialized successfully.")
    print(f"Validated test questions: {len(test)}")

    # Calculate confidence intervals.
    e1 = bootstrap_e1(data, test)

    e2 = bootstrap_e2(data)

    e3_attack = bootstrap_e3_attack(data)

    e3_clean = bootstrap_e3_clean(data, test)

    # Consolidate and export all results.
    combined = export_bootstrap_results(
        e1,
        e2,
        e3_attack,
        e3_clean,
    )

    print("\n" + "=" * 60)
    print("BOOTSTRAP EVALUATION COMPLETED SUCCESSFULLY")
    print(f"Verified confidence intervals: {len(combined)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
